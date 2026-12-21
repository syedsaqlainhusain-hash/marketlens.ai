"""Trading cycle as a LangGraph graph: regime -> signal -> risk -> execution.

  Regime agent     labels the market trending / choppy / news and switches the
                   model on or off. The LLM may relabel and may switch the model
                   OFF, but cannot switch it on when the rule says off.
  Signal           the vision model's probabilities (no LLM).
  Risk agent       hard-coded RiskEngine decides; the LLM only writes an
                   explanation of a rejection, which is logged and never read back.
  Execution agent  paper fills by walking the live book; tracks slippage.

The graph runs the same way in paper trading and in `marketlens cycle` tests.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

import numpy as np
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from ..config import get
from ..regime import classify, model_enabled, regime_metrics
from ..risk.rules import OrderIntent, RiskDecision, RiskEngine
from .llm import LLM

log = logging.getLogger("marketlens.agents")


class RegimeView(BaseModel):
    label: Literal["trending", "choppy", "news"]
    model_on: bool
    rationale: str = Field(max_length=600)


class CycleState(TypedDict, total=False):
    ts: int
    mid: float
    spread_bps: float
    data_age_s: float
    regime: dict
    probs: list[float]
    intent: dict | None
    decision: dict | None
    fill: dict | None
    notes: list[str]


@dataclass
class PaperBroker:
    fee_bps: float
    position: float = 0.0
    entry_px: float = 0.0
    entry_ts: int = 0
    realized: float = 0.0
    fills: list[dict] = field(default_factory=list)

    def fill(self, side: int, qty: float, levels_px: np.ndarray, levels_sz: np.ndarray, decision_mid: float,
             ts: int, reason: str) -> dict:
        left, cost = qty, 0.0
        for p, s in zip(levels_px, levels_sz):
            take = min(left, s)
            cost += take * p
            left -= take
            if left <= 1e-12:
                break
        if left > 1e-12:
            cost += left * levels_px[-1] * (1 + side * 5e-4)
        px = cost / qty
        fee = self.fee_bps / 1e4 * qty * px
        realized = -fee
        signed = side * qty
        if self.position != 0 and np.sign(signed) != np.sign(self.position):  # closing
            closed = min(abs(signed), abs(self.position))
            realized += np.sign(self.position) * closed * (px - self.entry_px)
        else:
            new_pos = self.position + signed
            self.entry_px = (self.entry_px * abs(self.position) + px * qty) / abs(new_pos)
            self.entry_ts = ts
        self.position += signed
        if abs(self.position) < 1e-12:
            self.position, self.entry_px = 0.0, 0.0
        self.realized += realized
        f = {"ts": ts, "side": side, "qty": qty, "price": px, "decision_mid": decision_mid,
             "slippage_bps": side * (px - decision_mid) / decision_mid * 1e4, "fee": fee,
             "position_after": self.position, "realized_pnl": realized, "reason": reason}
        self.fills.append(f)
        return f

    def unrealized(self, mid: float) -> float:
        return self.position * (mid - self.entry_px) if self.position else 0.0


class CycleContext:
    """Everything the nodes need that is not plain state."""

    def __init__(self, cfg: dict, risk: RiskEngine, broker: PaperBroker, llm: LLM | None = None):
        self.cfg, self.risk, self.broker = cfg, risk, broker
        self.llm = llm or LLM(cfg)
        self.mids: np.ndarray = np.zeros(0)
        self.probs: np.ndarray | None = None
        self.book_levels: dict = {}
        self._regime: dict | None = None
        self._regime_t = 0.0
        self._last_reject: tuple = ()

    # inputs refreshed by the caller every cycle
    def update(self, mids: np.ndarray, probs: np.ndarray | None, book_levels: dict) -> None:
        self.mids, self.probs, self.book_levels = mids, probs, book_levels


# ------------------------------------------------------------------ nodes

def _ctx(config: RunnableConfig) -> CycleContext:
    return config["configurable"]["ctx"]


def regime_node(state: CycleState, config: RunnableConfig) -> dict:
    ctx = _ctx(config)
    cfg = ctx.cfg
    m = regime_metrics(ctx.mids[-int(get(cfg, "regime.lookback", 300)):])
    rule_label = classify(m, cfg)
    rule_on = model_enabled(rule_label, cfg)
    out = {"label": rule_label, "model_on": rule_on, "source": "rules", "metrics": m, "rationale": ""}
    refresh = float(get(cfg, "regime.llm_refresh_s", 120))
    if ctx._regime and time.time() - ctx._regime_t < refresh:
        cached = ctx._regime
        out.update({k: cached[k] for k in ("label", "rationale", "source")})
        out["model_on"] = rule_on and cached["llm_on"]
        return {"regime": out}
    view = ctx.llm.structured(
        RegimeView,
        "You are the Regime agent of a paper-trading system that trades 30-second order-book patterns. "
        "Classify the market regime from the statistics. 'news' means a volatility shock where book "
        "patterns are unreliable. Switch the model off if you think its patterns will not hold.",
        f"Statistics over the last {len(ctx.mids)} one-second snapshots: {m}. "
        f"Rule-based label: {rule_label}. The model is disabled in regimes {get(cfg, 'regime.disable_in')}.",
    )
    if view is not None:
        out.update({"label": view.label, "model_on": rule_on and view.model_on and model_enabled(view.label, cfg),
                    "source": "llm", "rationale": view.rationale})
        ctx._regime = {"label": view.label, "llm_on": view.model_on and model_enabled(view.label, cfg),
                       "rationale": view.rationale, "source": "llm"}
    else:
        ctx._regime = {"label": rule_label, "llm_on": True, "rationale": "", "source": "rules"}
    ctx._regime_t = time.time()
    return {"regime": out}


def signal_node(state: CycleState, config: RunnableConfig) -> dict:
    ctx = _ctx(config)
    cfg = ctx.cfg
    b = ctx.broker
    probs = ctx.probs
    notes = list(state.get("notes", []))
    hold_ms = int(get(cfg, "backtest.hold", 30)) * float(get(cfg, "recorder.snapshot_interval_s", 1.0)) * 1000
    edge_thr = float(get(cfg, "backtest.entry_edge", 0.2))
    if b.position != 0:
        side = 1 if b.position > 0 else -1
        flip = probs is not None and -side * (probs[2] - probs[0]) > edge_thr
        if state["ts"] - b.entry_ts >= hold_ms or flip or ctx.risk.state.killed or ctx.risk.kill_file_present():
            reason = "time" if state["ts"] - b.entry_ts >= hold_ms else ("signal_flip" if flip else "kill_switch")
            return {"intent": {"side": -side, "qty": abs(b.position), "reason": reason},
                    "probs": None if probs is None else probs.tolist(), "notes": notes}
        return {"intent": None, "probs": None if probs is None else probs.tolist(), "notes": notes}
    if probs is None:
        return {"intent": None, "notes": notes + ["no model output"]}
    if not state["regime"]["model_on"]:
        return {"intent": None, "probs": probs.tolist(), "notes": notes + [f"model off ({state['regime']['label']})"]}
    e = float(probs[2] - probs[0])
    min_conf = float(get(cfg, "backtest.min_confidence", 0.45))
    side = 0
    if e > edge_thr and probs[2] >= min_conf:
        side = 1
    elif get(cfg, "backtest.allow_short", True) and -e > edge_thr and probs[0] >= min_conf:
        side = -1
    intent = {"side": side, "qty": float(get(cfg, "backtest.order_size", 0.01)), "reason": "model"} if side else None
    return {"intent": intent, "probs": probs.tolist(), "notes": notes}


def risk_node(state: CycleState, config: RunnableConfig) -> dict:
    ctx = _ctx(config)
    it = state["intent"]
    ctx.risk.roll_day(state["ts"])
    ctx.risk.mark(ctx.broker.unrealized(state["mid"]))
    dec: RiskDecision = ctx.risk.check(OrderIntent(it["side"], it["qty"], it["reason"]), state["ts"],
                                       state["spread_bps"], state.get("data_age_s", 0.0))
    d = {"approved": dec.approved, "qty": dec.qty, "closing": dec.closing, "reasons": list(dec.reasons)}
    if not dec.approved and dec.reasons != ctx._last_reject:
        ctx._last_reject = dec.reasons
        # explanation only: this text is logged and never fed back into the rules
        text = ctx.llm.chat("You are the Risk agent. Explain in two sentences, for the human operator, why the "
                            "hard-coded risk rules blocked this order. You cannot change the rules.",
                            f"Order: {it}. Rules hit: {list(dec.reasons)}. Limits: {ctx.risk.limits}. "
                            f"Daily PnL: {ctx.risk.state.daily_pnl:.2f}.")
        d["explanation"] = text or f"Blocked by hard rules: {', '.join(dec.reasons)}."
    return {"decision": d}


def execution_node(state: CycleState, config: RunnableConfig) -> dict:
    ctx = _ctx(config)
    it, d = state["intent"], state["decision"]
    lv = ctx.book_levels
    px, sz = (lv["ask_px"], lv["ask_sz"]) if it["side"] > 0 else (lv["bid_px"], lv["bid_sz"])
    pos_before = ctx.broker.position
    f = ctx.broker.fill(it["side"], d["qty"], np.asarray(px), np.asarray(sz), state["mid"], state["ts"],
                        it["reason"])
    ctx.risk.on_fill(state["ts"], ctx.broker.position - pos_before, realized=f["realized_pnl"])
    return {"fill": f}


def _after_signal(state: CycleState) -> str:
    return "risk" if state.get("intent") else END


def _after_risk(state: CycleState) -> str:
    return "execution" if state["decision"]["approved"] else END


def build_graph():
    g = StateGraph(CycleState)
    g.add_node("regime", regime_node)
    g.add_node("signal", signal_node)
    g.add_node("risk", risk_node)
    g.add_node("execution", execution_node)
    g.add_edge(START, "regime")
    g.add_edge("regime", "signal")
    g.add_conditional_edges("signal", _after_signal, {"risk": "risk", END: END})
    g.add_conditional_edges("risk", _after_risk, {"execution": "execution", END: END})
    g.add_edge("execution", END)
    return g.compile()


def run_cycle(graph, ctx: CycleContext, ts: int, mid: float, spread_bps: float, data_age_s: float) -> dict[str, Any]:
    return graph.invoke({"ts": ts, "mid": mid, "spread_bps": spread_bps, "data_age_s": data_age_s, "notes": []},
                        config={"configurable": {"ctx": ctx}})
