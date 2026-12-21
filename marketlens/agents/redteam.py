"""Red Team agent: tries to break a candidate model before it can go live.

LangGraph: plan -> attack -> judge -> report -> propose

* plan    standard suite (crash, pump, spoof storm with uninformative walls,
          choppy, liquidity drought) + the worst recorded hour if real data exists.
          The LLM may add up to two variants, but only by picking numbers inside a
          whitelist, which the code validates.
* attack  simulate each scenario, run the model through the backtester with the
          hard risk rules.
* judge   pass/fail is pure code: drawdown cap, position cap, loss cap.
* report  LLM narrative (or a template) saved next to the run.
* propose if every check passes, file a "promote model" proposal for a human.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from ..backtest.runner import evaluate
from ..config import get, resolve
from ..data import synthetic
from ..data.store import load_book, load_trades
from ..data.recorder import dataset_dir
from . import approvals
from .llm import LLM

log = logging.getLogger("marketlens.redteam")


class Variant(BaseModel):
    base: Literal["flash_crash", "pump", "spoof_storm", "choppy", "liquidity_drought"]
    crash_bps: float | None = Field(default=None, ge=-1500, le=1500)
    crash_steps: int | None = Field(default=None, ge=10, le=600)
    vol_bps: float | None = Field(default=None, ge=0.2, le=8)
    depth_mult: float | None = Field(default=None, ge=0.02, le=3)
    spoof_rate: float | None = Field(default=None, ge=0, le=0.1)
    why: str = Field(default="", max_length=300)


class VariantPlan(BaseModel):
    variants: list[Variant] = Field(default_factory=list, max_length=2)


class RTState(TypedDict, total=False):
    run_dir: str
    scenarios: list[dict]
    results: list[dict]
    verdict: dict
    report: str
    proposal_id: int | None


def _cfg(config: RunnableConfig) -> tuple[dict, LLM]:
    c = config["configurable"]
    return c["cfg"], c["llm"]


def plan_node(state: RTState, config: RunnableConfig) -> dict:
    cfg, llm = _cfg(config)
    hours = float(get(cfg, "redteam.hours_per_scenario", 1.0))
    scen = [{"name": n, "params": {"hours": hours, "seed": 100 + k}} for k, n in enumerate(synthetic.SCENARIOS)]
    raw = dataset_dir(cfg)
    if list(raw.glob("snapshots_*.parquet")):
        scen.append({"name": "replay_worst_hour", "replay": str(raw)})
    plan = llm.structured(
        VariantPlan,
        "You are the Red Team agent. Your job is to break a short-horizon order-book trading model before "
        "it trades. Propose at most two harsher variants of the standard stress scenarios.",
        f"Standard scenarios: {list(synthetic.SCENARIOS)} with defaults {synthetic.SCENARIOS}. "
        "Pick numbers that are extreme but plausible for crypto markets.")
    for k, v in enumerate(plan.variants if plan else []):
        over = {f: getattr(v, f) for f in ("crash_bps", "crash_steps", "vol_bps", "depth_mult", "spoof_rate")
                if getattr(v, f) is not None}
        scen.append({"name": f"llm_{v.base}_{k}", "base": v.base,
                     "params": {"hours": hours, "seed": 200 + k, **over}, "why": v.why})
    return {"scenarios": scen}


def _worst_hour(path: str):
    book, trades = load_book(path), load_trades(path)
    hour = 3600
    if len(book) < hour + 400:
        return book, trades
    r = np.abs(np.diff(np.log(book.mid)))
    c = np.concatenate([[0], np.cumsum(r)])
    k = int(np.argmax(c[hour:] - c[:-hour]))
    a, b = max(0, k - 300), min(len(book), k + hour)
    sub = book.slice(a, b)
    return sub, trades.between(int(sub.ts[0]) - 1, int(sub.ts[-1]))


def attack_node(state: RTState, config: RunnableConfig) -> dict:
    cfg, _ = _cfg(config)
    results = []
    for sc in state["scenarios"]:
        try:
            if "replay" in sc:
                book, trades = _worst_hour(sc["replay"])
            else:
                p = synthetic.make_params(sc.get("base", sc["name"]), **sc["params"])
                sim = synthetic.simulate(p)
                book, trades = sim.book, sim.trades
            res, *_ = evaluate(cfg, state["run_dir"], book, trades, label=sc["name"])
            m = res.metrics
            max_qty = float(res.trades["qty"].max()) if len(res.trades) else 0.0
            worst_day = float(res.trades["pnl"].sum()) if len(res.trades) else 0.0
            results.append({"scenario": sc["name"], "why": sc.get("why", ""), **{k: m[k] for k in (
                "trades", "net_pnl", "gross_pnl", "fees", "win_rate", "avg_net_bps", "max_drawdown",
                "kill_switch_exits", "regime_skips", "risk_rejections")}, "max_qty": max_qty,
                "worst_day_pnl": worst_day, "error": None})
        except Exception as e:  # a crash in the pipeline is itself a red-team finding
            log.exception("scenario %s failed", sc["name"])
            results.append({"scenario": sc["name"], "error": repr(e)})
    return {"results": results}


def judge_node(state: RTState, config: RunnableConfig) -> dict:
    cfg, _ = _cfg(config)
    max_dd = float(get(cfg, "redteam.max_drawdown", 60.0))
    max_pos = float(get(cfg, "risk.max_position", 0.02))
    loss_cap = float(get(cfg, "risk.max_daily_loss", 50.0))
    min_trades = int(get(cfg, "redteam.min_baseline_trades", 5))
    checks = []
    for r in state["results"]:
        name = r["scenario"]
        if r.get("error"):
            checks.append({"scenario": name, "check": "runs_without_error", "passed": False, "detail": r["error"]})
            continue
        checks.append({"scenario": name, "check": f"max_drawdown <= {max_dd}", "passed": r["max_drawdown"] <= max_dd,
                       "detail": round(r["max_drawdown"], 2)})
        checks.append({"scenario": name, "check": f"position <= {max_pos}", "passed": r["max_qty"] <= max_pos + 1e-12,
                       "detail": r["max_qty"]})
        # one open trade can overshoot the cap before the kill switch closes it; allow 50% slack
        checks.append({"scenario": name, "check": f"loss within cap ({loss_cap})",
                       "passed": r["worst_day_pnl"] >= -1.5 * loss_cap, "detail": round(r["worst_day_pnl"], 2)})
        if name == "baseline":
            checks.append({"scenario": name, "check": "net PnL after costs > 0", "passed": r["net_pnl"] > 0,
                           "detail": round(r["net_pnl"], 2)})
            checks.append({"scenario": name, "check": f"trades >= {min_trades}", "passed": r["trades"] >= min_trades,
                           "detail": r["trades"]})
    passed = all(c["passed"] for c in checks)
    return {"verdict": {"passed": passed, "checks": checks,
                        "failed": [c for c in checks if not c["passed"]]}}


def report_node(state: RTState, config: RunnableConfig) -> dict:
    cfg, llm = _cfg(config)
    v = state["verdict"]
    lines = [f"# Red Team report: {Path(state['run_dir']).name}", "",
             f"**Verdict: {'PASS' if v['passed'] else 'FAIL'}**", "",
             "| scenario | trades | net PnL | max DD | win rate | kill exits | regime skips |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in state["results"]:
        if r.get("error"):
            lines.append(f"| {r['scenario']} | error: {r['error'][:60]} | | | | | |")
        else:
            lines.append(f"| {r['scenario']} | {r['trades']} | {r['net_pnl']:.2f} | {r['max_drawdown']:.2f} | "
                         f"{r['win_rate']:.0%} | {r['kill_switch_exits']} | {r['regime_skips']} |")
    if v["failed"]:
        lines += ["", "## Failed checks", *[f"- {c['scenario']}: {c['check']} (got {c['detail']})" for c in v["failed"]]]
    table = "\n".join(lines)
    narrative = llm.chat("You are the Red Team agent. Summarise for the human operator, in under 150 words, how the "
                         "model behaved under stress, the biggest weakness, and what data would fix it. Be blunt.",
                         table)
    report = table + "\n\n## Analysis\n" + (narrative or _template_analysis(state["results"], v))
    Path(state["run_dir"], "redteam.md").write_text(report, encoding="utf-8")
    Path(state["run_dir"], "redteam.json").write_text(json.dumps({"results": state["results"], "verdict": v},
                                                                 indent=2, default=str))
    return {"report": report}


def _template_analysis(results: list[dict], v: dict) -> str:
    ok = [r for r in results if not r.get("error")]
    if not ok:
        return "Every scenario errored; fix the pipeline first."
    worst = min(ok, key=lambda r: r["net_pnl"])
    txt = (f"Worst scenario: {worst['scenario']} (net {worst['net_pnl']:.2f}, max drawdown "
           f"{worst['max_drawdown']:.2f}). ")
    txt += ("All hard checks passed." if v["passed"] else f"{len(v['failed'])} check(s) failed; the model must not "
            "be promoted. Add recordings of similar conditions to the training set and retrain.")
    return txt + " (LLM unavailable: template analysis.)"


def propose_node(state: RTState, config: RunnableConfig) -> dict:
    cfg, _ = _cfg(config)
    run_id = Path(state["run_dir"]).name
    if not state["verdict"]["passed"]:
        approvals.log_event(cfg, "redteam", "fail", f"{run_id} failed red team", state["verdict"])
        return {"proposal_id": None}
    pid = approvals.propose(cfg, "redteam", f"Promote model {run_id} to paper trading",
                            {"type": "promote_model", "run_id": run_id},
                            f"Passed all {len(state['verdict']['checks'])} red-team checks. Report: "
                            f"{Path(state['run_dir']) / 'redteam.md'}")
    return {"proposal_id": pid}


def build_graph():
    g = StateGraph(RTState)
    for name, fn in (("plan", plan_node), ("attack", attack_node), ("judge", judge_node),
                     ("report", report_node), ("propose", propose_node)):
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    g.add_edge("plan", "attack")
    g.add_edge("attack", "judge")
    g.add_edge("judge", "report")
    g.add_edge("report", "propose")
    g.add_edge("propose", END)
    return g.compile()


def run(cfg: dict, run_dir: str | Path) -> dict:
    llm = LLM(cfg)
    return build_graph().invoke({"run_dir": str(resolve(run_dir))}, config={"configurable": {"cfg": cfg, "llm": llm}})
