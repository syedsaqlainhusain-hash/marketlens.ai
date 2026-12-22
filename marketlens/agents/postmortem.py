"""Post-mortem agent: reviews every losing trade against the frames that
triggered it and suggests new training data.

LangGraph: collect -> inspect -> aggregate -> suggest

* collect   losing trades from runs/<id>/backtest (plus a sample of winners as control)
* inspect   rebuild the exact clip the model saw, detect walls / pulled / absorbed /
            thin zones with OpenCV, render an annotated PNG, and (if a vision model
            is available) have the LLM look at the frame
* aggregate compare event frequencies, regimes and costs between losers and winners
* suggest   turn the evidence into proposals (config or training data) that a human
            approves. Losing windows are saved as hard examples for retraining.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np
import pandas as pd
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from ..backtest.runner import effective_cfg
from ..config import get, resolve
from ..data.store import load_book, load_trades
from ..models.train import load_run, make_builder
from ..vision.events import detect_in_clip, summarize_boxes
from ..vision.heatmap import render, save_png
from . import approvals
from .llm import LLM

log = logging.getLogger("marketlens.postmortem")


class FrameReview(BaseModel):
    what_happened: str = Field(max_length=500)
    likely_cause: str = Field(max_length=300)
    pattern: str = Field(description="short tag, e.g. pulled_bid_wall, absorbed_ask, thin_zone, noise, costs",
                         max_length=40)


class PMState(TypedDict, total=False):
    run_dir: str
    max_losers: int
    losers: list[dict]
    winners: list[dict]
    reviews: list[dict]
    stats: dict
    totals: dict
    proposals: list[int]
    report: str


def _c(config: RunnableConfig):
    c = config["configurable"]
    return c["cfg"], c["llm"]


def collect_node(state: PMState, config: RunnableConfig) -> dict:
    p = Path(state["run_dir"]) / "backtest" / "trades.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `marketlens backtest --run {Path(state['run_dir']).name}` first")
    t = pd.read_parquet(p)
    losers = t[t["pnl"] < 0].sort_values("pnl").head(state.get("max_losers", 12))
    winners = t[t["pnl"] > 0].sample(n=min(len(t[t["pnl"] > 0]), max(len(losers), 1)), random_state=0) \
        if (t["pnl"] > 0).any() else t.head(0)
    lose_all = t[t["pnl"] < 0]
    totals = {"n_trades": int(len(t)), "n_losers": int(len(lose_all)),
              "gross": float(t["pnl_gross"].sum()), "fees": float(t["fees"].sum()),
              # over ALL losers: the worst ones are directional misses by construction
              "cost_driven_share": float((lose_all["pnl_gross"] > 0).mean()) if len(lose_all) else 0.0}
    return {"losers": losers.to_dict("records"), "winners": winners.to_dict("records"), "totals": totals}


def inspect_node(state: PMState, config: RunnableConfig) -> dict:
    cfg, llm = _c(config)
    model, ckpt = load_run(state["run_dir"])
    eff = effective_cfg(cfg, ckpt)
    ds = Path(ckpt["dataset"])
    book, trades = load_book(ds), load_trades(ds)
    builder = make_builder(eff, book, trades)
    out_dir = Path(state["run_dir"]) / "postmortem"
    out_dir.mkdir(exist_ok=True)
    use_vision = llm.available(vision=True)
    reviews = []
    for group, rows in (("loser", state["losers"]), ("winner", state["winners"])):
        for k, tr in enumerate(rows):
            i = int(tr["decision_i"])
            raw = builder.raw_clip(i)
            boxes = detect_in_clip(raw)
            summ = summarize_boxes(boxes)
            fwd = (book.mid[min(i + int(get(eff, "backtest.hold", 30)), len(book) - 1)] / book.mid[i] - 1) * 1e4
            side = "LONG" if tr["side"] > 0 else "SHORT"
            title = f"{group} {side} pnl {tr['pnl']:.2f} p(up)={tr['p_up']:.2f} p(dn)={tr['p_down']:.2f}"
            img = render(raw, builder.mid_rows(i), boxes=boxes, title=title)
            png = save_png(img, out_dir / f"{group}_{k:02d}_i{i}.png")
            rec = {"group": group, "decision_i": i, "ts": int(book.ts[i]), "side": side, "pnl": float(tr["pnl"]),
                   "pnl_gross": float(tr["pnl_gross"]), "fwd_move_bps": float(fwd), "regime": tr["regime"],
                   "p_up": float(tr["p_up"]), "p_down": float(tr["p_down"]),
                   "slip_bps": float(tr["entry_slip_bps"]), "events": summ, "png": str(png)}
            if group == "loser":
                facts = (f"Trade: {side}, net PnL {tr['pnl']:.2f}, gross {tr['pnl_gross']:.2f}, "
                         f"model p(up)={tr['p_up']:.2f} p(down)={tr['p_down']:.2f}, regime {tr['regime']}, "
                         f"entry slippage {tr['entry_slip_bps']:.2f} bps, price moved {fwd:.1f} bps over the hold. "
                         f"CV detector found: {summ}. In the image price is vertical (high at top), time runs "
                         "left to right, green = bids, red = asks, yellow/magenta = buy/sell trades, white = mid; "
                         "boxes mark walls (orange = pulled, cyan = absorbed, magenta = thin zone).")
                review, source = None, "rules"
                if use_vision:
                    ok, buf = cv2.imencode(".png", img)
                    review = llm.structured(FrameReview, "You are the Post-mortem agent. Look at the order-book "
                                            "heatmap that triggered a losing trade and explain why it lost.",
                                            facts, images=[buf.tobytes()] if ok else None, vision=True)
                    source = "llm-vision" if review else source
                if review is None and llm.available():  # image model down: review from the facts only
                    review = llm.structured(FrameReview, "You are the Post-mortem agent. Explain why this trade "
                                            "lost, using only the facts given.", facts)
                    source = "llm" if review else source
                rec["review"] = review.model_dump() if review else _rule_review(rec)
                rec["review_source"] = source
                rec["reviewer_model"] = {"llm-vision": llm.vision_model, "llm": llm.model}.get(source)
            reviews.append(rec)
    return {"reviews": reviews}


def _rule_review(r: dict) -> dict:
    ev = r["events"]
    if r["pnl_gross"] > 0:
        return {"what_happened": "Direction was right but the move did not cover fees and slippage.",
                "likely_cause": "edge smaller than costs", "pattern": "costs"}
    if ev["pulled"]:
        return {"what_happened": "A large wall in the frame was pulled without trading (spoof-like).",
                "likely_cause": "model trusted a wall that was not real", "pattern": "pulled_wall"}
    if ev["absorbed"]:
        return {"what_happened": "A wall was absorbed and price broke the other way.",
                "likely_cause": "misread absorption direction", "pattern": "absorbed_wall"}
    if ev["thin"]:
        return {"what_happened": "Thin liquidity next to the mid; price gapped against the position.",
                "likely_cause": "liquidity vacuum", "pattern": "thin_zone"}
    return {"what_happened": "No clear liquidity event; the move looks like noise.",
            "likely_cause": "low signal", "pattern": "noise"}


def aggregate_node(state: PMState, config: RunnableConfig) -> dict:
    rv = state["reviews"]
    L = [r for r in rv if r["group"] == "loser"]
    W = [r for r in rv if r["group"] == "winner"]

    def rate(rows, key):
        return float(np.mean([r["events"][key] > 0 for r in rows])) if rows else 0.0

    stats = {"n_losers": len(L), "n_winners": len(W),
             "event_rate": {k: {"losers": rate(L, k), "winners": rate(W, k)} for k in ("pulled", "absorbed", "thin")},
             "cost_driven_losses": float(np.mean([r["pnl_gross"] > 0 for r in L])) if L else 0.0,
             "loser_regimes": pd.Series([r["regime"] for r in L]).value_counts().to_dict() if L else {},
             "winner_regimes": pd.Series([r["regime"] for r in W]).value_counts().to_dict() if W else {},
             "patterns": pd.Series([r["review"]["pattern"] for r in L]).value_counts().to_dict() if L else {},
             "avg_loser_slip_bps": float(np.mean([r["slip_bps"] for r in L])) if L else 0.0}
    return {"stats": stats}


def suggest_node(state: PMState, config: RunnableConfig) -> dict:
    cfg, llm = _c(config)
    s = state["stats"]
    run_dir = Path(state["run_dir"])
    run_id = run_dir.name
    pids = []
    L = [r for r in state["reviews"] if r["group"] == "loser"]
    if not L:
        report = f"# Post-mortem: {run_id}\n\nNo losing trades to review."
        (run_dir / "postmortem.md").write_text(report, encoding="utf-8")
        return {"proposals": [], "report": report}

    hard = run_dir / "postmortem" / "hard_examples.json"
    hard.write_text(json.dumps([r["ts"] for r in L]), encoding="utf-8")
    pids.append(approvals.propose(
        cfg, "postmortem", f"Add {len(L)} losing windows from {run_id} as hard examples (weight 3x)",
        {"type": "config", "set": {"train.hard_examples": [str(hard)], "train.hard_weight": 3.0}},
        "Retraining with these windows oversampled teaches the model the frames it got wrong."))
    for ev, label in (("pulled", "pulled walls"), ("absorbed", "absorbed walls")):
        r = s["event_rate"][ev]
        if r["losers"] >= 0.3 and r["losers"] >= 1.5 * max(r["winners"], 0.05):
            pids.append(approvals.propose(
                cfg, "postmortem", f"Oversample training clips containing {label} (2x)",
                {"type": "config", "set": {f"train.oversample_events.{ev}": 2.0}},
                f"{r['losers']:.0%} of losing trades had {label} in the frame vs {r['winners']:.0%} of winners."))
    tot = state.get("totals", {})
    costs_dominate = tot.get("gross", 0) > 0 and tot.get("fees", 0) >= tot.get("gross", 0)
    if tot.get("cost_driven_share", 0) >= 0.3 or costs_dominate:
        new_edge = round(float(get(cfg, "backtest.entry_edge", 0.2)) + 0.05, 2)
        pids.append(approvals.propose(
            cfg, "postmortem", f"Raise entry edge threshold to {new_edge} (trade less, only high conviction)",
            {"type": "config", "set": {"backtest.entry_edge": new_edge}},
            f"Across all {tot.get('n_trades')} trades, gross PnL {tot.get('gross', 0):.2f} vs fees "
            f"{tot.get('fees', 0):.2f}; {tot.get('cost_driven_share', 0):.0%} of losing trades called the direction "
            "right but lost to fees and slippage."))
    for reg, n in s["loser_regimes"].items():
        wn = s["winner_regimes"].get(reg, 0)
        if n >= 4 and n >= 3 * max(wn, 1) and reg not in get(cfg, "regime.disable_in", []):
            pids.append(approvals.propose(
                cfg, "postmortem", f"Switch the model off in '{reg}' regimes",
                {"type": "config", "set": {"regime.disable_in": sorted({*get(cfg, 'regime.disable_in', []), reg})}},
                f"{n} losers vs {wn} winners in the sampled trades came from '{reg}' regimes."))

    lines = [f"# Post-mortem: {run_id}", "", f"Reviewed {len(L)} losing trades against {s['n_winners']} winners.", "",
             "| event in frame | losers | winners |", "|---|---:|---:|"]
    for k, v in s["event_rate"].items():
        lines.append(f"| {k} | {v['losers']:.0%} | {v['winners']:.0%} |")
    lines += ["", f"All trades: gross {tot.get('gross', 0):.2f}, fees {tot.get('fees', 0):.2f}; losers that were "
              f"right on direction but lost to costs: {tot.get('cost_driven_share', 0):.0%}",
              f"Loser patterns: {s['patterns']}", "", "## Losing trades", ""]
    for r in L:
        lines.append(f"- `{Path(r['png']).name}` {r['side']} pnl {r['pnl']:.2f} | moved {r['fwd_move_bps']:.1f} bps | "
                     f"{r['review']['pattern']}: {r['review']['what_happened']} ({r['review_source']})")
    summary = llm.chat("You are the Post-mortem agent. In under 120 words tell the operator what the losing trades "
                       "have in common and what training data to collect next.", "\n".join(lines))
    lines += ["", "## Summary", summary or "LLM unavailable; see the statistics above.",
              "", f"Proposals filed for approval: {pids}"]
    report = "\n".join(lines)
    (run_dir / "postmortem.md").write_text(report, encoding="utf-8")
    (run_dir / "postmortem" / "reviews.json").write_text(json.dumps(state["reviews"], indent=2, default=str))
    return {"proposals": pids, "report": report}


def build_graph():
    g = StateGraph(PMState)
    for name, fn in (("collect", collect_node), ("inspect", inspect_node), ("aggregate", aggregate_node),
                     ("suggest", suggest_node)):
        g.add_node(name, fn)
    g.add_edge(START, "collect")
    g.add_edge("collect", "inspect")
    g.add_edge("inspect", "aggregate")
    g.add_edge("aggregate", "suggest")
    g.add_edge("suggest", END)
    return g.compile()


def run(cfg: dict, run_dir: str | Path, max_losers: int = 12) -> dict:
    return build_graph().invoke({"run_dir": str(resolve(run_dir)), "max_losers": max_losers},
                                config={"configurable": {"cfg": cfg, "llm": LLM(cfg)}})
