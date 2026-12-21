"""Live paper trading: real exchange data, simulated fills, nothing sent to an exchange.

Every `decision_every` snapshots the LangGraph trading cycle runs
(regime -> signal -> risk -> execution). Decisions and fills go to SQLite and
show up in the dashboard. Only a model a human promoted (runs/LIVE) is used
unless --run is given explicitly.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque

import numpy as np
import torch

from ..agents import approvals
from ..agents.llm import LLM
from ..agents.trading import CycleContext, PaperBroker, build_graph, run_cycle
from ..backtest.runner import effective_cfg
from ..config import get, resolve
from ..data.recorder import LiveBook
from ..data.store import Book, Trades
from ..models.train import load_run, make_builder
from ..risk.rules import RiskEngine, RiskLimits

log = logging.getLogger("marketlens.paper")


def book_from_rows(rows: list[dict]) -> Book:
    st = lambda k: np.stack([r[k] for r in rows])  # noqa: E731
    ar = lambda k, dt=float: np.asarray([r[k] for r in rows], dt)  # noqa: E731
    return Book(ts=ar("ts", np.int64), mid=ar("mid"), best_bid=ar("best_bid"), best_ask=ar("best_ask"),
                bin_size=ar("bin_size"), bin_lo=ar("bin_lo", np.int64), bid_bins=st("bid_bins"),
                ask_bins=st("ask_bins"), top_bid_px=st("top_bid_px"), top_bid_sz=st("top_bid_sz"),
                top_ask_px=st("top_ask_px"), top_ask_sz=st("top_ask_sz"))


async def paper_trade(cfg: dict, run: str | None = None, minutes: float | None = None) -> dict:
    run = run or approvals.live_run(cfg)
    if not run:
        raise SystemExit("No promoted model. Approve a 'promote model' proposal (marketlens proposals) "
                         "or pass --run <run_id>.")
    run_dir = resolve(cfg["runs_dir"]) / run
    model, ckpt = load_run(run_dir)
    eff = effective_cfg(cfg, ckpt)
    lb = LiveBook(eff)
    tasks = lb.start()
    risk = RiskEngine(RiskLimits.from_cfg(eff))
    broker = PaperBroker(float(get(eff, "backtest.fee_bps", 5.0)))
    ctx = CycleContext(eff, risk, broker, LLM(eff))
    graph = build_graph()
    session = time.strftime("%Y%m%d_%H%M%S")
    interval = float(get(eff, "recorder.snapshot_interval_s", 1.0))
    every = int(get(eff, "backtest.decision_every", 5))
    lookback = int(get(eff, "regime.lookback", 300))
    rows: deque = deque(maxlen=max(lookback, 64) + 80)
    trades: list[tuple] = []
    deadline = time.time() + minutes * 60 if minutes else None
    n = 0
    log.info("paper trading %s with model %s (LLM: %s). Ctrl+C to stop.", eff["symbol"], run, ctx.llm.status())
    approvals.log_event(eff, "execution", "session_start", f"paper session {session} with {run}")
    try:
        next_t = time.time()
        while deadline is None or time.time() < deadline:
            next_t += interval
            await asyncio.sleep(max(0.0, next_t - time.time()))
            s = lb.snapshot()
            if s is None:
                continue
            rows.append(s)
            trades.extend(lb.drain_trades())
            trades = [t for t in trades if t[0] > rows[0]["ts"] - 1000]
            n += 1
            book = book_from_rows(list(rows))
            builder = make_builder(eff, book, _trades(trades))
            if len(book) <= builder.min_index or n % every:
                if n % 30 == 0:
                    log.info("warming up / waiting: %d snapshots, mid %.2f", len(book), s["mid"])
                continue
            i = len(book) - 1
            x = builder.video(i) if model.input_kind == "video" else builder.lob_features(i)
            with torch.no_grad():
                probs = torch.softmax(model(torch.from_numpy(x)[None]), 1)[0].numpy()
            ctx.update(book.mid, probs, {"ask_px": s["top_ask_px"], "ask_sz": s["top_ask_sz"],
                                         "bid_px": s["top_bid_px"], "bid_sz": s["top_bid_sz"]})
            spread = (s["best_ask"] - s["best_bid"]) / s["mid"] * 1e4
            out = await asyncio.to_thread(run_cycle, graph, ctx, s["ts"], s["mid"], spread, s["book_age_s"])
            _persist(eff, session, run, s, probs, out)
            f = out.get("fill")
            if f:
                log.info("FILL %s %.4f @ %.2f slip %.2f bps pos %.4f realized %.2f (%s)",
                         "BUY" if f["side"] > 0 else "SELL", f["qty"], f["price"], f["slippage_bps"],
                         f["position_after"], broker.realized, f["reason"])
            elif n % 60 == 0:
                log.info("mid %.2f p=[%.2f %.2f %.2f] regime %s pos %.4f pnl %.2f", s["mid"], *probs,
                         out["regime"]["label"], broker.position, broker.realized + broker.unrealized(s["mid"]))
    finally:
        if broker.position and rows:
            s = rows[-1]
            side = -1 if broker.position > 0 else 1
            px, sz = (s["top_ask_px"], s["top_ask_sz"]) if side > 0 else (s["top_bid_px"], s["top_bid_sz"])
            f = broker.fill(side, abs(broker.position), px, sz, s["mid"], s["ts"], "session_end")
            _persist(eff, session, run, s, None, {"fill": f, "regime": {"label": "-", "model_on": False}})
        await lb.close()
        for t in tasks:
            t.cancel()
    summary = {"session": session, "run": run, "fills": len(broker.fills), "realized_pnl": round(float(broker.realized), 4)}
    approvals.log_event(eff, "execution", "session_end", f"paper session {session} ended", summary)
    return summary


def _trades(rows: list[tuple]) -> Trades:
    if not rows:
        return Trades()
    a = np.array(rows, dtype=object)
    order = np.argsort(a[:, 0].astype(np.int64), kind="stable")
    a = a[order]
    return Trades(a[:, 0].astype(np.int64), a[:, 1].astype(float), a[:, 2].astype(float), a[:, 3].astype(bool))


def _persist(cfg: dict, session: str, run: str, s: dict, probs, out: dict) -> None:
    reg = out.get("regime", {})
    dec = out.get("decision") or {}
    action = "none"
    if out.get("intent"):
        action = ("buy" if out["intent"]["side"] > 0 else "sell") + ("" if dec.get("approved") else " (blocked)")
    with approvals.connect(cfg) as con:
        con.execute("INSERT INTO paper_decisions (ts, session, mid, p_down, p_flat, p_up, regime, model_on, action, "
                    "risk, note) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (s["ts"], session, s["mid"], *(map(float, probs) if probs is not None else (None,) * 3),
                     reg.get("label"), int(bool(reg.get("model_on"))), action,
                     ",".join(dec.get("reasons", [])), dec.get("explanation")))
        f = out.get("fill")
        if f:
            con.execute("INSERT INTO paper_fills (ts, session, run_id, side, qty, price, decision_mid, slippage_bps, "
                        "fee, position_after, realized_pnl, reason) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (f["ts"], session, run, f["side"], f["qty"], f["price"], f["decision_mid"],
                         f["slippage_bps"], f["fee"], f["position_after"], f["realized_pnl"], f["reason"]))
