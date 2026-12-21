"""Event-driven backtester with honest costs.

* Decisions at snapshot i use only data up to i.
* Orders reach the book `latency_snapshots` later and fill as taker by walking
  the recorded top-of-book levels (VWAP), so spread, depth and latency drift
  are all paid.
* Taker fee on both sides, or (execution: maker) limit orders at the touch
  that fill only once price trades THROUGH their level, so every maker fill
  carries the adverse move that real limit orders suffer. Unfilled entries are
  cancelled; unfilled exits cross the spread as taker.
* Every order goes through the same hard-coded RiskEngine used in paper trading.

For queue-position-aware fills on L3 data, port the strategy to hftbacktest
(MIT); this engine is the fast iteration loop.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..config import get
from ..data.store import Book
from ..regime import classify, model_enabled, regime_metrics
from ..risk.rules import OrderIntent, RiskEngine, RiskLimits


@dataclass
class Trade:
    side: int
    qty: float
    decision_i: int
    entry_i: int
    exit_i: int
    entry_ts: int
    exit_ts: int
    entry_px: float
    exit_px: float
    decision_mid: float
    exit_mid: float
    fees: float
    pnl_gross: float
    pnl: float
    entry_slip_bps: float
    exit_slip_bps: float
    p_down: float
    p_flat: float
    p_up: float
    regime: str
    exit_reason: str

    @property
    def pnl_bps(self) -> float:
        return self.pnl / (self.entry_px * self.qty) * 1e4


def taker_fill(book: Book, i: int, side: int, qty: float) -> float:
    """VWAP of walking the book at snapshot i. If the recorded depth is not
    enough, the remainder fills 5 bps beyond the last level."""
    px = book.top_ask_px[i] if side > 0 else book.top_bid_px[i]
    sz = book.top_ask_sz[i] if side > 0 else book.top_bid_sz[i]
    left, cost = qty, 0.0
    for p, s in zip(px, sz):
        take = min(left, s)
        cost += take * p
        left -= take
        if left <= 1e-12:
            break
    if left > 1e-12:
        cost += left * px[-1] * (1 + side * 5e-4)
    return cost / qty


def maker_fill(book: Book, i0: int, side: int, limit_px: float, timeout: int) -> int | None:
    """First snapshot after i0 at which a resting limit order at limit_px is
    certainly filled: the market traded through the level (best bid below a
    buy, best ask above a sell). Conservative: being at the level is not enough,
    because we would be at the back of the queue. None if it never happens."""
    n = len(book)
    for j in range(i0 + 1, min(i0 + timeout, n - 1) + 1):
        if side > 0 and book.top_bid_px[j][0] < limit_px:
            return j
        if side < 0 and book.top_ask_px[j][0] > limit_px:
            return j
    return None


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.DataFrame
    metrics: dict
    rejections: dict


def run_backtest(cfg: dict, book: Book, idx: np.ndarray, probs: np.ndarray, label: str = "") -> BacktestResult:
    fee = float(get(cfg, "backtest.fee_bps", 5.0)) / 1e4
    lat = int(get(cfg, "backtest.latency_snapshots", 1))
    size = float(get(cfg, "backtest.order_size", 0.01))
    edge_thr = float(get(cfg, "backtest.entry_edge", 0.2))
    min_conf = float(get(cfg, "backtest.min_confidence", 0.45))
    hold = int(get(cfg, "backtest.hold", 30))
    every = int(get(cfg, "backtest.decision_every", 5))
    allow_short = bool(get(cfg, "backtest.allow_short", True))
    lookback = int(get(cfg, "regime.lookback", 300))
    maker = str(get(cfg, "backtest.execution", "taker")) == "maker"
    maker_fee = float(get(cfg, "backtest.maker_fee_bps", 2.0)) / 1e4
    timeout = int(get(cfg, "backtest.maker_timeout", 10))
    stats = {"maker_posted": 0, "maker_unfilled": 0, "exit_taker_fallbacks": 0}
    blocked_until = -1  # a maker exit is still working: no new entries before it fills

    risk = RiskEngine(RiskLimits.from_cfg(cfg), check_kill_file=False)
    p_at = {int(i): p for i, p in zip(idx, probs)}
    decision_set = set(p_at)  # caller passes indices already spaced `decision_every` apart
    del every
    n = len(book)
    start, end = int(idx[0]), min(int(idx[-1]) + hold + lat + 1, n - 1)
    spread = book.spread_bps

    trades: list[Trade] = []
    rejections: dict[str, int] = {}
    regime_skips = 0
    pos = None  # dict with entry info
    realized = 0.0
    eq_ts, eq_val = [], []
    regime_cache = ("choppy", -10**9)

    def close(i_dec: int, reason: str):
        nonlocal pos, realized, blocked_until
        i_fill = min(i_dec + lat, n - 1)
        exit_rate = fee
        if maker and reason in ("time", "signal_flip"):
            # rest a limit at the touch on our side of the book; cross the spread if it does not fill in time
            lim = float(book.top_ask_px[i_fill][0] if pos["side"] > 0 else book.top_bid_px[i_fill][0])
            stats["maker_posted"] += 1
            j = maker_fill(book, i_fill, -pos["side"], lim, timeout)
            if j is not None:
                i_fill, px, exit_rate = j, lim, maker_fee
            else:
                stats["exit_taker_fallbacks"] += 1
                i_fill = min(i_fill + timeout, n - 1)
                px = taker_fill(book, i_fill, -pos["side"], pos["qty"])
                reason += "_taker"
            blocked_until = i_fill
        else:
            px = taker_fill(book, i_fill, -pos["side"], pos["qty"])
        gross = pos["side"] * pos["qty"] * (px - pos["entry_px"])
        fees = pos["entry_fee"] * pos["qty"] * pos["entry_px"] + exit_rate * pos["qty"] * px
        pnl = gross - fees
        realized += pnl
        risk.on_fill(int(book.ts[i_fill]), -pos["side"] * pos["qty"], realized=pnl)
        risk.mark(0.0)
        trades.append(Trade(
            side=pos["side"], qty=pos["qty"], decision_i=pos["decision_i"], entry_i=pos["entry_i"], exit_i=i_fill,
            entry_ts=int(book.ts[pos["entry_i"]]), exit_ts=int(book.ts[i_fill]), entry_px=pos["entry_px"],
            exit_px=px, decision_mid=pos["decision_mid"], exit_mid=float(book.mid[i_dec]), fees=fees,
            pnl_gross=gross, pnl=pnl, entry_slip_bps=pos["slip"],
            exit_slip_bps=float(-pos["side"] * (px - book.mid[i_dec]) / book.mid[i_dec] * 1e4),
            p_down=float(pos["p"][0]), p_flat=float(pos["p"][1]), p_up=float(pos["p"][2]),
            regime=pos["regime"], exit_reason=reason))
        pos = None

    for i in range(start, end + 1):
        ts = int(book.ts[i])
        risk.roll_day(ts)
        mid = float(book.mid[i])
        if pos is not None and i >= pos["entry_i"]:
            unreal = pos["side"] * pos["qty"] * (mid - pos["entry_px"]) - fee * pos["qty"] * (mid + pos["entry_px"])
            tripped = risk.mark(unreal)
            p = p_at.get(i)
            opposite = p is not None and -pos["side"] * (p[2] - p[0]) > edge_thr
            if tripped or risk.kill_file_present():
                close(i, "kill_switch")
            elif i >= pos["entry_i"] + hold:
                close(i, "time")
            elif opposite:
                close(i, "signal_flip")
        if i % 30 == 0 or i == end:
            unreal = 0.0 if pos is None or i < pos["entry_i"] else pos["side"] * pos["qty"] * (mid - pos["entry_px"])
            eq_ts.append(ts)
            eq_val.append(realized + unreal)
        if pos is not None or i <= blocked_until or i not in decision_set or i > int(idx[-1]):
            continue
        p = p_at[i]
        e = float(p[2] - p[0])
        side = 0
        if e > edge_thr and p[2] >= min_conf:
            side = 1
        elif allow_short and -e > edge_thr and p[0] >= min_conf:
            side = -1
        if side == 0:
            continue
        if i - regime_cache[1] >= 30:   # regime refresh every 30 snapshots
            lab = classify(regime_metrics(book.mid[max(0, i - lookback):i + 1]), cfg)
            regime_cache = (lab, i)
        if not model_enabled(regime_cache[0], cfg):
            regime_skips += 1
            continue
        dec = risk.check(OrderIntent(side, size, "model"), ts, float(spread[i]))
        if not dec.approved:
            for r in dec.reasons:
                rejections[r] = rejections.get(r, 0) + 1
            continue
        i_fill = min(i + lat, n - 1)
        entry_fee = fee
        if maker:
            # join the best bid (long) / best ask (short); cancel if not filled in time
            lim = float(book.top_bid_px[i_fill][0] if side > 0 else book.top_ask_px[i_fill][0])
            stats["maker_posted"] += 1
            j = maker_fill(book, i_fill, side, lim, timeout)
            if j is None:
                stats["maker_unfilled"] += 1
                blocked_until = min(i_fill + timeout, n - 1)
                continue
            i_fill, px, entry_fee = j, lim, maker_fee
        else:
            px = taker_fill(book, i_fill, side, dec.qty)
        risk.on_fill(int(book.ts[i_fill]), side * dec.qty)
        pos = {"side": side, "qty": dec.qty, "decision_i": i, "entry_i": i_fill, "entry_px": px, "entry_fee": entry_fee,
               "decision_mid": mid, "slip": float(side * (px - mid) / mid * 1e4), "p": p,
               "regime": regime_cache[0]}
    if pos is not None:
        close(end, "end_of_data")

    tdf = pd.DataFrame([{**asdict(t), "pnl_bps": t.pnl_bps} for t in trades])
    edf = pd.DataFrame({"ts": eq_ts, "equity": eq_val})
    metrics = summarize(tdf, edf, rejections, regime_skips, label)
    metrics["execution"] = "maker" if maker else "taker"
    if maker:
        posted = stats["maker_posted"]
        metrics.update(stats, maker_fill_rate=(1 - (stats["maker_unfilled"] + stats["exit_taker_fallbacks"]) / posted)
                       if posted else 0.0)
    return BacktestResult(tdf, edf, metrics, rejections)


def summarize(tdf: pd.DataFrame, edf: pd.DataFrame, rejections: dict, regime_skips: int, label: str = "") -> dict:
    eq = edf["equity"].to_numpy() if len(edf) else np.zeros(1)
    dd = float((np.maximum.accumulate(eq) - eq).max()) if len(eq) else 0.0
    m = {"label": label, "trades": int(len(tdf)), "net_pnl": 0.0, "gross_pnl": 0.0, "fees": 0.0,
         "win_rate": 0.0, "avg_net_bps": 0.0, "avg_gross_bps": 0.0, "avg_cost_bps": 0.0,
         "avg_entry_slip_bps": 0.0, "sharpe_per_trade": 0.0, "max_drawdown": dd,
         "regime_skips": int(regime_skips), "risk_rejections": dict(rejections),
         "kill_switch_exits": 0}
    if len(tdf):
        notional = tdf["entry_px"] * tdf["qty"]
        r = tdf["pnl"] / notional * 1e4
        m.update({
            "net_pnl": float(tdf["pnl"].sum()), "gross_pnl": float(tdf["pnl_gross"].sum()),
            "fees": float(tdf["fees"].sum()), "win_rate": float((tdf["pnl"] > 0).mean()),
            "avg_net_bps": float(r.mean()), "avg_gross_bps": float((tdf["pnl_gross"] / notional * 1e4).mean()),
            "avg_cost_bps": float(((tdf["pnl_gross"] - tdf["pnl"]) / notional * 1e4).mean()),
            "avg_entry_slip_bps": float(tdf["entry_slip_bps"].mean()),
            "sharpe_per_trade": float(r.mean() / r.std() * np.sqrt(len(r))) if len(r) > 1 and r.std() > 0 else 0.0,
            "kill_switch_exits": int((tdf["exit_reason"] == "kill_switch").sum()),
        })
    return m
