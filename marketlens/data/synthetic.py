"""Synthetic limit-order-book simulator with labelled liquidity events.

Lets the whole pipeline run before weeks of real data exist, and gives the
Red Team agent a way to manufacture crash days and fake spoofing.

The price follows a latent pressure s_t (visible as book imbalance) plus a
hidden component h_t that only liquidity events reveal:
  spoof     a large wall appears away from the touch, attracts no trades, and is
            pulled when price gets close. A bid spoof hides selling (h < 0).
  absorb    a large wall near the touch is eaten by trades; once it is gone price
            breaks out through it.
  vacuum    liquidity on one side thins out, then price moves sharply into it.
  crash     scripted large move with a liquidity drought (stress scenarios).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa

from . import store


@dataclass
class SynthParams:
    hours: float = 6.0
    dt_ms: int = 1000
    start_ms: int = 1_767_225_600_000  # 2026-01-01
    mid0: float = 100_000.0
    tick: float = 0.1
    bin_bps: float = 1.0
    n_bins: int = 128
    depth: int = 10
    base_depth: float = 2.0
    depth_mult: float = 1.0
    spread_ticks: int = 1
    vol_bps: float = 1.0
    signal_k: float = 0.2
    imbalance_gamma: float = 0.9
    ar: float = 0.97
    latent_sd: float = 0.22
    spoof_rate: float = 1 / 500
    absorb_rate: float = 1 / 700
    vacuum_rate: float = 1 / 900
    spoof_informative: bool = True
    trade_rate: float = 2.0
    refill: float = 0.35
    crash_at: float | None = None   # fraction of the run
    crash_bps: float = 0.0
    crash_steps: int = 90
    seed: int = 0
    scenario: str = "baseline"


SCENARIOS: dict[str, dict] = {
    "baseline": {},
    "flash_crash": {"crash_at": 0.5, "crash_bps": -400.0, "crash_steps": 60, "vol_bps": 2.0},
    "pump": {"crash_at": 0.5, "crash_bps": 350.0, "crash_steps": 90, "vol_bps": 2.0},
    "spoof_storm": {"spoof_rate": 1 / 60, "spoof_informative": False},
    "choppy": {"signal_k": 0.0, "vol_bps": 2.5, "spoof_rate": 1 / 2000, "absorb_rate": 1 / 3000},
    "liquidity_drought": {"depth_mult": 0.1, "spread_ticks": 40, "vol_bps": 1.5},
}


@dataclass
class _Wall:
    kind: str          # spoof | absorb
    side: str          # bid | ask
    abs_bin: int
    size: float
    start: int
    end: int           # planned end step (spoof)
    traded: float = 0.0
    peak: float = 0.0


@dataclass
class SynthResult:
    book: store.Book
    trades: store.Trades
    events: list[dict] = field(default_factory=list)
    params: SynthParams | None = None


def _split(total: float, rng) -> np.ndarray:
    k = int(rng.integers(1, 4))
    return np.full(k, total / k)


def simulate(p: SynthParams) -> SynthResult:
    rng = np.random.default_rng(p.seed)
    n_steps = int(p.hours * 3600 * 1000 / p.dt_ms)
    bs = store.nice_bin_size(p.mid0, p.bin_bps)
    nb, half = p.n_bins, p.n_bins // 2

    # absolute-bin liquidity array, recentred when the mid drifts near an edge
    G = nb * 8
    offset = int(np.floor(p.mid0 / bs)) - G // 2
    liq = np.zeros(G)

    def target(mid: float, s: float, vac_side: str | None, vac_mult: float, dm: float) -> np.ndarray:
        centers = (offset + np.arange(G) + 0.5) * bs
        d = (centers - mid) / bs
        ad = np.abs(d)
        base = p.base_depth * dm * (1 + 0.08 * ad)
        decay = np.exp(-ad / 6.0)
        mult = np.where(d < 0, np.exp(p.imbalance_gamma * s * decay), np.exp(-p.imbalance_gamma * s * decay))
        if vac_side == "ask":
            mult = np.where((d > 0) & (d < 10), mult * vac_mult, mult)
        elif vac_side == "bid":
            mult = np.where((d < 0) & (d > -10), mult * vac_mult, mult)
        return base * mult

    mid = p.mid0
    liq[:] = target(mid, 0.0, None, 1.0, p.depth_mult)
    s, h = 0.0, 0.0
    walls: list[_Wall] = []
    vac: dict | None = None
    events: list[dict] = []
    crash_start = int(p.crash_at * n_steps) if p.crash_at is not None else -1

    cols = {k: [] for k in ["ts", "mid", "best_bid", "best_ask", "bin_size", "bin_lo", "bid_bins", "ask_bins",
                            "top_bid_px", "top_bid_sz", "top_ask_px", "top_ask_sz"]}
    t_ts, t_px, t_amt, t_buy = [], [], [], []

    for step in range(n_steps):
        ts = p.start_ms + step * p.dt_ms
        # ---- latent dynamics
        s = p.ar * s + rng.normal(0, p.latent_sd)
        h *= 0.95
        vol_mult = 1.0
        dm = p.depth_mult
        for w in walls:  # aggressors keep leaning on an absorption wall until it breaks
            if w.kind == "absorb":
                h = max(h, 1.3) if w.side == "ask" else min(h, -1.3)
        ret = p.signal_k * (s + h) + p.vol_bps * rng.normal()
        in_crash = crash_start >= 0 and crash_start <= step < crash_start + p.crash_steps
        if in_crash:
            ret += p.crash_bps / p.crash_steps
            vol_mult = 3.0
            dm *= 0.2
            if step == crash_start:
                events.append({"kind": "crash", "ts_start": ts, "ts_end": ts + p.crash_steps * p.dt_ms,
                               "side": "bid" if p.crash_bps < 0 else "ask", "price": mid, "size": 0.0})
        ret += (vol_mult - 1) * p.vol_bps * rng.normal()

        # ---- start events
        busy = {w.kind for w in walls}
        if "spoof" not in busy and rng.random() < p.spoof_rate:
            side = "bid" if rng.random() < 0.5 else "ask"
            dist = int(rng.integers(6, 13))
            ab = int(np.floor(mid / bs)) + (-dist if side == "bid" else dist)
            size = p.base_depth * rng.uniform(20, 40)
            walls.append(_Wall("spoof", side, ab, size, step, step + int(rng.integers(15, 46)), peak=size))
            if p.spoof_informative:
                h += -3.0 if side == "bid" else 3.0   # bid spoof hides selling
            else:
                h += rng.normal(0, 0.8)
        if "absorb" not in busy and rng.random() < p.absorb_rate:
            side = "ask" if rng.random() < 0.5 else "bid"
            dist = int(rng.integers(2, 5))
            ab = int(np.floor(mid / bs)) + (dist if side == "ask" else -dist)
            size = p.base_depth * rng.uniform(25, 45)
            walls.append(_Wall("absorb", side, ab, size, step, step + 10_000, peak=size))
            h += 1.4 if side == "ask" else -1.4       # aggressors push into the wall
        if vac is None and rng.random() < p.vacuum_rate:
            side = "ask" if rng.random() < 0.5 else "bid"
            vac = {"side": side, "start": step, "end": step + int(rng.integers(15, 30)), "fired": False}
            events.append({"kind": "vacuum", "ts_start": ts, "ts_end": ts + (vac["end"] - step) * p.dt_ms,
                           "side": side, "price": mid, "size": 0.0})
        if vac is not None:
            if not vac["fired"] and step - vac["start"] >= 8:   # thin first, then move
                h += 4.0 if vac["side"] == "ask" else -4.0
                vac["fired"] = True
            if step >= vac["end"]:
                vac = None

        new_mid = mid * (1 + ret / 1e4)

        # ---- walls interact with price
        survivors = []
        for w in walls:
            lo_px, hi_px = w.abs_bin * bs, (w.abs_bin + 1) * bs
            if w.kind == "spoof":
                near = (w.side == "bid" and new_mid - hi_px < 2 * bs) or (w.side == "ask" and lo_px - new_mid < 2 * bs)
                if near or step >= w.end:
                    events.append({"kind": "spoof", "ts_start": p.start_ms + w.start * p.dt_ms, "ts_end": ts,
                                   "side": w.side, "price": (lo_px + hi_px) / 2, "size": w.peak, "traded": 0.0})
                    continue
            else:  # absorb: price cannot pass until the wall is eaten
                if w.side == "ask" and new_mid >= lo_px - p.tick:
                    excess = (new_mid - lo_px) / bs + 0.5
                    eat = min(w.size, p.base_depth * (3 + 4 * max(excess, 0)) * rng.uniform(0.6, 1.4))
                    w.size -= eat
                    w.traded += eat
                    for part in _split(eat, rng):
                        t_ts.append(ts - int(rng.integers(0, p.dt_ms))); t_px.append(lo_px + p.tick)
                        t_amt.append(float(part)); t_buy.append(True)
                    new_mid = min(new_mid, lo_px - p.tick)
                elif w.side == "bid" and new_mid <= hi_px + p.tick:
                    excess = (hi_px - new_mid) / bs + 0.5
                    eat = min(w.size, p.base_depth * (3 + 4 * max(excess, 0)) * rng.uniform(0.6, 1.4))
                    w.size -= eat
                    w.traded += eat
                    for part in _split(eat, rng):
                        t_ts.append(ts - int(rng.integers(0, p.dt_ms))); t_px.append(hi_px - p.tick)
                        t_amt.append(float(part)); t_buy.append(False)
                    new_mid = max(new_mid, hi_px + p.tick)
                if w.size <= 1e-9:
                    events.append({"kind": "absorb", "ts_start": p.start_ms + w.start * p.dt_ms, "ts_end": ts,
                                   "side": w.side, "price": (lo_px + hi_px) / 2, "size": w.peak, "traded": w.traded})
                    h += 4.0 if w.side == "ask" else -4.0   # breakout
                    continue
                if step - w.start > 600:  # never reached: quietly cancelled, not labelled
                    continue
            survivors.append(w)
        walls = survivors

        # ---- price crossing consumes resting liquidity
        if new_mid != mid:
            a = int(np.floor(min(mid, new_mid) / bs)) - offset
            b = int(np.floor(max(mid, new_mid) / bs)) - offset
            a, b = max(a, 0), min(b, G - 1)
            if b > a:
                is_buy = new_mid > mid
                for k in range(a + 1, b + 1) if is_buy else range(a, b):
                    vol = liq[k] * rng.uniform(0.6, 1.0)
                    if vol > 1e-6:
                        t_ts.append(ts - int(rng.integers(0, p.dt_ms))); t_px.append((offset + k + 0.5) * bs)
                        t_amt.append(float(vol)); t_buy.append(bool(is_buy))
                    liq[k] *= 0.1
        mid = new_mid

        # ---- recentre storage if needed
        c = int(np.floor(mid / bs)) - offset
        if c < G // 4 or c > 3 * G // 4:
            shift = c - G // 2
            liq = np.roll(liq, -shift)
            if shift > 0:
                liq[-shift:] = 0
            else:
                liq[:-shift] = 0
            offset += shift
            liq = np.where(liq == 0, target(mid, s, None, 1.0, dm), liq)

        # ---- book refills toward its target shape
        tgt = target(mid, s, vac["side"] if vac and step - vac["start"] < 12 else None, 0.05, dm)
        liq += p.refill * (tgt * rng.lognormal(0, 0.3, G) - liq)
        liq = np.maximum(liq, 0)

        # ---- background trades at the touch
        half_spread = p.spread_ticks * p.tick / 2
        best_bid = np.floor((mid - half_spread) / p.tick) * p.tick
        best_ask = best_bid + p.spread_ticks * p.tick
        n_tr = rng.poisson(p.trade_rate * vol_mult)
        pb = 1 / (1 + np.exp(-0.8 * (s + h)))
        for _ in range(n_tr):
            buy = rng.random() < pb
            t_ts.append(ts - int(rng.integers(0, p.dt_ms))); t_px.append(best_ask if buy else best_bid)
            t_amt.append(float(rng.lognormal(-3.0, 1.0))); t_buy.append(bool(buy))

        # ---- snapshot
        bin_lo = int(np.floor(mid / bs)) - half
        idx = bin_lo - offset + np.arange(nb)
        ok = (idx >= 0) & (idx < G)
        window = np.zeros(nb)
        window[ok] = liq[idx[ok]]
        mid_bin = half  # bin containing mid
        bid_bins = np.zeros(nb, np.float32)
        ask_bins = np.zeros(nb, np.float32)
        bid_bins[:mid_bin] = window[:mid_bin]
        ask_bins[mid_bin + 1:] = window[mid_bin + 1:]
        bid_bins[mid_bin] = window[mid_bin] / 2
        ask_bins[mid_bin] = window[mid_bin] / 2
        for w in walls:
            j = w.abs_bin - bin_lo
            if 0 <= j < nb:
                (bid_bins if w.side == "bid" else ask_bins)[j] += w.size
        top_bp = best_bid - np.arange(p.depth) * p.tick
        top_ap = best_ask + np.arange(p.depth) * p.tick
        per_tick = p.tick / bs
        jb = np.clip(np.floor(top_bp / bs).astype(int) - bin_lo, 0, nb - 1)
        ja = np.clip(np.floor(top_ap / bs).astype(int) - bin_lo, 0, nb - 1)
        top_bs = np.maximum(bid_bins[jb], window[jb]) * per_tick * rng.lognormal(0, 0.5, p.depth) + 1e-4
        top_as = np.maximum(ask_bins[ja], window[ja]) * per_tick * rng.lognormal(0, 0.5, p.depth) + 1e-4

        cols["ts"].append(ts); cols["mid"].append(mid); cols["best_bid"].append(best_bid)
        cols["best_ask"].append(best_ask); cols["bin_size"].append(bs); cols["bin_lo"].append(bin_lo)
        cols["bid_bins"].append(bid_bins); cols["ask_bins"].append(ask_bins)
        cols["top_bid_px"].append(top_bp); cols["top_bid_sz"].append(top_bs)
        cols["top_ask_px"].append(top_ap); cols["top_ask_sz"].append(top_as)

    book = store.Book(
        ts=np.asarray(cols["ts"], np.int64), mid=np.asarray(cols["mid"]), best_bid=np.asarray(cols["best_bid"]),
        best_ask=np.asarray(cols["best_ask"]), bin_size=np.asarray(cols["bin_size"]),
        bin_lo=np.asarray(cols["bin_lo"], np.int64),
        bid_bins=np.stack(cols["bid_bins"]), ask_bins=np.stack(cols["ask_bins"]),
        top_bid_px=np.stack(cols["top_bid_px"]), top_bid_sz=np.stack(cols["top_bid_sz"]),
        top_ask_px=np.stack(cols["top_ask_px"]), top_ask_sz=np.stack(cols["top_ask_sz"]),
    )
    order = np.argsort(np.asarray(t_ts), kind="stable")
    trades = store.Trades(np.asarray(t_ts, np.int64)[order], np.asarray(t_px)[order],
                          np.asarray(t_amt)[order], np.asarray(t_buy, bool)[order])
    return SynthResult(book, trades, events, p)


def make_params(scenario: str = "baseline", **kw) -> SynthParams:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {sorted(SCENARIOS)}")
    args = {**SCENARIOS[scenario], **kw, "scenario": scenario}
    return SynthParams(**args)


def save(res: SynthResult, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    for f in list(out.glob("snapshots_*.parquet")) + list(out.glob("trades_*.parquet")):
        f.unlink()
    store.write_parquet(store.book_to_table(res.book), out / "snapshots_000.parquet")
    store.write_parquet(store.trades_table(res.trades), out / "trades_000.parquet")
    if res.events:
        keys = sorted({k for e in res.events for k in e})
        tbl = pa.table({k: [e.get(k) for e in res.events] for k in keys})
        store.write_parquet(tbl, out / "events.parquet")
    if res.params is not None:
        import json
        (out / "params.json").write_text(json.dumps(asdict(res.params), indent=2))
    return out
