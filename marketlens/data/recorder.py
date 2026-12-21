"""Live order-book recorder.

Uses ccxt.pro (MIT, bundled in the `ccxt` package) to keep a local L2 book in
sync from the exchange's free public WebSocket, samples it every
`snapshot_interval_s`, and flushes Parquet files. No API key needed.

The same LiveBook class feeds the paper-trading loop.
"""
from __future__ import annotations

import asyncio
import logging
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

from ..config import get, resolve
from . import store

log = logging.getLogger("depthsight.recorder")


def dataset_dir(cfg: dict) -> Path:
    sym = cfg["symbol"].replace("/", "").replace(":", "")
    return resolve(cfg["data_dir"]) / "raw" / f"{cfg['exchange']}_{sym}"


class LiveBook:
    """Maintains the latest book and trades, emits fixed-interval snapshots."""

    def __init__(self, cfg: dict):
        try:  # trust the OS certificate store (antivirus / corporate TLS proxies break certifi)
            import truststore
            truststore.inject_into_ssl()
        except ImportError:
            pass
        import ccxt.pro as ccxtpro  # imported lazily: heavy

        self.cfg = cfg
        self.symbol = cfg["symbol"]
        self.exchange = getattr(ccxtpro, cfg["exchange"])({"enableRateLimit": True})
        self.limit = int(get(cfg, "recorder.book_limit", 1000))
        self.n_bins = int(get(cfg, "recorder.n_bins", 128))
        self.bin_bps = float(get(cfg, "recorder.bin_bps", 1.0))
        self.depth = int(get(cfg, "lob.depth", 10))
        self.ob = None
        self.ob_time = 0.0
        self.bin_size: float | None = None
        self.trades: list = []  # drained by consumers
        self._seen_trade_ids: deque = deque(maxlen=5000)
        self._seen_set: set = set()
        self.stopped = False
        self.errors = 0

    async def _book_loop(self):
        backoff = 1.0
        while not self.stopped:
            try:
                self.ob = await self.exchange.watch_order_book(self.symbol, self.limit)
                self.ob_time = time.time()
                backoff = 1.0
            except Exception as e:  # network hiccups: reconnect with backoff
                self.errors += 1
                log.warning("order book stream error: %s; retry in %.0fs", e, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)

    async def _trade_loop(self):
        backoff = 1.0
        while not self.stopped:
            try:
                trades = await self.exchange.watch_trades(self.symbol)
                for t in trades:
                    tid = t.get("id") or (t["timestamp"], t["price"], t["amount"])
                    if tid in self._seen_set:
                        continue
                    if len(self._seen_trade_ids) == self._seen_trade_ids.maxlen:
                        self._seen_set.discard(self._seen_trade_ids[0])
                    self._seen_trade_ids.append(tid)
                    self._seen_set.add(tid)
                    self.trades.append((int(t["timestamp"]), float(t["price"]),
                                        float(t["amount"]), t.get("side") == "buy"))
                backoff = 1.0
            except Exception as e:
                self.errors += 1
                log.warning("trade stream error: %s; retry in %.0fs", e, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)

    def snapshot(self) -> dict | None:
        ob = self.ob
        if ob is None or not ob["bids"] or not ob["asks"]:
            return None
        bids, asks = ob["bids"], ob["asks"]
        best_bid, best_ask = float(bids[0][0]), float(asks[0][0])
        mid = (best_bid + best_ask) / 2
        if self.bin_size is None:
            self.bin_size = store.nice_bin_size(mid, self.bin_bps)
            log.info("bin size fixed at %s for this session", self.bin_size)
        bin_lo = int(np.floor(mid / self.bin_size)) - self.n_bins // 2
        tbp, tbs = store.top_levels(bids, self.depth)
        tap, tas = store.top_levels(asks, self.depth)
        return {
            "ts": int(time.time() * 1000), "mid": mid, "best_bid": best_bid, "best_ask": best_ask,
            "bin_size": self.bin_size, "bin_lo": bin_lo,
            "bid_bins": store.bin_levels(bids, self.bin_size, bin_lo, self.n_bins),
            "ask_bins": store.bin_levels(asks, self.bin_size, bin_lo, self.n_bins),
            "top_bid_px": tbp, "top_bid_sz": tbs, "top_ask_px": tap, "top_ask_sz": tas,
            "book_age_s": time.time() - self.ob_time,
        }

    def drain_trades(self) -> list[tuple]:
        out, self.trades = self.trades, []
        return out

    def start(self) -> list[asyncio.Task]:
        return [asyncio.create_task(self._book_loop()), asyncio.create_task(self._trade_loop())]

    async def close(self):
        self.stopped = True
        try:
            await self.exchange.close()
        except Exception:
            pass


def _flush(out: Path, snaps: list[dict], trades: list[tuple]) -> None:
    if not snaps:
        return
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime(snaps[0]["ts"] / 1000))
    cols = [c for c in snaps[0] if c != "book_age_s"]
    rows = {c: [s[c] for s in snaps] for c in cols}
    store.write_parquet(store.snapshots_table(rows), out / f"snapshots_{stamp}.parquet")
    if trades:
        t = np.array(trades, dtype=object)
        tr = store.Trades(t[:, 0].astype(np.int64), t[:, 1].astype(float),
                          t[:, 2].astype(float), t[:, 3].astype(bool))
        store.write_parquet(store.trades_table(tr), out / f"trades_{stamp}.parquet")
    log.info("flushed %d snapshots, %d trades -> %s", len(snaps), len(trades), stamp)


async def record(cfg: dict, minutes: float | None = None) -> Path:
    out = dataset_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    lb = LiveBook(cfg)
    tasks = lb.start()
    interval = float(get(cfg, "recorder.snapshot_interval_s", 1.0))
    flush_every = int(get(cfg, "recorder.flush_every", 600))
    deadline = time.time() + minutes * 60 if minutes else None
    snaps: list[dict] = []
    trade_buf: list[tuple] = []
    log.info("recording %s %s -> %s", cfg["exchange"], cfg["symbol"], out)
    try:
        next_t = time.time()
        while deadline is None or time.time() < deadline:
            next_t += interval
            await asyncio.sleep(max(0.0, next_t - time.time()))
            s = lb.snapshot()
            if s is None or s["book_age_s"] > 30:
                continue
            snaps.append(s)
            trade_buf.extend(lb.drain_trades())
            if len(snaps) % 60 == 0:
                log.info("%d snapshots, mid %.2f, %d trades buffered", len(snaps), s["mid"], len(trade_buf))
            if len(snaps) >= flush_every:
                _flush(out, snaps, trade_buf)
                snaps, trade_buf = [], []
    finally:
        _flush(out, snaps, trade_buf)
        await lb.close()
        for t in tasks:
            t.cancel()
    return out


def run_async(coro):
    """aiodns (used by ccxt) needs a selector event loop on Windows."""
    if sys.platform == "win32":
        return asyncio.run(coro, loop_factory=asyncio.SelectorEventLoop)
    return asyncio.run(coro)
