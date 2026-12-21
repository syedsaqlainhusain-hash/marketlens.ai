"""Storage format shared by the live recorder and the synthetic simulator.

A dataset is a directory holding:
  snapshots_*.parquet  one row per book snapshot
  trades_*.parquet     one row per trade
  events.parquet       (synthetic only) ground-truth liquidity events

Snapshot columns
  ts           int64   epoch ms
  mid, best_bid, best_ask  float64
  bin_size     float64 absolute price width of one bin (fixed per recording session)
  bin_lo       int64   absolute bin index (floor(price / bin_size)) of bid_bins[0]
  bid_bins     list<float32>[n_bins]  resting bid size per bin
  ask_bins     list<float32>[n_bins]  resting ask size per bin
  top_bid_px, top_bid_sz, top_ask_px, top_ask_sz  list<float64>[10]  raw top levels

Trade columns: ts int64, price float64, amount float64, is_buy bool (taker side).
Storing a binned absolute-price grid keeps a day of 1 s snapshots near 100 MB
while still letting walls stay put on screen as the mid moves.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

LIST_COLS = ["bid_bins", "ask_bins", "top_bid_px", "top_bid_sz", "top_ask_px", "top_ask_sz"]


@dataclass
class Book:
    ts: np.ndarray
    mid: np.ndarray
    best_bid: np.ndarray
    best_ask: np.ndarray
    bin_size: np.ndarray
    bin_lo: np.ndarray
    bid_bins: np.ndarray  # (N, n_bins)
    ask_bins: np.ndarray
    top_bid_px: np.ndarray  # (N, depth)
    top_bid_sz: np.ndarray
    top_ask_px: np.ndarray
    top_ask_sz: np.ndarray

    def __len__(self) -> int:
        return len(self.ts)

    def slice(self, a: int, b: int) -> "Book":
        return Book(**{k: getattr(self, k)[a:b] for k in self.__dataclass_fields__})

    @property
    def spread_bps(self) -> np.ndarray:
        return (self.best_ask - self.best_bid) / self.mid * 1e4


@dataclass
class Trades:
    ts: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    price: np.ndarray = field(default_factory=lambda: np.zeros(0))
    amount: np.ndarray = field(default_factory=lambda: np.zeros(0))
    is_buy: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))

    def __len__(self) -> int:
        return len(self.ts)

    def between(self, t0: int, t1: int) -> "Trades":
        """Trades with t0 < ts <= t1."""
        a = np.searchsorted(self.ts, t0, side="right")
        b = np.searchsorted(self.ts, t1, side="right")
        return Trades(self.ts[a:b], self.price[a:b], self.amount[a:b], self.is_buy[a:b])


# ---------------------------------------------------------------- writing

def snapshots_table(rows: dict[str, list]) -> pa.Table:
    arrays = {}
    for k, v in rows.items():
        if k in ("bid_bins", "ask_bins"):
            arrays[k] = pa.array([np.asarray(x, np.float32) for x in v], type=pa.list_(pa.float32()))
        elif k in LIST_COLS:
            arrays[k] = pa.array([np.asarray(x, np.float64) for x in v], type=pa.list_(pa.float64()))
        elif k in ("ts", "bin_lo"):
            arrays[k] = pa.array(np.asarray(v, np.int64))
        else:
            arrays[k] = pa.array(np.asarray(v, np.float64))
    return pa.table(arrays)


def book_to_table(book: Book) -> pa.Table:
    rows = {k: getattr(book, k) for k in book.__dataclass_fields__}
    rows = {k: (list(v) if k in LIST_COLS else v) for k, v in rows.items()}
    return snapshots_table(rows)


def trades_table(tr: Trades) -> pa.Table:
    return pa.table({
        "ts": pa.array(np.asarray(tr.ts, np.int64)),
        "price": pa.array(np.asarray(tr.price, np.float64)),
        "amount": pa.array(np.asarray(tr.amount, np.float64)),
        "is_buy": pa.array(np.asarray(tr.is_buy, bool)),
    })


def write_parquet(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)


# ---------------------------------------------------------------- reading

def _to_arrow(rel) -> pa.Table:
    for name in ("to_arrow_table", "fetch_arrow_table", "arrow"):
        fn = getattr(rel, name, None)
        if fn is not None:
            out = fn()
            return out.read_all() if hasattr(out, "read_all") else out
    raise RuntimeError("duckdb result cannot be converted to arrow")


def _list_matrix(col: pa.ChunkedArray, dtype) -> np.ndarray:
    arr = col.combine_chunks()
    n = len(arr)
    if n == 0:
        return np.zeros((0, 0), dtype)
    flat = arr.flatten().to_numpy(zero_copy_only=False).astype(dtype, copy=False)
    return flat.reshape(n, -1)


def load_book(dataset: str | Path, t0: int | None = None, t1: int | None = None) -> Book:
    dataset = Path(dataset)
    files = sorted(dataset.glob("snapshots_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no snapshots_*.parquet in {dataset}")
    glob = (dataset / "snapshots_*.parquet").as_posix()
    where = []
    if t0 is not None:
        where.append(f"ts >= {int(t0)}")
    if t1 is not None:
        where.append(f"ts <= {int(t1)}")
    sql = f"SELECT * FROM read_parquet('{glob}')"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY ts"
    con = duckdb.connect()
    tbl = _to_arrow(con.sql(sql))
    con.close()
    g = lambda c: tbl.column(c).to_numpy()  # noqa: E731
    return Book(
        ts=g("ts").astype(np.int64), mid=g("mid"), best_bid=g("best_bid"), best_ask=g("best_ask"),
        bin_size=g("bin_size"), bin_lo=g("bin_lo").astype(np.int64),
        bid_bins=_list_matrix(tbl.column("bid_bins"), np.float32),
        ask_bins=_list_matrix(tbl.column("ask_bins"), np.float32),
        top_bid_px=_list_matrix(tbl.column("top_bid_px"), np.float64),
        top_bid_sz=_list_matrix(tbl.column("top_bid_sz"), np.float64),
        top_ask_px=_list_matrix(tbl.column("top_ask_px"), np.float64),
        top_ask_sz=_list_matrix(tbl.column("top_ask_sz"), np.float64),
    )


def load_trades(dataset: str | Path, t0: int | None = None, t1: int | None = None) -> Trades:
    dataset = Path(dataset)
    if not list(dataset.glob("trades_*.parquet")):
        return Trades()
    glob = (dataset / "trades_*.parquet").as_posix()
    where = []
    if t0 is not None:
        where.append(f"ts >= {int(t0)}")
    if t1 is not None:
        where.append(f"ts <= {int(t1)}")
    sql = f"SELECT ts, price, amount, is_buy FROM read_parquet('{glob}')"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY ts"
    con = duckdb.connect()
    tbl = _to_arrow(con.sql(sql))
    con.close()
    return Trades(
        ts=tbl.column("ts").to_numpy().astype(np.int64),
        price=tbl.column("price").to_numpy().astype(np.float64),
        amount=tbl.column("amount").to_numpy().astype(np.float64),
        is_buy=tbl.column("is_buy").to_numpy(zero_copy_only=False).astype(bool),
    )


def dataset_summary(dataset: str | Path) -> dict:
    dataset = Path(dataset)
    glob = (dataset / "snapshots_*.parquet").as_posix()
    con = duckdb.connect()
    try:
        n, t0, t1, lo, hi = con.sql(
            f"SELECT count(*), min(ts), max(ts), min(mid), max(mid) FROM read_parquet('{glob}')"
        ).fetchall()[0]
    finally:
        con.close()
    return {"snapshots": int(n), "start_ms": t0, "end_ms": t1,
            "hours": (t1 - t0) / 3.6e6 if n else 0.0, "min_mid": lo, "max_mid": hi}


def segments(book: Book, max_gap_factor: float = 5.0) -> list[tuple[int, int]]:
    """Contiguous [a, b) index ranges with no time gap or bin-size change."""
    n = len(book)
    if n == 0:
        return []
    dt = np.diff(book.ts)
    typical = float(np.median(dt)) if len(dt) else 1000.0
    breaks = np.where((dt > max_gap_factor * typical) | (np.diff(book.bin_size) != 0))[0] + 1
    edges = [0, *breaks.tolist(), n]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1) if edges[i + 1] > edges[i]]


def nice_bin_size(mid: float, bin_bps: float) -> float:
    """Round mid * bps to 2 significant figures so bins stay readable (e.g. 10.0)."""
    raw = mid * bin_bps / 1e4
    exp = np.floor(np.log10(raw))
    return float(np.round(raw / 10 ** (exp - 1)) * 10 ** (exp - 1))


def bin_levels(levels, bin_size: float, bin_lo: int, n_bins: int) -> np.ndarray:
    """Aggregate [[price, amount], ...] into a fixed absolute grid."""
    out = np.zeros(n_bins, np.float32)
    if len(levels) == 0:
        return out
    arr = np.asarray([lv[:2] for lv in levels], np.float64)
    idx = np.floor(arr[:, 0] / bin_size).astype(np.int64) - bin_lo
    ok = (idx >= 0) & (idx < n_bins)
    np.add.at(out, idx[ok], arr[ok, 1].astype(np.float32))
    return out


def top_levels(levels, depth: int) -> tuple[np.ndarray, np.ndarray]:
    px = np.zeros(depth)
    sz = np.zeros(depth)
    for i, lv in enumerate(levels[:depth]):
        px[i], sz[i] = lv[0], lv[1]
    if 0 < len(levels) < depth:  # pad with the last price so features stay finite
        px[len(levels):] = px[len(levels) - 1]
    return px, sz
