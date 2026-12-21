"""Glue: run a trained model over a dataset and backtest it."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from ..config import deep_merge, get, resolve
from ..data.store import Book, Trades, load_book, load_trades, segments
from ..models.train import load_run, make_builder, predict_proba
from .engine import BacktestResult, run_backtest

log = logging.getLogger("marketlens.backtest")


def effective_cfg(cfg: dict, ckpt: dict) -> dict:
    """Current trading/risk settings, but the input shapes the model was trained with."""
    trained = ckpt["cfg"]
    return deep_merge(cfg, {k: trained[k] for k in ("heatmap", "lob", "labels", "model") if k in trained})


def decision_indices(book: Book, builder, cfg: dict, t_from: int | None = None) -> np.ndarray:
    every = int(get(cfg, "backtest.decision_every", 5))
    margin = int(get(cfg, "backtest.hold", 30)) + int(get(cfg, "backtest.latency_snapshots", 1)) + 1
    out = []
    for a, b in segments(book):
        lo, hi = a + builder.min_index, b - margin
        if hi > lo:
            out.append(np.arange(lo, hi, every))
    idx = np.concatenate(out) if out else np.zeros(0, np.int64)
    if t_from is not None:
        idx = idx[book.ts[idx] >= t_from]
    return idx


def evaluate(cfg: dict, run_dir: str | Path, book: Book, trades: Trades, t_from: int | None = None,
             label: str = "") -> tuple[BacktestResult, object, np.ndarray, np.ndarray]:
    model, ckpt = load_run(run_dir)
    eff = effective_cfg(cfg, ckpt)
    builder = make_builder(eff, book, trades)
    idx = decision_indices(book, builder, eff, t_from)
    if len(idx) == 0:
        raise ValueError("no decision points: dataset too short for the model's window")
    probs = predict_proba(model, builder, idx)
    return run_backtest(eff, book, idx, probs, label=label), builder, idx, probs


def backtest_run(cfg: dict, run_dir: str | Path, dataset: str | Path | None = None) -> dict:
    """Results go to run_dir/backtest, or run_dir/backtest_maker for limit-order execution,
    so a maker what-if never overwrites the main (taker) results."""
    run_dir = Path(run_dir)
    _, ckpt = load_run(run_dir)
    ds = Path(dataset) if dataset else Path(ckpt["dataset"])
    same = Path(ckpt["dataset"]).resolve() == ds.resolve()
    book, trades = load_book(ds), load_trades(ds)
    # on the training dataset, only the untouched test split counts
    res, _, idx, probs = evaluate(cfg, run_dir, book, trades, t_from=ckpt["ts_test_start"] if same else None,
                                  label=ds.name)
    out = run_dir / ("backtest_maker" if res.metrics.get("execution") == "maker" else "backtest")
    out.mkdir(exist_ok=True)
    res.trades.to_parquet(out / "trades.parquet")
    res.equity.to_parquet(out / "equity.parquet")
    np.savez_compressed(out / "signals.npz", idx=idx, probs=probs)
    meta = {**res.metrics, "dataset": str(ds), "test_split_only": same}
    (out / "metrics.json").write_text(json.dumps(meta, indent=2))
    return meta


def list_runs(cfg: dict) -> list[Path]:
    root = resolve(cfg["runs_dir"])
    return sorted([p for p in root.glob("*") if (p / "model.pt").exists()], key=lambda p: p.name)
