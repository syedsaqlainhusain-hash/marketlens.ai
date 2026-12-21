"""Deterministic regime classification: trending | choppy | news.

The Regime agent shows these numbers to the LLM and lets it pick a label, but
this function is the fallback and the backtester uses it directly, so
backtests stay reproducible.
"""
from __future__ import annotations

import numpy as np

from .config import get


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


def regime_metrics(mid: np.ndarray, short: int = 30) -> dict:
    r = np.diff(np.log(mid)) * 1e4
    if len(r) < 2 * short:
        return {"trend_ratio": 0.0, "vol_base_bps": 0.0, "vol_short_bps": 0.0, "vol_ratio": 1.0,
                "shock_z": 0.0, "net_move_bps": 0.0}
    base, recent = r[:-short], r[-short:]
    path = np.abs(r).sum()
    vb = _rms(base)          # RMS, so a one-way move counts as volatility
    vs = _rms(recent)
    return {"trend_ratio": float(abs(r.sum()) / path) if path else 0.0,
            "vol_base_bps": vb, "vol_short_bps": vs, "vol_ratio": vs / vb if vb > 0 else 1.0,
            # recent net move in units of what baseline noise would produce over the same time
            "shock_z": float(abs(recent.sum()) / (vb * np.sqrt(short))) if vb > 0 else 0.0,
            "net_move_bps": float(r.sum())}


def classify(m: dict, cfg: dict) -> str:
    if m["vol_ratio"] >= float(get(cfg, "regime.news_vol_mult", 2.0)) or \
            m["shock_z"] >= float(get(cfg, "regime.shock_z", 4.0)):
        return "news"
    if m["trend_ratio"] >= float(get(cfg, "regime.trend_ratio", 0.35)):
        return "trending"
    return "choppy"


def model_enabled(label: str, cfg: dict) -> bool:
    return label not in set(get(cfg, "regime.disable_in", ["news"]))
