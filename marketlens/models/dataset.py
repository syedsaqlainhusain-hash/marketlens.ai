"""Samples, labels and leakage-safe chronological splits."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from ..data.store import Book, segments
from ..vision.heatmap import ClipBuilder

CLASS_NAMES = ["down", "flat", "up"]


def valid_indices(book: Book, builder: ClipBuilder, horizon: int, stride: int = 1) -> np.ndarray:
    out = []
    for a, b in segments(book):
        lo, hi = a + builder.min_index, b - horizon - 1
        if hi > lo:
            out.append(np.arange(lo, hi + 1, stride))
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def forward_return_bps(book: Book, idx: np.ndarray, horizon: int) -> np.ndarray:
    return (book.mid[idx + horizon] / book.mid[idx] - 1) * 1e4


def make_labels(fwd_bps: np.ndarray, threshold_bps: float) -> np.ndarray:
    y = np.ones(len(fwd_bps), np.int64)
    y[fwd_bps > threshold_bps] = 2
    y[fwd_bps < -threshold_bps] = 0
    return y


def chrono_split(idx: np.ndarray, val_frac: float, test_frac: float, purge: int):
    """Train | val | test in time order, dropping `purge` snapshots at each
    boundary so no label window or input window straddles two splits."""
    n = len(idx)
    i_test = n - int(n * test_frac)
    i_val = i_test - int(n * val_frac)
    train, val, test = idx[:i_val], idx[i_val:i_test], idx[i_test:]
    if len(val):
        train = train[train < val[0] - purge]
    if len(test):
        val = val[val < test[0] - purge]
    return train, val, test


class ClipDataset(Dataset):
    def __init__(self, builder: ClipBuilder, idx: np.ndarray, y: np.ndarray | None, kind: str):
        self.b, self.idx, self.y, self.kind = builder, idx, y, kind

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, k: int):
        i = int(self.idx[k])
        x = self.b.video(i) if self.kind == "video" else self.b.lob_features(i)
        y = int(self.y[k]) if self.y is not None else -1
        return torch.from_numpy(x), y
