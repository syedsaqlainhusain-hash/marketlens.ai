"""Liquidity-event detection. Labels come almost free:

  a large resting order that disappears with little trading at its price was PULLED
  (spoofing-like); one that disappears while trades print at its price, or that
  price trades through, was ABSORBED.

Two detectors:
  detect_walls(book, trades)  episode tracker over the full recording (makes labels)
  detect_in_clip(raw)         OpenCV connected components on one heatmap frame
                              (used by the post-mortem agent to annotate frames)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from ..data.store import Book, Trades


def local_ref(arr: np.ndarray, w: int = 9) -> np.ndarray:
    """Median of the w neighbouring price bins (along the last axis), ignoring
    empty bins. A wall is a bin that is k times brighter than its neighbours."""
    pad = w // 2
    a = np.where(arr > 0, arr, np.nan).astype(np.float64)
    a = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(pad, pad)], mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(a, w, axis=-1)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref = np.nanmedian(win, axis=-1)
    fallback = np.nanmedian(np.where(arr > 0, arr, np.nan)) if (arr > 0).any() else 1.0
    return np.where(np.isfinite(ref), ref, fallback)


@dataclass
class WallEvent:
    kind: str        # pulled | absorbed
    side: str        # bid | ask
    price: float
    ts_start: int
    ts_end: int
    i_start: int
    i_end: int
    peak: float
    traded: float


def detect_walls(book: Book, trades: Trades, k: float = 5.0, min_persist: int = 3,
                 end_frac: float = 0.3, absorb_frac: float = 0.4, max_dist_bins: int = 40) -> list[WallEvent]:
    n, nb = book.bid_bins.shape
    # traded volume per (snapshot, abs bin, side): sells hit bids, buys lift asks
    if len(trades):
        j = np.searchsorted(book.ts, trades.ts, side="left")
        ok = j < n
        tj, tamt, tbuy = j[ok], trades.amount[ok], trades.is_buy[ok]
        tb = np.floor(trades.price[ok] / book.bin_size[tj]).astype(np.int64)
    else:
        tj, tb = np.zeros(0, np.int64), np.zeros(0, np.int64)
        tamt, tbuy = np.zeros(0), np.zeros(0, bool)
    order = np.argsort(tj, kind="stable")
    tj, tb, tamt, tbuy = tj[order], tb[order], tamt[order], tbuy[order]
    starts = np.searchsorted(tj, np.arange(n + 1))

    active: dict[tuple[str, int], dict] = {}
    out: list[WallEvent] = []
    chunk = 2048
    for i in range(n):
        if i % chunk == 0:  # vectorised local medians, one chunk at a time
            ref_bid = local_ref(book.bid_bins[i:i + chunk])
            ref_ask = local_ref(book.ask_bins[i:i + chunk])
        lo = book.bin_lo[i]
        mid_bin = int(np.floor(book.mid[i] / book.bin_size[i]))
        # attribute this interval's trades to active walls
        a, b = starts[i], starts[i + 1]
        if b > a:
            for (side, ab), st in active.items():
                m = (tb[a:b] == ab) & (tbuy[a:b] if side == "ask" else ~tbuy[a:b])
                if m.any():
                    st["traded"] += float(tamt[a:b][m].sum())
        for side, arr, ref in (("bid", book.bid_bins[i], ref_bid[i % chunk]), ("ask", book.ask_bins[i], ref_ask[i % chunk])):
            if (arr > 0).sum() < 5:
                continue
            thr_arr = k * ref
            big = np.where(arr > thr_arr)[0]
            seen = set()
            for jb in big:
                ab = int(lo + jb)
                if abs(ab - mid_bin) > max_dist_bins:
                    continue
                key = (side, ab)
                seen.add(key)
                st = active.get(key)
                if st is None:
                    active[key] = {"start": i, "peak": float(arr[jb]), "traded": 0.0, "n": 1, "thr": float(thr_arr[jb])}
                else:
                    st["peak"] = max(st["peak"], float(arr[jb]))
                    st["n"] += 1
                    st["thr"] = float(thr_arr[jb])
            for key in [kk for kk in active if kk[0] == side and kk not in seen]:
                st = active[key]
                ab = key[1]
                jb = ab - lo
                cur = float(arr[jb]) if 0 <= jb < nb else None
                crossed = (side == "bid" and book.mid[i] < ab * book.bin_size[i]) or \
                          (side == "ask" and book.mid[i] > (ab + 1) * book.bin_size[i])
                if cur is None and not crossed:      # scrolled out of view: unknown fate
                    del active[key]
                    continue
                if not crossed and cur is not None and cur > end_frac * st["thr"]:
                    continue  # dipped below threshold but still sizable: keep tracking
                del active[key]
                if st["n"] < min_persist:
                    continue
                kind = "absorbed" if crossed or st["traded"] >= absorb_frac * st["peak"] else "pulled"
                out.append(WallEvent(kind, side, (ab + 0.5) * float(book.bin_size[i]),
                                     int(book.ts[st["start"]]), int(book.ts[i]), st["start"], i,
                                     st["peak"], st["traded"]))
    return out


def events_frame(events: list[WallEvent]):
    import pandas as pd
    return pd.DataFrame([asdict(e) for e in events])


def detect_in_clip(raw: np.ndarray, k: float = 5.0, min_width: int = 3, max_height: int = 3,
                   absorb_frac: float = 0.4) -> list[dict]:
    """Find walls in a raw (4, L, T) clip with OpenCV connected components.

    Returns boxes in clip coordinates (rows = price bins from the bottom,
    t = column) with kind wall | pulled | absorbed, plus thin zones.
    """
    _, L, T = raw.shape
    boxes: list[dict] = []
    for c, side in ((0, "bid"), (1, "ask")):
        ch = raw[c]
        if (ch > 0).sum() < 10:
            continue
        mask = (ch > k * local_ref(ch.T).T).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for lab in range(1, n):
            x, y, w, h, _area = stats[lab]
            if w < min_width or h > max_height:
                continue
            t0, t1, r0, r1 = int(x), int(x + w - 1), int(y), int(y + h - 1)
            peak = float(ch[r0:r1 + 1, t0:t1 + 1].max())
            kind = "wall"
            if t1 < T - 1:  # disappeared inside the clip
                tr = raw[3 if side == "bid" else 2, r0:r1 + 1, t0:min(T, t1 + 2)].sum()
                kind = "absorbed" if tr >= absorb_frac * peak else "pulled"
            boxes.append({"kind": kind, "side": side, "row_lo": r0, "row_hi": r1, "t0": t0, "t1": t1,
                          "peak": peak})
    # thin zone: run of >= 3 near-empty bins next to the mid in the latest column
    last = raw[0, :, -1] + raw[1, :, -1]
    nz = last[last > 0]
    if len(nz) > 10:
        med = float(np.median(nz))
        mid = L // 2
        for direction, side in ((1, "ask"), (-1, "bid")):
            run = 0
            for d in range(1, 12):
                r = mid + direction * d
                if not 0 <= r < L:
                    break
                run = run + 1 if last[r] < 0.15 * med else 0
                if run >= 3:
                    lo, hi = sorted((r, r - direction * (run - 1)))
                    boxes.append({"kind": "thin", "side": side, "row_lo": lo, "row_hi": hi,
                                  "t0": T - 1, "t1": T - 1, "peak": 0.0})
                    break
    return boxes


def summarize_boxes(boxes: list[dict]) -> dict:
    out = {"walls": 0, "pulled": 0, "absorbed": 0, "thin": 0}
    for b in boxes:
        out[{"wall": "walls"}.get(b["kind"], b["kind"])] += 1
    return out
