"""Turn a recorded book into heatmap "video" clips and rendered frames.

A clip at decision index i covers the last T = frames * frame_width snapshots.
Channels: 0 bid size, 1 ask size, 2 taker-buy volume, 3 taker-sell volume.
Rows are price bins on an absolute grid centred on mid[i] (row 0 = lowest
price), so a resting wall is a horizontal streak and the mid drifts through it.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..data.store import Book, Trades

CHANNELS = ["bid", "ask", "buy", "sell"]


def trade_bins(book: Book, trades: Trades) -> tuple[np.ndarray, np.ndarray]:
    """Taker buy/sell volume per snapshot, on each snapshot's own bin grid."""
    n, nb = book.bid_bins.shape
    buy = np.zeros((n, nb), np.float32)
    sell = np.zeros((n, nb), np.float32)
    if len(trades) == 0 or n == 0:
        return buy, sell
    j = np.searchsorted(book.ts, trades.ts, side="left")  # trade in (ts[j-1], ts[j]]
    ok = j < n
    j, px, amt, isb = j[ok], trades.price[ok], trades.amount[ok], trades.is_buy[ok]
    b = np.floor(px / book.bin_size[j]).astype(np.int64) - book.bin_lo[j]
    ok = (b >= 0) & (b < nb)
    np.add.at(buy, (j[ok & isb], b[ok & isb]), amt[ok & isb].astype(np.float32))
    np.add.at(sell, (j[ok & ~isb], b[ok & ~isb]), amt[ok & ~isb].astype(np.float32))
    return buy, sell


class ClipBuilder:
    def __init__(self, book: Book, trades: Trades, levels: int = 64, frames: int = 8,
                 frame_width: int = 8, lob_window: int = 64, lob_depth: int = 10):
        self.book = book
        self.buy, self.sell = trade_bins(book, trades)
        self.L, self.K, self.W = levels, frames, frame_width
        self.T = frames * frame_width
        self.lob_window, self.lob_depth = lob_window, lob_depth
        self.nb = book.bid_bins.shape[1]

    @property
    def min_index(self) -> int:
        return max(self.T, self.lob_window) - 1

    def view_lo(self, i: int) -> int:
        return int(np.floor(self.book.mid[i] / self.book.bin_size[i])) - self.L // 2

    def raw_clip(self, i: int) -> np.ndarray:
        """(4, L, T) un-normalised sizes for snapshots i-T+1..i."""
        js = np.arange(i - self.T + 1, i + 1)
        idx = self.view_lo(i) + np.arange(self.L)[None, :] - self.book.bin_lo[js][:, None]  # (T, L)
        valid = (idx >= 0) & (idx < self.nb)
        idx = np.clip(idx, 0, self.nb - 1)
        out = np.empty((4, self.L, self.T), np.float32)
        for c, src in enumerate((self.book.bid_bins, self.book.ask_bins, self.buy, self.sell)):
            out[c] = (np.take_along_axis(src[js], idx, axis=1) * valid).T
        return out

    @staticmethod
    def normalise(raw: np.ndarray) -> np.ndarray:
        x = np.empty_like(raw)
        book = raw[:2]
        scale = book[book > 0].mean() if (book > 0).any() else 1.0
        x[:2] = np.log1p(book / scale)
        tr = raw[2:]
        tscale = tr[tr > 0].mean() if (tr > 0).any() else 1.0
        x[2:] = np.log1p(tr / tscale)
        return x

    def clip(self, i: int) -> np.ndarray:
        return self.normalise(self.raw_clip(i))

    def video(self, i: int) -> np.ndarray:
        """(K, 4, L, W): the clip cut into K consecutive frames."""
        c = self.clip(i)
        return c.reshape(4, self.L, self.K, self.W).transpose(2, 0, 1, 3).copy()

    def lob_features(self, i: int) -> np.ndarray:
        """(window, 4*depth) DeepLOB input: [ask_px, ask_sz, bid_px, bid_sz] per level."""
        b = self.book
        js = slice(i - self.lob_window + 1, i + 1)
        d = self.lob_depth
        mid = b.mid[i]
        ap = (b.top_ask_px[js, :d] / mid - 1) * 1e3   # tenths of a bp... scaled to ~O(1)
        bp = (b.top_bid_px[js, :d] / mid - 1) * 1e3
        sz = np.concatenate([b.top_ask_sz[js, :d], b.top_bid_sz[js, :d]], axis=1)
        scale = sz[sz > 0].mean() if (sz > 0).any() else 1.0
        asz = np.log1p(b.top_ask_sz[js, :d] / scale)
        bsz = np.log1p(b.top_bid_sz[js, :d] / scale)
        feat = np.stack([ap, asz, bp, bsz], axis=2).reshape(-1, 4 * d)
        return feat.astype(np.float32)

    def mid_rows(self, i: int) -> np.ndarray:
        js = np.arange(i - self.T + 1, i + 1)
        return np.floor(self.book.mid[js] / self.book.bin_size[js]).astype(int) - self.view_lo(i)


def render(raw: np.ndarray, mid_rows: np.ndarray | None = None, scale: int = 6,
           boxes: list[dict] | None = None, title: str | None = None) -> np.ndarray:
    """Render a raw (4, L, T) clip as a BGR image. Bids green, asks red,
    taker buys yellow, taker sells magenta, mid in white. Top = high price."""
    _, L, T = raw.shape
    book = raw[:2]
    nz = book[book > 0]
    m = float(np.percentile(nz, 99.5)) if len(nz) else 1.0
    img = np.zeros((L, T, 3), np.float32)
    img[..., 1] = book[0] / m   # G = bids
    img[..., 2] = book[1] / m   # R = asks
    tr = raw[2:]
    tnz = tr[tr > 0]
    tm = float(np.percentile(tnz, 95)) if len(tnz) else 1.0
    buy, sell = np.clip(tr[0] / tm, 0, 1), np.clip(tr[1] / tm, 0, 1)
    buy, sell = np.where(buy > 0, 0.5 + buy / 2, 0), np.where(sell > 0, 0.5 + sell / 2, 0)
    img[..., 1] = np.maximum(img[..., 1], buy)          # yellow = R+G
    img[..., 2] = np.maximum(img[..., 2], np.maximum(buy, sell))
    img[..., 0] = np.maximum(img[..., 0], sell)         # magenta = R+B
    img = (np.clip(img, 0, 1) ** 0.5 * 255).astype(np.uint8)
    if mid_rows is not None:
        for t, r in enumerate(mid_rows):
            if 0 <= r < L:
                img[r, t] = (255, 255, 255)
    img = img[::-1]  # high prices at the top
    img = cv2.resize(img, (T * scale, L * scale), interpolation=cv2.INTER_NEAREST)
    colors = {"pulled": (255, 128, 0), "absorbed": (0, 200, 255), "wall": (200, 200, 200), "thin": (255, 0, 255)}
    for bx in boxes or []:
        r0, r1 = L - 1 - bx["row_hi"], L - 1 - bx["row_lo"]
        p0 = (bx["t0"] * scale, r0 * scale)
        p1 = ((bx["t1"] + 1) * scale - 1, (r1 + 1) * scale - 1)
        col = colors.get(bx.get("kind", "wall"), (200, 200, 200))
        cv2.rectangle(img, p0, p1, col, 1)
        cv2.putText(img, bx.get("kind", ""), (p0[0], max(10, p0[1] - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
    if title:
        bar = np.zeros((18, img.shape[1], 3), np.uint8)
        cv2.putText(bar, title[:80], (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        img = np.vstack([bar, img])
    return img


def save_png(img: np.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return path
