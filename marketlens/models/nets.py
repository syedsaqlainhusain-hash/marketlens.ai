"""Models. All trained from scratch: order-book heatmaps look nothing like
natural video, so pretrained weights would add little (and some carry
non-commercial licences).

  DeepLOB        baseline to beat (Zhang, Zohren & Roberts, 2019) on raw top-10 levels
  ConvLSTMNet    per-frame CNN encoder + ConvLSTM over the frame sequence
  VideoViT       tubelet-embedding transformer over the full clip
All output logits for 3 classes: down, flat, up.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLASSES = 3


# ------------------------------------------------------------------ DeepLOB

class _Inception(nn.Module):
    def __init__(self, c_in: int, c: int = 64):
        super().__init__()
        act = lambda: nn.LeakyReLU(0.01)  # noqa: E731
        self.b1 = nn.Sequential(nn.Conv2d(c_in, c, 1), act(), nn.BatchNorm2d(c),
                                nn.Conv2d(c, c, (3, 1), padding=(1, 0)), act(), nn.BatchNorm2d(c))
        self.b2 = nn.Sequential(nn.Conv2d(c_in, c, 1), act(), nn.BatchNorm2d(c),
                                nn.Conv2d(c, c, (5, 1), padding=(2, 0)), act(), nn.BatchNorm2d(c))
        self.b3 = nn.Sequential(nn.MaxPool2d((3, 1), stride=1, padding=(1, 0)),
                                nn.Conv2d(c_in, c, 1), act(), nn.BatchNorm2d(c))

    def forward(self, x):
        return torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)


class DeepLOB(nn.Module):
    """Input (B, T, 40) with features [ask_px, ask_sz, bid_px, bid_sz] x 10 levels."""

    input_kind = "lob"

    def __init__(self, depth: int = 10, hidden: int = 64):
        super().__init__()
        act = lambda: nn.LeakyReLU(0.01)  # noqa: E731

        def tconv(c):
            return [nn.ZeroPad2d((0, 0, 2, 1)), nn.Conv2d(c, c, (4, 1)), act(), nn.BatchNorm2d(c)]

        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, (1, 2), stride=(1, 2)), act(), nn.BatchNorm2d(32), *tconv(32), *tconv(32),
            nn.Conv2d(32, 32, (1, 2), stride=(1, 2)), act(), nn.BatchNorm2d(32), *tconv(32), *tconv(32),
            nn.Conv2d(32, 32, (1, depth)), act(), nn.BatchNorm2d(32), *tconv(32), *tconv(32),
        )
        self.inception = _Inception(32, 64)
        self.lstm = nn.LSTM(192, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, N_CLASSES)

    def forward(self, x):
        x = self.conv(x.unsqueeze(1))          # (B, 32, T, 1)
        x = self.inception(x)                  # (B, 192, T, 1)
        x = x.squeeze(-1).transpose(1, 2)      # (B, T, 192)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])


# ------------------------------------------------------------------ ConvLSTM

class ConvLSTMCell(nn.Module):
    def __init__(self, c_in: int, c_hidden: int, k: int = 3):
        super().__init__()
        self.c_hidden = c_hidden
        self.gates = nn.Conv2d(c_in + c_hidden, 4 * c_hidden, k, padding=k // 2)

    def forward(self, x, state):
        h, c = state
        i, f, o, g = self.gates(torch.cat([x, h], dim=1)).chunk(4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class ConvLSTMNet(nn.Module):
    """Input (B, K, C, L, W): K frames of a (C, L, W) heatmap."""

    input_kind = "video"

    def __init__(self, channels: int = 4, hidden: int = 32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(channels, 16, 3, padding=1), nn.GELU(), nn.BatchNorm2d(16),
            nn.Conv2d(16, 32, 3, padding=1, stride=(2, 2)), nn.GELU(), nn.BatchNorm2d(32),
        )
        self.cell = ConvLSTMCell(32, hidden)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(hidden * 8, 64), nn.GELU(),
                                  nn.Linear(64, N_CLASSES))
        self.hidden = hidden

    def forward(self, x):
        B, K = x.shape[:2]
        feats = self.enc(x.flatten(0, 1))                   # (B*K, 32, L/2, W/2)
        feats = feats.view(B, K, *feats.shape[1:])
        h = feats.new_zeros(B, self.hidden, *feats.shape[-2:])
        c = torch.zeros_like(h)
        for t in range(K):
            h, c = self.cell(feats[:, t], (h, c))
        pooled = F.adaptive_avg_pool2d(h, (8, 1))           # keep coarse price structure
        return self.head(pooled)


# ------------------------------------------------------------------ Video transformer

class VideoViT(nn.Module):
    """Input (B, K, C, L, W). Re-assembled to (C, L, T) and cut into price x time tubelets."""

    input_kind = "video"

    def __init__(self, channels: int = 4, levels: int = 64, steps: int = 64, patch: tuple = (8, 8),
                 dim: int = 64, depth: int = 3, heads: int = 4):
        super().__init__()
        self.embed = nn.Conv2d(channels, dim, kernel_size=patch, stride=patch)
        n_tok = (levels // patch[0]) * (steps // patch[1])
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, n_tok + 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout=0.1, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, N_CLASSES)

    def forward(self, x):
        B, K, C, L, W = x.shape
        clip = x.permute(0, 2, 3, 1, 4).reshape(B, C, L, K * W)   # back to (B, C, L, T)
        tok = self.embed(clip).flatten(2).transpose(1, 2)          # (B, N, dim)
        tok = torch.cat([self.cls.expand(B, -1, -1), tok], dim=1) + self.pos
        z = self.encoder(tok)
        return self.head(self.norm(z[:, 0]))


def build(arch: str, cfg: dict) -> nn.Module:
    hm = cfg.get("heatmap", {})
    hidden = int(cfg.get("model", {}).get("hidden", 32))
    if arch == "deeplob":
        return DeepLOB(depth=int(cfg.get("lob", {}).get("depth", 10)))
    if arch == "convlstm":
        return ConvLSTMNet(channels=4, hidden=hidden)
    if arch == "vit":
        return VideoViT(channels=4, levels=int(hm.get("levels", 64)),
                        steps=int(hm.get("frames", 8)) * int(hm.get("frame_width", 8)))
    raise ValueError(f"unknown arch {arch!r}: deeplob | convlstm | vit")
