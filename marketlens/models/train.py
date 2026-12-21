"""Train a model on a dataset and write a run directory.

runs/<run_id>/
  model.pt       weights + arch + config snapshot + split boundaries
  metrics.json   val/test classification metrics
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..config import get, resolve
from ..data.store import load_book, load_trades
from ..vision.heatmap import ClipBuilder
from . import nets
from .dataset import (CLASS_NAMES, ClipDataset, chrono_split, forward_return_bps, make_labels,
                      valid_indices)

log = logging.getLogger("marketlens.train")


def make_builder(cfg: dict, book, trades) -> ClipBuilder:
    return ClipBuilder(book, trades, levels=int(get(cfg, "heatmap.levels", 64)),
                       frames=int(get(cfg, "heatmap.frames", 8)),
                       frame_width=int(get(cfg, "heatmap.frame_width", 8)),
                       lob_window=int(get(cfg, "lob.window", 64)), lob_depth=int(get(cfg, "lob.depth", 10)))


def classification_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    cm = np.zeros((3, 3), int)
    np.add.at(cm, (y, pred), 1)
    f1s = []
    for c in range(3):
        tp = cm[c, c]
        prec = tp / max(cm[:, c].sum(), 1)
        rec = tp / max(cm[c, :].sum(), 1)
        f1s.append(2 * prec * rec / max(prec + rec, 1e-9))
    directional = (pred != 1)
    dir_acc = float((pred[directional] == y[directional]).mean()) if directional.any() else 0.0
    return {"accuracy": float((y == pred).mean()) if len(y) else 0.0, "macro_f1": float(np.mean(f1s)),
            "f1": dict(zip(CLASS_NAMES, map(float, f1s))), "confusion": cm.tolist(),
            "directional_precision": dir_acc, "directional_calls": int(directional.sum()),
            "majority_baseline": float(np.bincount(y, minlength=3).max() / max(len(y), 1))}


def sample_weights(cfg: dict, book, trades, idx: np.ndarray, builder: ClipBuilder) -> np.ndarray | None:
    """Weights from approved post-mortem proposals: hard examples and event oversampling."""
    w = np.ones(len(idx))
    span_ms = builder.T * float(np.median(np.diff(book.ts))) if len(book) > 1 else 0
    changed = False
    hard_w = float(get(cfg, "train.hard_weight", 3.0))
    for f in get(cfg, "train.hard_examples", []) or []:
        p = Path(f)
        if not p.exists():
            log.warning("hard example file %s missing", p)
            continue
        hard_ts = np.sort(np.asarray(json.loads(p.read_text()), np.int64))
        if not len(hard_ts):
            continue
        t = book.ts[idx]
        pos = np.searchsorted(hard_ts, t)
        near = np.zeros(len(idx), bool)
        for off in (pos - 1, pos):
            ok = (off >= 0) & (off < len(hard_ts))
            near[ok] |= np.abs(hard_ts[off[ok]] - t[ok]) <= span_ms
        if near.any():
            w[near] *= hard_w
            changed = True
            log.info("hard examples: %d training samples up-weighted x%.1f", int(near.sum()), hard_w)
    over = get(cfg, "train.oversample_events", {}) or {}
    if over:
        from ..vision.events import detect_walls
        events = detect_walls(book, trades)
        for kind, mult in over.items():
            ends = np.sort(np.array([e.i_end for e in events if e.kind == kind], np.int64))
            if not len(ends):
                continue
            # clip [i-T+1, i] contains an event end
            lo = np.searchsorted(ends, idx - builder.T + 1)
            hi = np.searchsorted(ends, idx, side="right")
            has = hi > lo
            w[has] *= float(mult)
            changed = True
            log.info("oversample %s: %d samples x%.1f", kind, int(has.sum()), float(mult))
    return w if changed else None


@torch.no_grad()
def predict_proba(model: nn.Module, builder: ClipBuilder, idx: np.ndarray, batch: int = 256) -> np.ndarray:
    model.eval()
    ds = ClipDataset(builder, idx, None, model.input_kind)
    out = []
    for x, _ in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0):
        out.append(torch.softmax(model(x), dim=1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 3), np.float32)


def train(cfg: dict, dataset: str | Path, arch: str | None = None, run_name: str | None = None,
          epochs: int | None = None) -> Path:
    arch = arch or get(cfg, "model.arch", "convlstm")
    torch.manual_seed(int(get(cfg, "train.seed", 7)))
    np.random.seed(int(get(cfg, "train.seed", 7)))
    torch.set_num_threads(int(get(cfg, "train.max_threads", 8)))

    dataset = Path(dataset)
    book, trades = load_book(dataset), load_trades(dataset)
    builder = make_builder(cfg, book, trades)
    horizon = int(get(cfg, "labels.horizon", 30))
    thr = float(get(cfg, "labels.threshold_bps", 3.0))

    idx = valid_indices(book, builder, horizon, stride=int(get(cfg, "train.stride", 2)))
    if len(idx) < 500:
        raise ValueError(f"only {len(idx)} samples in {dataset}; record or simulate more data")
    purge = horizon + builder.T
    tr_idx, va_idx, te_idx = chrono_split(idx, float(get(cfg, "train.val_frac", 0.2)),
                                          float(get(cfg, "train.test_frac", 0.2)), purge)
    fwd = lambda ix: forward_return_bps(book, ix, horizon)  # noqa: E731
    y_tr, y_va, y_te = (make_labels(fwd(ix), thr) for ix in (tr_idx, va_idx, te_idx))
    counts = np.bincount(y_tr, minlength=3)
    log.info("samples train %d val %d test %d | train classes down/flat/up = %s",
             len(tr_idx), len(va_idx), len(te_idx), counts.tolist())

    model = nets.build(arch, cfg)
    weights = torch.tensor(len(y_tr) / (3 * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=float(get(cfg, "train.lr", 1e-3)),
                            weight_decay=float(get(cfg, "train.weight_decay", 1e-4)))
    n_epochs = int(epochs or get(cfg, "train.epochs", 12))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    bs = int(get(cfg, "train.batch_size", 128))
    sw = sample_weights(cfg, book, trades, tr_idx, builder)
    ds_tr = ClipDataset(builder, tr_idx, y_tr, model.input_kind)
    if sw is None:
        dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, num_workers=0, drop_last=True)
    else:
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(sw, dtype=torch.double), len(sw))
        dl_tr = DataLoader(ds_tr, batch_size=bs, sampler=sampler, num_workers=0, drop_last=True)
    dl_va = DataLoader(ClipDataset(builder, va_idx, y_va, model.input_kind), batch_size=256, num_workers=0)

    run_id = run_name or f"{time.strftime('%Y%m%d_%H%M%S')}_{arch}"
    run_dir = resolve(cfg["runs_dir"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    best, best_state, bad, history = float("inf"), None, 0, []
    patience = int(get(cfg, "train.patience", 3))
    for ep in range(n_epochs):
        t0 = time.time()
        model.train()
        tot, nb = 0.0, 0
        for x, y in dl_tr:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        sched.step()
        model.eval()
        vl, vn, preds = 0.0, 0, []
        with torch.no_grad():
            for x, y in dl_va:
                out = model(x)
                vl += loss_fn(out, y).item() * len(y)
                vn += len(y)
                preds.append(out.argmax(1).numpy())
        vl /= max(vn, 1)
        vm = classification_metrics(y_va, np.concatenate(preds))
        history.append({"epoch": ep + 1, "train_loss": tot / max(nb, 1), "val_loss": vl,
                        "val_acc": vm["accuracy"], "val_f1": vm["macro_f1"], "secs": time.time() - t0})
        log.info("epoch %d  train %.4f  val %.4f  acc %.3f  f1 %.3f  (%.0fs)", ep + 1, tot / max(nb, 1), vl,
                 vm["accuracy"], vm["macro_f1"], time.time() - t0)
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log.info("early stop")
                break
    model.load_state_dict(best_state)

    p_va = predict_proba(model, builder, va_idx)
    p_te = predict_proba(model, builder, te_idx)
    metrics = {"arch": arch, "dataset": str(dataset), "run_id": run_id,
               "n_params": sum(p.numel() for p in model.parameters()),
               "val": classification_metrics(y_va, p_va.argmax(1)),
               "test": classification_metrics(y_te, p_te.argmax(1)), "history": history}
    torch.save({"arch": arch, "state_dict": model.state_dict(), "cfg": cfg, "dataset": str(dataset),
                "split": {"train_end": int(tr_idx[-1]), "val": [int(va_idx[0]), int(va_idx[-1])],
                          "test": [int(te_idx[0]), int(te_idx[-1])]},
                "ts_test_start": int(book.ts[te_idx[0]])}, run_dir / "model.pt")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("test acc %.3f (majority %.3f)  macro-F1 %.3f  -> %s", metrics["test"]["accuracy"],
             metrics["test"]["majority_baseline"], metrics["test"]["macro_f1"], run_dir)
    return run_dir


def load_run(run_dir: str | Path) -> tuple[nn.Module, dict]:
    ckpt = torch.load(Path(run_dir) / "model.pt", map_location="cpu", weights_only=False)
    model = nets.build(ckpt["arch"], ckpt["cfg"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
