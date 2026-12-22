"""Export everything the Vercel web app (web/) needs. Nothing here runs on Vercel.

    python -m marketlens export-web [--run demo_convlstm]

writes
  web/public/models/model.onnx      the ConvLSTM, run in the visitor's browser by onnxruntime-web
  web/public/models/model.json      input spec (levels, frames, bin size in bps, channel order, labels)
  web/public/data/research.json     model comparison, equity curves, Red Team, Post-mortem, proposals
  web/public/img/*.png              example frames and post-mortem frames
  web/tests/fixture.json            a real clip + PyTorch outputs, to check the TypeScript port

LLM-written text is passed as plain strings; the React app renders it as text, never as HTML.
"""
from __future__ import annotations

import json
import re
import sqlite3
from urllib.parse import urlparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .agents import approvals
from .backtest.engine import run_backtest
from .backtest.runner import effective_cfg, list_runs
from .config import ROOT, deep_merge, get, resolve
from .data.store import load_book, load_trades
from .models.train import load_run, make_builder
from .vision.events import detect_in_clip
from .vision.heatmap import render, save_png

WEB = ROOT / "web"
NAMES = {"convlstm": "ConvLSTM (heatmap video)", "deeplob": "DeepLOB (baseline, top-10 levels)",
         "vit": "Video transformer (heatmap video)"}


def _json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _clean(x):
    """JSON-safe: numpy -> python, NaN -> None."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, np.integer):
        return int(x)
    return x


# ------------------------------------------------------------------ model

def export_model(cfg: dict, run_dir: Path, out: Path) -> dict:
    model, ckpt = load_run(run_dir)
    if model.input_kind != "video":
        raise ValueError("the web app runs a heatmap-video model (convlstm or vit)")
    tcfg = ckpt["cfg"]
    K, W, L = (int(get(tcfg, "heatmap.frames", 8)), int(get(tcfg, "heatmap.frame_width", 8)),
               int(get(tcfg, "heatmap.levels", 64)))
    dummy = torch.zeros(1, K, 4, L, W)
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / "model.onnx"
    torch.onnx.export(model, (dummy,), str(onnx_path), input_names=["clip"], output_names=["logits"],
                      dynamo=False, opset_version=17)
    # PyTorch vs ONNX Runtime on a random clip
    import onnxruntime as ort
    x = torch.rand(1, K, 4, L, W)
    with torch.no_grad():
        ref = model(x).numpy()
    got = ort.InferenceSession(str(onnx_path)).run(None, {"clip": x.numpy()})[0]
    err = float(np.abs(ref - got).max())
    if err > 1e-4:
        raise RuntimeError(f"ONNX output differs from PyTorch by {err}")
    m = _json(run_dir / "metrics.json")
    spec = {"run_id": run_dir.name, "arch": ckpt["arch"], "frames": K, "frame_width": W, "levels": L,
            "channels": ["bid", "ask", "taker_buy", "taker_sell"],
            "bin_bps": float(get(tcfg, "recorder.bin_bps", 1.0)),
            "snapshot_interval_s": float(get(tcfg, "recorder.snapshot_interval_s", 1.0)),
            "labels": ["down", "flat", "up"], "horizon_s": int(get(tcfg, "labels.horizon", 30)),
            "threshold_bps": float(get(tcfg, "labels.threshold_bps", 3.0)),
            "entry_edge": float(get(cfg, "backtest.entry_edge", 0.2)),
            "trained_on": "synthetic", "test_accuracy": m.get("test", {}).get("accuracy"),
            "onnx_max_abs_err": err, "bytes": onnx_path.stat().st_size}
    (out / "model.json").write_text(json.dumps(_clean(spec), indent=2))
    return spec


def export_fixture(cfg: dict, run_dir: Path, out: Path) -> None:
    """A real raw clip with the normalised tensor and probabilities PyTorch computes,
    so the TypeScript port can be checked number for number."""
    model, ckpt = load_run(run_dir)
    ds = Path(ckpt["dataset"])
    book, trades = load_book(ds), load_trades(ds)
    b = make_builder(ckpt["cfg"], book, trades)
    i = len(book) // 2
    raw = b.raw_clip(i)
    vid = b.video(i)
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(vid)[None]), 1)[0].numpy()
    # a second clip that contains liquidity events, to test the detector port
    ev_raw, ev_boxes = None, []
    ev_path = ds / "events.parquet"
    if ev_path.exists():
        for ts_end in pd.read_parquet(ev_path).query("kind in ['spoof', 'absorb']")["ts_end"]:
            j = int(np.searchsorted(book.ts, ts_end)) + 4
            if b.min_index <= j < len(book):
                cand = b.raw_clip(j)
                boxes = detect_in_clip(cand)
                if sum(x["kind"] in ("pulled", "absorbed") for x in boxes) and len(boxes) >= 2:
                    ev_raw, ev_boxes = cand, boxes
                    break
    out.mkdir(parents=True, exist_ok=True)
    (out / "fixture.json").write_text(json.dumps({
        "events_raw": None if ev_raw is None else ev_raw.round(6).tolist(),
        "events_boxes": [{k: v for k, v in bx.items() if k != "peak"} for bx in ev_boxes],
        "raw": raw.round(6).tolist(), "video_sum": float(vid.sum()), "video_first": vid.reshape(-1)[:64].tolist(),
        # every 97th value across the whole (K, C, L, W) tensor catches any layout mistake
        "video_strided": vid.reshape(-1)[::97].tolist(),
        "probs": probs.tolist(), "boxes": [{k: v for k, v in bx.items() if k != "peak"} for bx in detect_in_clip(raw)]}))


# ------------------------------------------------------------------ research data

def _frames(cfg: dict, img: Path) -> list[dict]:
    out = []
    demo = resolve(cfg["data_dir"]) / "synthetic" / "demo"
    if not (demo / "events.parquet").exists():
        return out
    book, trades = load_book(demo), load_trades(demo)
    b = make_builder(cfg, book, trades)
    ev = pd.read_parquet(demo / "events.parquet")
    for kind, title, note in (
            ("spoof", "Spoof: a big bid wall pulled without trading",
             "Walls that vanish untouched are not real support. The model learns to distrust them."),
            ("absorb", "Absorption: a wall eaten by aggressive trades",
             "Trade prints pile up at the wall until it breaks; then price runs through it.")):
        for _, e in ev[ev["kind"] == kind].iterrows():
            i = int(np.searchsorted(book.ts, e["ts_end"])) + 4
            if b.min_index <= i < len(book):
                raw = b.raw_clip(i)
                boxes = detect_in_clip(raw)
                if any(x["kind"] in ("pulled", "absorbed") for x in boxes):
                    p = save_png(render(raw, b.mid_rows(i), scale=6, boxes=boxes), img / f"frame_{kind}.png")
                    out.append({"src": f"/img/{p.name}", "title": title, "note": note})
                    break
    return out


FEE_LEVELS = [0.0, 1.0, 2.0, 5.0, 7.5, 10.0]  # taker bps per side; 5 = Binance futures taker, 10 = spot


def cost_scenarios(cfg: dict, run_dir: Path) -> dict | None:
    """What-if: replay the saved test-split signals under other fee levels (market orders),
    plus the limit-order (maker) backtest if `backtest --execution maker` was run.
    Nothing is retrained; only execution costs change."""
    sig = run_dir / "backtest" / "signals.npz"
    if not sig.exists():
        return None
    _, ckpt = load_run(run_dir)
    eff = effective_cfg(cfg, ckpt)
    book = load_book(Path(ckpt["dataset"]))
    z = np.load(sig)
    keep = ("trades", "gross_pnl", "fees", "net_pnl", "win_rate", "avg_gross_bps")
    taker = []
    for f in FEE_LEVELS:
        m = run_backtest(deep_merge(eff, {"backtest": {"fee_bps": f, "execution": "taker"}}), book, z["idx"],
                         z["probs"]).metrics
        taker.append({"fee_bps": f, **{k: m[k] for k in keep}})
    mk = _json(run_dir / "backtest_maker" / "metrics.json")
    maker = ({"fee_bps": mk.get("maker_fee_bps", get(cfg, "backtest.maker_fee_bps", 2.0)),
              "fill_rate": mk.get("maker_fill_rate"), **{k: mk.get(k) for k in keep}} if mk else None)
    # break-even taker fee per side: gross is fee-independent only while risk limits do not bind,
    # so read it off the replay at zero fee
    g0, f5 = taker[0]["gross_pnl"], next(t for t in taker if t["fee_bps"] == 5.0)["fees"]
    breakeven = g0 / (f5 / 5.0) if f5 > 0 and g0 > 0 else 0.0
    return {"taker": taker, "maker": maker, "breakeven_fee_bps": breakeven}


def _provider(url: str | None) -> str:
    u = (url or "").lower()
    for key, name in (("groq.com", "Groq"), ("generativelanguage.googleapis.com", "Gemini API"),
                      ("openrouter.ai", "OpenRouter"), ("localhost", "Ollama (local)"), ("127.0.0.1", "Ollama (local)")):
        if key in u:
            return name
    return urlparse(u).hostname or "unknown"


def llm_info(cfg: dict) -> dict:
    """Model names and provider names only: never URLs with credentials, never keys."""
    text_url = get(cfg, "llm.base_url")
    return {"text_model": get(cfg, "llm.model"), "text_provider": _provider(text_url),
            "vision_model": get(cfg, "llm.vision_model"),
            "vision_provider": _provider(get(cfg, "llm.vision_base_url") or text_url)}


def _md_lines(md: str) -> list[str]:
    """LLM markdown -> plain lines; '- ' marks a bullet. Rendered as text on the page, never as HTML."""
    out = []
    for line in md.splitlines():
        t = re.sub(r"\*\*|__|`", "", line).strip()
        if not t or t.startswith("#"):
            continue
        t = re.sub(r"^(\*|-|\d+\.)\s+", "- ", t)
        out.append(t)
    return out


def postmortem_summary(run_dir: Path) -> list[str]:
    p = run_dir / "postmortem.md"
    if not p.exists():
        return []
    md = p.read_text(encoding="utf-8")
    i = md.find("## Summary")
    return _md_lines(md[i + len("## Summary"):].split("Proposals filed")[0]) if i >= 0 else []


def paper_summary(cfg: dict) -> dict | None:
    """The latest live paper-trading session: what the agent graph decided and what it would have earned."""
    db = resolve(cfg["db_path"])
    if not Path(db).exists():
        return None
    con = sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True)
    try:
        row = con.execute("SELECT session FROM paper_decisions ORDER BY ts DESC LIMIT 1").fetchone()
        if not row:
            return None
        session = row[0]
        dec = con.execute("SELECT ts, regime, model_on FROM paper_decisions WHERE session=? ORDER BY ts",
                          (session,)).fetchall()
        fills = con.execute("SELECT ts, side, qty, price, fee, position_after, realized_pnl, reason, run_id "
                            "FROM paper_fills WHERE session=? ORDER BY ts", (session,)).fetchall()
    finally:
        con.close()
    disabled = set(get(cfg, "regime.disable_in", ["news"]) or [])
    on = sum(1 for _, _, m in dec if m)
    off_rules = sum(1 for _, r, m in dec if not m and r in disabled)
    off_llm = sum(1 for _, r, m in dec if not m and r not in disabled and r not in ("-", "", None))
    cum, equity, exits = 0.0, [], {}
    for ts, side, qty, px, fee, pos_after, pnl, reason, run_id in fills:
        cum += float(pnl)
        equity.append([int(ts), round(cum, 4)])
        if abs(pos_after) < 1e-12:
            exits[reason] = exits.get(reason, 0) + 1
    return {"session": session, "run": fills[0][8] if fills else None, "symbol": cfg.get("symbol"),
            "start": int(dec[0][0]), "end": int(dec[-1][0]), "decisions": len(dec), "model_on": on,
            "off_by_rules": off_rules, "off_by_llm": off_llm, "fills": len(fills),
            "round_trips": sum(exits.values()), "exit_reasons": exits,
            "fees": float(sum(f[4] for f in fills)), "realized_pnl": cum,
            "order_size": float(get(cfg, "backtest.order_size", 0.01)), "equity": equity}


def export_research(cfg: dict, out_data: Path, img: Path) -> dict:
    runs = list_runs(cfg)
    order = {"convlstm": 0, "deeplob": 1, "vit": 2}
    runs.sort(key=lambda r: order.get(_json(r / "metrics.json").get("arch"), 9))
    models = []
    for rd in runs:
        m, bt = _json(rd / "metrics.json"), _json(rd / "backtest" / "metrics.json")
        eq = []
        p = rd / "backtest" / "equity.parquet"
        if p.exists():
            e = pd.read_parquet(p)
            step = max(1, len(e) // 300)
            eq = [[int(t), round(float(v), 3)] for t, v in zip(e["ts"].iloc[::step], e["equity"].iloc[::step])]
        models.append({"run": rd.name, "arch": m.get("arch"), "name": NAMES.get(m.get("arch"), rd.name),
                       "test": {k: m.get("test", {}).get(k) for k in ("accuracy", "majority_baseline", "macro_f1")},
                       "backtest": {k: bt.get(k) for k in ("trades", "gross_pnl", "fees", "net_pnl", "win_rate",
                                                         "avg_gross_bps", "avg_cost_bps", "avg_net_bps",
                                                         "max_drawdown")},
                       "equity": eq, "costs": cost_scenarios(cfg, rd)})
    redteam = None
    rt_runs = [r for r in runs if (r / "redteam.json").exists()]
    if rt_runs:
        rt = _json(rt_runs[-1] / "redteam.json")
        redteam = {"run": rt_runs[-1].name, "passed": rt["verdict"]["passed"],
                   "failed": rt["verdict"]["failed"],
                   "results": [{k: r.get(k) for k in ("scenario", "trades", "net_pnl", "max_drawdown", "win_rate",
                                                      "regime_skips", "error")} for r in rt["results"]]}
    postmortem = None
    pm_runs = [r for r in runs if (r / "postmortem" / "reviews.json").exists()]
    if pm_runs:
        rv = json.loads((pm_runs[-1] / "postmortem" / "reviews.json").read_text(encoding="utf-8"))
        L = [r for r in rv if r["group"] == "loser"]
        W = [r for r in rv if r["group"] == "winner"]
        rate = lambda rows, k: float(np.mean([x["events"][k] > 0 for x in rows])) if rows else 0.0  # noqa: E731
        cards = []
        for k, r in enumerate(L[:9]):
            src = Path(r["png"])
            if src.exists():
                shutil.copyfile(src, img / f"pm_{k:02d}.png")
                src_kind = r.get("review_source")
                model = r.get("reviewer_model") or {"llm-vision": get(cfg, "llm.vision_model"),
                                                    "llm": get(cfg, "llm.model")}.get(src_kind)
                cards.append({"img": f"/img/pm_{k:02d}.png", "side": r["side"], "pnl": r["pnl"],
                              "move_bps": r["fwd_move_bps"], "regime": r["regime"], "review": r.get("review", {}),
                              "source": src_kind, "model": model, "events": r["events"]})
        n_src = {}
        for r in L:
            n_src[r.get("review_source") or "rules"] = n_src.get(r.get("review_source") or "rules", 0) + 1
        postmortem = {"run": pm_runs[-1].name, "cards": cards, "review_counts": n_src,
                      "summary": postmortem_summary(pm_runs[-1]),
                      "event_rates": {k: {"losers": rate(L, k), "winners": rate(W, k)}
                                      for k in ("pulled", "absorbed", "thin")}}
    try:
        props = [{k: p[k] for k in ("id", "status", "source", "title", "rationale")}
                 for p in approvals.list_proposals(cfg)[:10]]
    except Exception:
        props = []
    data = {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": models,
            "redteam": redteam, "postmortem": postmortem, "proposals": props, "frames": _frames(cfg, img),
            "llm": get(cfg, "llm.model"), "llms": llm_info(cfg), "paper": paper_summary(cfg)}
    out_data.mkdir(parents=True, exist_ok=True)
    (out_data / "research.json").write_text(json.dumps(_clean(data)), encoding="utf-8")
    return data


def export_web(cfg: dict, run: str | None = None) -> dict:
    runs = list_runs(cfg)
    video_runs = [r for r in runs if _json(r / "metrics.json").get("arch") in ("convlstm", "vit")]
    if run:
        run_dir = resolve(cfg["runs_dir"]) / run
    elif video_runs:  # best heatmap model by test accuracy
        run_dir = max(video_runs, key=lambda r: _json(r / "metrics.json").get("test", {}).get("accuracy", 0))
    else:
        raise SystemExit("no trained heatmap model: run `python -m marketlens demo` first")
    pub = WEB / "public"
    img = pub / "img"
    if img.exists():
        shutil.rmtree(img)
    img.mkdir(parents=True)
    spec = export_model(cfg, run_dir, pub / "models")
    export_fixture(cfg, run_dir, WEB / "tests")
    data = export_research(cfg, pub / "data", img)
    return {"model": spec, "models": len(data["models"]), "images": len(list(img.glob("*.png")))}
