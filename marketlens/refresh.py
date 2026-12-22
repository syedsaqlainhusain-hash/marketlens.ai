"""One command to update the public website with fresh agent results.

    python -m marketlens refresh-site [--run RUN] [--paper-minutes N] [--skip-agents] [--push]

Runs the Red Team and Post-mortem agents on a model, optionally a live paper
session, then `export-web`. With --push it commits ONLY web/public and pushes,
so a connected Vercel project redeploys by itself. The agents still run here,
with the keys in the local .env; the website only ever receives their results.
"""
from __future__ import annotations

import logging
import subprocess
import time
from pathlib import Path

from .config import ROOT, resolve

log = logging.getLogger("marketlens.refresh")

PUBLIC = "web/public"


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def _pick_run(cfg: dict, run: str | None) -> Path:
    from .backtest.runner import list_runs
    from .web_export import _json
    if run:
        p = resolve(cfg["runs_dir"]) / run
        if not p.exists():
            raise SystemExit(f"no run {run!r} in {cfg['runs_dir']}")
        return p
    video = [r for r in list_runs(cfg) if _json(r / "metrics.json").get("arch") in ("convlstm", "vit")]
    if not video:
        raise SystemExit("no trained heatmap model: run `python -m marketlens demo` first")
    return max(video, key=lambda r: _json(r / "metrics.json").get("test", {}).get("accuracy", 0))


def push_public(message: str) -> str:
    """Commit only web/public (whatever else is staged stays staged) and push."""
    if not _git("status", "--porcelain", "--", PUBLIC).stdout.strip():
        return "website data unchanged: nothing to push"
    add = _git("add", "--", PUBLIC)
    if add.returncode:
        raise SystemExit(f"git add failed: {add.stderr.strip()}")
    commit = _git("commit", "-m", message, "--", PUBLIC)
    if commit.returncode:
        raise SystemExit(f"git commit failed: {commit.stderr.strip() or commit.stdout.strip()}")
    push = _git("push")
    if push.returncode:
        raise SystemExit(f"committed, but git push failed: {push.stderr.strip()}")
    return "pushed: " + _git("log", "-1", "--format=%h %s").stdout.strip()


def refresh_site(cfg: dict, run: str | None = None, paper_minutes: float = 0.0, skip_agents: bool = False,
                 push: bool = False) -> dict:
    from .web_export import export_web
    run_dir = _pick_run(cfg, run)
    steps: list[str] = []
    t0 = time.time()
    if not skip_agents:
        from .agents import postmortem, redteam
        rt = redteam.run(cfg, run_dir)
        steps.append(f"red team: {'PASS' if rt.get('verdict', {}).get('passed') else 'FAIL'}")
        postmortem.run(cfg, run_dir)
        steps.append("post-mortem: done")
    if paper_minutes > 0:
        from .data.recorder import run_async
        from .live.paper import paper_trade
        s = run_async(paper_trade(cfg, run_dir.name, paper_minutes))
        steps.append(f"paper: {s.get('fills', 0)} fills, PnL {s.get('realized_pnl', 0):+.2f}")
    r = export_web(cfg, run_dir.name)
    steps.append(f"export: model {r['model']['run_id']}, {r['models']} models, {r['images']} images")
    out = {"run": run_dir.name, "steps": steps, "minutes": round((time.time() - t0) / 60, 1)}
    if push:
        out["git"] = push_public(f"Refresh website data from {run_dir.name} agent runs")
    return out
