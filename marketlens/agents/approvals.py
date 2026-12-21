"""Human approval queue. Agents may only *propose* changes; nothing in config
or the live model changes until a person approves it (CLI or dashboard).

Change types
  {"type": "config", "set": {"backtest.entry_edge": 0.25, ...}}   -> config.overrides.yaml
  {"type": "promote_model", "run_id": "..."}                       -> runs/LIVE
"""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import yaml

from ..config import OVERRIDES, get, resolve, set_dotted

log = logging.getLogger("marketlens.approvals")

SCHEMA = """
CREATE TABLE IF NOT EXISTS proposals (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at REAL NOT NULL, source TEXT NOT NULL, title TEXT NOT NULL,
  change_json TEXT NOT NULL, rationale TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending', decided_at REAL, decided_by TEXT, note TEXT
);
CREATE TABLE IF NOT EXISTS agent_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, agent TEXT NOT NULL,
  kind TEXT NOT NULL, message TEXT NOT NULL, payload TEXT
);
CREATE TABLE IF NOT EXISTS paper_fills (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER NOT NULL, session TEXT, run_id TEXT,
  side INTEGER, qty REAL, price REAL, decision_mid REAL, slippage_bps REAL, fee REAL,
  position_after REAL, realized_pnl REAL, reason TEXT
);
CREATE TABLE IF NOT EXISTS paper_decisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER NOT NULL, session TEXT, mid REAL,
  p_down REAL, p_flat REAL, p_up REAL, regime TEXT, model_on INTEGER, action TEXT, risk TEXT, note TEXT
);
"""


def db_path(cfg: dict) -> Path:
    return resolve(get(cfg, "db_path", "data/marketlens.sqlite"))


@contextmanager
def connect(cfg: dict):
    p = db_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p, timeout=30)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def log_event(cfg: dict, agent: str, kind: str, message: str, payload: dict | None = None) -> None:
    with connect(cfg) as con:
        con.execute("INSERT INTO agent_log (ts, agent, kind, message, payload) VALUES (?,?,?,?,?)",
                    (time.time(), agent, kind, message, json.dumps(payload, default=str) if payload else None))


def notify(cfg: dict, title: str, message: str) -> None:
    url = str(get(cfg, "notify.ntfy_url", "") or "").rstrip("/")
    if not url:
        return
    try:
        httpx.post(f"{url}/{get(cfg, 'notify.ntfy_topic', 'marketlens')}", content=message.encode(),
                   headers={"Title": title, "Tags": "warning"}, timeout=5)
    except Exception as e:
        log.warning("ntfy failed: %s", e)


ALLOWED_CONFIG_PREFIXES = ("backtest.", "regime.", "train.", "labels.", "model.", "heatmap.", "risk.")


def propose(cfg: dict, source: str, title: str, change: dict, rationale: str) -> int:
    if change.get("type") == "config":
        bad = [k for k in change.get("set", {}) if not k.startswith(ALLOWED_CONFIG_PREFIXES)]
        if bad:
            raise ValueError(f"agents may not propose changes to {bad}")
    with connect(cfg) as con:
        dup = con.execute("SELECT id FROM proposals WHERE status='pending' AND change_json=?",
                          (json.dumps(change, sort_keys=True),)).fetchone()
        if dup:
            return int(dup["id"])
        cur = con.execute(
            "INSERT INTO proposals (created_at, source, title, change_json, rationale) VALUES (?,?,?,?,?)",
            (time.time(), source, title, json.dumps(change, sort_keys=True), rationale))
        pid = int(cur.lastrowid)
    notify(cfg, f"MarketLens.ai approval #{pid}", f"{title}\n\n{rationale[:500]}\n\nApprove: marketlens approve {pid}")
    log.info("proposal #%d from %s: %s", pid, source, title)
    return pid


def list_proposals(cfg: dict, status: str | None = None) -> list[dict]:
    with connect(cfg) as con:
        q = "SELECT * FROM proposals" + (" WHERE status=?" if status else "") + " ORDER BY id DESC"
        rows = con.execute(q, (status,) if status else ()).fetchall()
    return [{**dict(r), "change": json.loads(r["change_json"])} for r in rows]


def decide(cfg: dict, pid: int, approve: bool, by: str = "human", note: str = "") -> dict:
    with connect(cfg) as con:
        row = con.execute("SELECT * FROM proposals WHERE id=?", (pid,)).fetchone()
        if row is None:
            raise KeyError(f"no proposal #{pid}")
        if row["status"] != "pending":
            raise ValueError(f"proposal #{pid} is already {row['status']}")
        change = json.loads(row["change_json"])
        if approve:
            apply_change(cfg, change)
        con.execute("UPDATE proposals SET status=?, decided_at=?, decided_by=?, note=? WHERE id=?",
                    ("approved" if approve else "rejected", time.time(), by, note, pid))
    return {"id": pid, "status": "approved" if approve else "rejected", "change": change}


def apply_change(cfg: dict, change: dict) -> None:
    kind = change.get("type")
    if kind == "config":
        cur = {}
        if OVERRIDES.exists():
            cur = yaml.safe_load(OVERRIDES.read_text(encoding="utf-8")) or {}
        for k, v in change["set"].items():
            set_dotted(cur, k, v)
        OVERRIDES.write_text("# Written by approved MarketLens.ai proposals. Merged over config.yaml.\n"
                             + yaml.safe_dump(cur, sort_keys=True), encoding="utf-8")
    elif kind == "promote_model":
        live = resolve(cfg["runs_dir"]) / "LIVE"
        live.parent.mkdir(parents=True, exist_ok=True)
        live.write_text(change["run_id"], encoding="utf-8")
    else:
        raise ValueError(f"unknown change type {kind!r}")


def live_run(cfg: dict) -> str | None:
    p = resolve(cfg["runs_dir"]) / "LIVE"
    return p.read_text(encoding="utf-8").strip() if p.exists() else None
