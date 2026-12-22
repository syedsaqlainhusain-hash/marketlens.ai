"""Configuration loading: config.yaml merged with approved overrides."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.yaml"
OVERRIDES = ROOT / "config.overrides.yaml"


def deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_dotenv(path: Path | None = None) -> None:
    """Read KEY=VALUE lines from the gitignored .env into os.environ (real env vars win)."""
    path = path or ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def load_config(path: str | Path | None = None, overrides: str | Path | None = OVERRIDES) -> dict:
    load_dotenv()
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if overrides and Path(overrides).exists():
        with open(overrides, encoding="utf-8") as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    # deployment-level settings (docker-compose), never trading parameters
    for env, key in (("MARKETLENS_LLM_URL", "llm.base_url"), ("MARKETLENS_LLM_MODEL", "llm.model"),
                     ("MARKETLENS_LLM_VISION_MODEL", "llm.vision_model"),
                     ("MARKETLENS_LLM_VISION_URL", "llm.vision_base_url"),
                     ("MARKETLENS_NTFY_URL", "notify.ntfy_url"), ("MARKETLENS_EXCHANGE", "exchange"),
                     ("MARKETLENS_SYMBOL", "symbol")):
        if os.environ.get(env):
            set_dotted(cfg, key, os.environ[env])
    return cfg


def get(cfg: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = cfg
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def resolve(path: str | Path) -> Path:
    """Paths in config are relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
