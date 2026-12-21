"""Client for an open-weight LLM over the OpenAI-compatible API that Ollama,
vLLM and llama.cpp's server expose locally, and that hosted free tiers (Groq,
OpenRouter) expose too. A hosted API needs a key: it is read only from the
MARKETLENS_LLM_KEY environment variable (or the gitignored .env), never from
config files, so it cannot be committed.

Every call can fail (server down, model missing, bad JSON); callers always
have a deterministic fallback, so the system keeps working without an LLM.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from ..config import get

log = logging.getLogger("marketlens.llm")
T = TypeVar("T", bound=BaseModel)

_THINK = re.compile(r"<think>.*?</think>", re.S)


class LLM:
    def __init__(self, cfg: dict):
        self.enabled = bool(get(cfg, "llm.enabled", True))
        self.base_url = str(get(cfg, "llm.base_url", "http://localhost:11434/v1")).rstrip("/")
        self.model = str(get(cfg, "llm.model", "qwen3:4b"))
        self.vision_model = get(cfg, "llm.vision_model") or None
        self.timeout = float(get(cfg, "llm.timeout_s", 120))
        self.temperature = float(get(cfg, "llm.temperature", 0.2))
        # "none" switches off thinking on hybrid models (Qwen3.5 etc.): much faster on CPU
        self.reasoning_effort = get(cfg, "llm.reasoning_effort") or None
        key = os.environ.get("MARKETLENS_LLM_KEY", "").strip()
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._models: set[str] | None = None
        self._checked = 0.0

    # ------------------------------------------------------------------
    def models(self) -> set[str]:
        if not self.enabled:
            return set()
        if self._models is not None and time.time() - self._checked < 60:
            return self._models
        try:
            r = httpx.get(f"{self.base_url}/models", headers=self.headers, timeout=5)
            r.raise_for_status()
            self._models = {m["id"] for m in r.json().get("data", [])}
        except Exception:
            self._models = set()
        self._checked = time.time()
        return self._models

    def _has(self, name: str | None) -> bool:
        if not name:
            return False
        ms = self.models()
        return name in ms or f"{name}:latest" in ms or any(m.split(":")[0] == name for m in ms)

    def available(self, vision: bool = False) -> bool:
        return self._has(self.vision_model if vision else self.model)

    def status(self) -> str:
        if not self.enabled:
            return "disabled in config"
        ms = self.models()
        if not ms:
            return f"no server at {self.base_url}"
        txt = f"{self.model}: {'ok' if self._has(self.model) else 'missing'}"
        if self.vision_model:
            txt += f", {self.vision_model}: {'ok' if self._has(self.vision_model) else 'missing'}"
        return txt

    # ------------------------------------------------------------------
    def chat(self, system: str, user: str, images: list[bytes] | None = None, json_mode: bool = False,
             vision: bool = False) -> str | None:
        model = self.vision_model if vision else self.model
        if not self._has(model):
            return None
        content: list | str = user
        if images:
            content = [{"type": "text", "text": user}] + [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(im).decode()}}
                for im in images]
        body = {"model": model, "temperature": self.temperature,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        try:
            r = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=self.headers,
                           timeout=self.timeout)
            if r.status_code == 400 and "reasoning_effort" in body:  # server without the option
                body.pop("reasoning_effort")
                r = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=self.headers,
                               timeout=self.timeout)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"] or ""
            return _THINK.sub("", text).strip()
        except Exception as e:
            log.warning("LLM call failed: %s", e)
            return None

    def structured(self, schema: type[T], system: str, user: str, images: list[bytes] | None = None,
                   vision: bool = False) -> T | None:
        """Ask for JSON matching a Pydantic schema; None if anything goes wrong."""
        sys_prompt = (system + "\n\nReply with a single JSON object that matches this JSON schema, and nothing else:\n"
                      + json.dumps(schema.model_json_schema()))
        text = self.chat(sys_prompt, user, images=images, json_mode=True, vision=vision)
        if not text:
            return None
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            return schema.model_validate_json(m.group(0))
        except ValidationError as e:
            log.warning("LLM JSON failed validation: %s", e.errors()[:2])
            return None
