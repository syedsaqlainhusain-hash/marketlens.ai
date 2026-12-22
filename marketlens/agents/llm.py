"""Client for an open-weight LLM over the OpenAI-compatible API that Ollama,
vLLM and llama.cpp's server expose locally, and that hosted free tiers (Groq,
OpenRouter, Gemini) expose too. Text and image work can go to different
endpoints (llm.vision_base_url), e.g. a fast text model on one provider and an
image-reading model on another. Keys are read only from the environment
(MARKETLENS_LLM_KEY, MARKETLENS_LLM_VISION_KEY) or the gitignored .env, never
from config files, so they cannot be committed.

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

try:  # use the Windows/macOS certificate store, so HTTPS works behind TLS-inspecting antivirus/proxies
    import truststore
    truststore.inject_into_ssl()
except Exception:  # pragma: no cover - verification stays on either way
    pass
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
        self.vision_base_url = str(get(cfg, "llm.vision_base_url") or self.base_url).rstrip("/")
        vkey = os.environ.get("MARKETLENS_LLM_VISION_KEY", "").strip()
        if vkey:
            self.vision_headers = {"Authorization": f"Bearer {vkey}"}
        else:  # same server: same key; another server without its own key: none
            self.vision_headers = self.headers if self.vision_base_url == self.base_url else {}
        self._models: dict[str, tuple[set[str], float]] = {}

    # ------------------------------------------------------------------
    def _endpoint(self, vision: bool) -> tuple[str, dict]:
        return (self.vision_base_url, self.vision_headers) if vision else (self.base_url, self.headers)

    def models(self, vision: bool = False) -> set[str]:
        if not self.enabled:
            return set()
        url, headers = self._endpoint(vision)
        cached = self._models.get(url)
        if cached and time.time() - cached[1] < 60:
            return cached[0]
        try:
            r = httpx.get(f"{url}/models", headers=headers, timeout=10)
            r.raise_for_status()
            # Gemini lists ids as "models/<name>"; callers use the bare name
            ms = {m["id"].removeprefix("models/") for m in r.json().get("data", [])}
        except Exception:
            ms = set()
        self._models[url] = (ms, time.time())
        return ms

    def _has(self, name: str | None, vision: bool = False) -> bool:
        if not name:
            return False
        ms = self.models(vision)
        return name in ms or f"{name}:latest" in ms or any(m.split(":")[0] == name for m in ms)

    def available(self, vision: bool = False) -> bool:
        return self._has(self.vision_model if vision else self.model, vision)

    def status(self) -> str:
        if not self.enabled:
            return "disabled in config"
        if not self.models():
            return f"no server at {self.base_url}"
        txt = f"{self.model}: {'ok' if self._has(self.model) else 'missing'}"
        if self.vision_model:
            where = "" if self.vision_base_url == self.base_url else f" (at {self.vision_base_url})"
            txt += f", {self.vision_model}{where}: {'ok' if self._has(self.vision_model, True) else 'missing'}"
        return txt

    # ------------------------------------------------------------------
    def chat(self, system: str, user: str, images: list[bytes] | None = None, json_mode: bool = False,
             vision: bool = False) -> str | None:
        model = self.vision_model if vision else self.model
        if not self._has(model, vision):
            return None
        url, headers = self._endpoint(vision)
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
            r = self._post(url, headers, body)
            if r.status_code == 400 and "reasoning_effort" in body:  # server without the option
                body.pop("reasoning_effort")
                r = self._post(url, headers, body)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"] or ""
            return _THINK.sub("", text).strip()
        except Exception as e:
            log.warning("LLM call failed: %s", e)
            return None

    RETRY_STATUS = (429, 500, 502, 503, 504)  # rate limit / overloaded: worth another try
    RETRY_WAIT_S = (2.0, 6.0)

    def _post(self, url: str, headers: dict, body: dict) -> httpx.Response:
        r = httpx.post(f"{url}/chat/completions", json=body, headers=headers, timeout=self.timeout)
        for wait in self.RETRY_WAIT_S:
            if r.status_code not in self.RETRY_STATUS:
                break
            retry_after = r.headers.get("retry-after", "")
            time.sleep(min(float(retry_after), 30.0) if retry_after.replace(".", "", 1).isdigit() else wait)
            r = httpx.post(f"{url}/chat/completions", json=body, headers=headers, timeout=self.timeout)
        return r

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
