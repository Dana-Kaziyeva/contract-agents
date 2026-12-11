"""Thin client for a locally served open-source LLM (vLLM / Ollama / llama.cpp server).

All agents and the baseline go through this one class, so they share the same model.
Responses are cached on disk (key = model + prompts + settings), so reruns are free and
results are reproducible across teammates who share the cache folder.
"""
import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from . import config


def parse_json(text: str, default: Any = None) -> Any:
    """Parse model output as JSON, tolerating code fences and surrounding prose."""
    default = {} if default is None else default
    if not text:
        return default
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        i, j = text.find(open_ch), text.rfind(close_ch)
        if i != -1 and j > i:
            try:
                return json.loads(text[i:j + 1])
            except json.JSONDecodeError:
                continue
    return default


class LLM:
    def __init__(self, model: Optional[str] = None, api_base: Optional[str] = None,
                 cache_dir: Optional[str] = None, temperature: float = config.TEMPERATURE,
                 max_tokens: int = config.MAX_OUTPUT_TOKENS, json_mode: bool = config.JSON_MODE):
        self.model = model or config.MODEL_NAME
        self.api_base = (api_base or config.API_BASE).rstrip("/")
        self.cache_dir = Path(cache_dir or config.CACHE_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.json_mode = json_mode
        self._lock = threading.Lock()
        self.stats = {"calls": 0, "cache_hits": 0, "prompt_tokens": 0,
                      "completion_tokens": 0, "llm_seconds": 0.0}

    # -- bookkeeping -------------------------------------------------------------------------
    def snapshot(self) -> Dict[str, float]:
        with self._lock:
            return dict(self.stats)

    def usage_since(self, before: Dict[str, float]) -> Dict[str, float]:
        now = self.snapshot()
        return {k: now[k] - before[k] for k in now}

    def _record(self, usage: dict, cached: bool) -> None:
        with self._lock:
            self.stats["calls"] += 1
            self.stats["cache_hits"] += int(cached)
            self.stats["prompt_tokens"] += usage.get("prompt_tokens", 0)
            self.stats["completion_tokens"] += usage.get("completion_tokens", 0)
            self.stats["llm_seconds"] += usage.get("seconds", 0.0)

    # -- calls -------------------------------------------------------------------------------
    def _key(self, messages: List[dict]) -> str:
        payload = json.dumps([self.model, messages, self.temperature, self.max_tokens, self.json_mode],
                             sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def chat(self, system: str, user: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        path = self.cache_dir / (self._key(messages) + ".json")
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            self._record(cached["usage"], cached=True)
            return cached["content"]

        body = {"model": self.model, "messages": messages,
                "temperature": self.temperature, "max_tokens": self.max_tokens}
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}

        last_error = None
        for attempt in range(3):
            t0 = time.time()
            try:
                resp = requests.post(self.api_base + "/chat/completions", json=body,
                                     timeout=config.REQUEST_TIMEOUT)
                resp.raise_for_status()
                data = resp.json()
                content = data["choices"][0]["message"]["content"] or ""
                usage = dict(data.get("usage") or {})
                usage["seconds"] = time.time() - t0
                path.write_text(json.dumps({"content": content, "usage": usage}), encoding="utf-8")
                self._record(usage, cached=False)
                return content
            except (requests.RequestException, KeyError, ValueError) as err:
                last_error = err
                time.sleep(2 ** attempt)
        raise RuntimeError(
            f"LLM request failed after 3 attempts: {last_error}\n"
            f"Is the model server running at {self.api_base}? On Colab, rerun the 'start the AI model' cell "
            f"and wait for 'server ready' (the GPU runtime may have been reset).")

    def chat_json(self, system: str, user: str) -> Any:
        """Call the model and parse the answer as JSON ({} if it cannot be parsed)."""
        return parse_json(self.chat(system, user), default={})
