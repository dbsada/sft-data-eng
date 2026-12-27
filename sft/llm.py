"""Minimal LLM client for OpenAI-compatible APIs (standard library only)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

from sft.config import TeacherConfig, teacher_config


@dataclass
class Completion:
    text: str = ""
    reasoning: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None
    error: str | None = None


class Teacher:
    def __init__(
        self,
        config: TeacherConfig | None = None,
        model: str | None = None,
        timeout: float = 180.0,
        attempts: int = 4,
        session: str | None = None,
    ) -> None:
        self.config = teacher_config(model=model) if config is None else config
        if config is not None and model:
            self.config = replace(config, model=model)
        self.timeout = timeout
        self.attempts = attempts
        # OpenCode Go routes and caches per conversation; one id per client is enough.
        self.session = session or f"ses_sft_{uuid.uuid4().hex[:12]}"
        # Retries are hidden by design: a 429 that succeeds leaves no trace in the output.
        self.retries: Counter[str] = Counter()

    def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> Completion:
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        effort = os.environ.get("LLM_REASONING_EFFORT", "").strip()
        if effort:
            payload["reasoning_effort"] = effort
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        for attempt in range(self.attempts):
            try:
                return self._post(url, payload)
            except urllib.error.HTTPError as exc:
                retryable = exc.code in (408, 429, 500, 502, 503, 504)
                if retryable and attempt + 1 < self.attempts:
                    self.retries[f"http_{exc.code}"] += 1
                    time.sleep(self._delay(attempt, exc.headers.get("Retry-After")))
                    continue
                return Completion(error=f"HTTP {exc.code}: {self._body(exc)}")
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt + 1 < self.attempts:
                    self.retries[type(exc).__name__] += 1
                    time.sleep(self._delay(attempt, None))
                    continue
                return Completion(error=f"{type(exc).__name__}: {exc}")
            except (KeyError, IndexError, ValueError) as exc:
                return Completion(error=f"bad response: {exc}")
        return Completion(error="retries exhausted")

    def complete_many(
        self,
        batches: list[list[dict[str, str]]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> list[Completion]:
        with ThreadPoolExecutor(max_workers=self.config.concurrency) as pool:
            return list(pool.map(lambda m: self.complete(m, temperature, max_tokens), batches))

    def _post(self, url: str, payload: dict) -> Completion:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
                # Cloudflare in front of the gateway rejects urllib's default agent (403, code 1010).
                "User-Agent": "opencode-sft/0.1",
                "x-opencode-session": self.session,
            },
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.load(response)
        choice = body["choices"][0]
        usage = body.get("usage") or {}
        message = choice["message"]
        return Completion(
            text=message["content"] or "",
            reasoning=message.get("reasoning_content") or message.get("reasoning"),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            finish_reason=choice.get("finish_reason"),
        )

    @staticmethod
    def _delay(attempt: int, retry_after: str | None) -> float:
        try:
            if retry_after:
                return min(float(retry_after), 60.0)
        except ValueError:
            pass
        return min(2.0**attempt, 30.0)

    @staticmethod
    def _body(exc: urllib.error.HTTPError) -> str:
        try:
            return exc.read().decode(errors="replace")[:200]
        except Exception:
            return ""
