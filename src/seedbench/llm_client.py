"""OpenAI-compatible client for the judge and the generator.

- Base URL normalized to /v1; GET /models, POST /chat/completions.
- Bounded retry for transient failures/timeouts; concurrency semaphore.
- Append-only usage + raw response logs; auth headers never logged.
- Tests inject a ``transport`` callable; no network required offline.

The judge client is deliberately a separate instance with role="judge";
generation code must never receive a judge client (and judge code never a
generator client). The ``role`` attribute is checked by judge.py.
"""
from __future__ import annotations

import json
import random
import threading
import time
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import httpx

from .schemas import UsageRecord

Transport = Callable[[dict[str, Any], dict[str, str], str], dict[str, Any]]
"""(request_dict, headers, call_key) -> response_dict; raises on failure."""


class LLMError(RuntimeError):
    def __init__(self, message: str, *, transient: bool = False,
                 status: Optional[int] = None):
        super().__init__(message)
        self.transient = transient
        self.status = status


class LLMClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: Optional[str] = None,
        role: Literal["generator", "judge"] = "generator",
        timeout_s: float = 120.0,
        max_retries: int = 4,
        max_concurrency: int = 4,
        log_dir: Optional[Path] = None,
        transport: Optional[Transport] = None,
        client: Optional[httpx.Client] = None,
    ):
        url = base_url.rstrip("/")
        if not url.endswith("/v1"):
            url += "/v1"
        self.base_url = url
        self.model = model
        self.api_key = api_key
        self.role = role
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self._sem = threading.Semaphore(max_concurrency)
        self.log_dir = Path(log_dir) if log_dir else None
        self._transport = transport
        self._client = client
        self._lock = threading.Lock()
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- http

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _http_transport(self, method: str, request: dict[str, Any]) -> dict[str, Any]:
        if self._client is None:
            self._client = httpx.Client()
        url = self.base_url + ("/models" if method == "GET" else "/chat/completions")
        resp = self._client.request(
            method, url, json=request if method == "POST" else None,
            headers=self._headers(), timeout=self.timeout_s)
        if resp.status_code in (408, 429) or resp.status_code >= 500:
            raise LLMError(f"HTTP {resp.status_code}", transient=True,
                           status=resp.status_code)
        if resp.status_code >= 400:
            raise LLMError(f"HTTP {resp.status_code}: {resp.text[:200]}",
                           status=resp.status_code)
        return resp.json()

    # -------------------------------------------------------------- calls

    def list_models(self) -> list[str]:
        data = self._http_transport("GET", {})
        return [m["id"] for m in data["data"]]

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        call_key: str,
        call_kind: str = "generation",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        arm: Optional[str] = None,
        replicate: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> dict[str, Any]:
        """One chat completion with bounded retry, logging and usage metering.

        Returns {"text", "usage", "latency_ms", "call_id", "raw"}.
        """
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            request["seed"] = seed
        with self._sem:
            return self._with_retry(request, call_key=call_key,
                                    call_kind=call_kind, arm=arm,
                                    replicate=replicate)

    def _with_retry(self, request: dict[str, Any], *, call_key: str,
                    call_kind: str, arm: Optional[str],
                    replicate: Optional[int]) -> dict[str, Any]:
        rng = random.Random(call_key)  # deterministic retry timing per call key
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            started = time.time()
            try:
                raw = (self._transport(request, self._headers(), call_key)
                       if self._transport else self._http_transport("POST", request))
                latency = (time.time() - started) * 1000.0
                text = raw["choices"][0]["message"]["content"]
                usage = raw.get("usage") or {}
                rec = UsageRecord(
                    call_key=call_key, role="judge" if self.role == "judge" else "generator",
                    arm=arm, replicate=replicate, model=self.model,
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                    total_tokens=int(usage.get("total_tokens", 0)),
                    usage_source="api" if usage else "estimated",
                    latency_ms=latency, call_id=raw.get("id", ""),
                    call_kind=call_kind,
                    timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                )
                self._log(rec, request, raw, text)
                return {"text": text, "usage": rec.model_dump(),
                        "latency_ms": latency, "call_id": rec.call_id, "raw": raw}
            except LLMError as exc:
                last_exc = exc
                if not exc.transient or attempt >= self.max_retries:
                    break
                time.sleep(min(2 ** attempt, 16) * (0.5 + rng.random()))
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(min(2 ** attempt, 16) * (0.5 + rng.random()))
        raise LLMError(f"call {call_key} failed after bounded retries: {last_exc}")

    # -------------------------------------------------------------- logs

    def _log(self, rec: UsageRecord, request: dict[str, Any],
             raw: dict[str, Any], text: str) -> None:
        if not self.log_dir:
            return
        with self._lock:
            with open(self.log_dir / "usage.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec.model_dump(), ensure_ascii=False) + "\n")
            sanitized_request = {k: v for k, v in request.items()
                                 if k not in ("messages",)}
            with open(self.log_dir / "raw_responses.jsonl", "a",
                      encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "call_key": rec.call_key, "model": rec.model,
                    "request_meta": sanitized_request,
                    "response": raw, "text": text,
                }, ensure_ascii=False) + "\n")


def make_client(config_endpoint, role: str, log_dir: Optional[Path] = None,
                **kwargs) -> LLMClient:
    return LLMClient(
        base_url=config_endpoint.base_url,
        model=config_endpoint.model,
        api_key=config_endpoint.api_key,
        role=role,  # type: ignore[arg-type]
        log_dir=log_dir,
        **kwargs,
    )


class MockTransport:
    """Deterministic localhost/mock transport for offline tests and smoke.

    ``responses`` maps a call_key substring to canned assistant text, or to
    a list of texts cycled in call order ("" / "*" matches anything). Usage
    is simulated and no network is used.
    """

    def __init__(self, responses: dict[str, Any], default: str = "{}"):
        self.responses = responses
        self.default = default
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._cursors: dict[str, int] = {}

    def __call__(self, request: dict[str, Any], headers: dict[str, str],
                 call_key: str) -> dict[str, Any]:
        self.calls.append((call_key, request))
        body: Optional[str] = None
        for key, value in self.responses.items():
            if key == "*" or key in call_key:
                if isinstance(value, list):
                    i = self._cursors.get(key, 0)
                    self._cursors[key] = i + 1
                    body = value[i % len(value)]
                else:
                    body = value
                break
        if body is None:
            body = self.default
        return {
            "id": "mock-call",
            "choices": [{"message": {"content": body}}],
            "usage": {"prompt_tokens": len(call_key) * 4,
                      "completion_tokens": len(body) // 4,
                      "total_tokens": len(call_key) * 4 + len(body) // 4},
        }