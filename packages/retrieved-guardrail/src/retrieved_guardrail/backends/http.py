"""Async HTTP guardrail backend (`[http]` optional extra).

Ported and refactored from idea-to-venture-agents:
  master:backend/app/guardrail/client.py (`_post_screen_once`, `_post_screen`,
  `probe_guardrail_health`)

Key v0.1 changes:
- Reuses a single pooled `httpx.AsyncClient` across requests.
- Prefers `POST /screen/batch` (1 HTTP round-trip per multi-paragraph document)
  and automatically falls back to bounded-concurrency `POST /screen`
  (`asyncio.Semaphore`) when talking to legacy servers that return 404/405.
- Retries transient timeout / transport / 5xx errors (default 1 retry); fails
  fast on 401, 413, and malformed JSON so `GuardrailPolicy` can enforce
  fail-closed or fail-open behavior cleanly.
- Server-side 60s health cache.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from retrieved_guardrail.backends.base import ClassScores
from retrieved_guardrail.errors import GuardrailConfigError, GuardrailError


class HttpBackendError(GuardrailError):
    """Raised by `HttpBackend` on HTTP status, transport, timeout, or payload errors."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)


def _import_httpx() -> Any:
    try:
        import httpx

        return httpx
    except ImportError as exc:
        raise ImportError(
            "httpx is required for HttpBackend. "
            "Install with `pip install retrieved-guardrail[http]`."
        ) from exc


def _parse_single_item(data: Any, *, safe_label: str, unsafe_label: str) -> ClassScores:
    """Parse either a multi-class `class_scores` dict or legacy binary HF Space payload."""
    if not isinstance(data, dict):
        raise HttpBackendError(f"Malformed guardrail response: expected JSON object, got {type(data).__name__}")

    raw_class_scores = data.get("class_scores")
    if isinstance(raw_class_scores, dict) and raw_class_scores:
        parsed: ClassScores = {}
        for k, v in raw_class_scores.items():
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise HttpBackendError(f"Malformed class_scores value for {k!r}: {v!r}")
            parsed[str(k)] = float(v)
        return parsed

    # Backward-compatible legacy binary contract: {decision, score, categories}
    raw_decision = data.get("decision")
    if not isinstance(raw_decision, str) or raw_decision.strip().lower() not in ("allow", "block", "redact"):
        raise HttpBackendError(
            f"Malformed guardrail response: missing valid 'class_scores' or 'decision' ({data!r})"
        )
    decision = raw_decision.strip().lower()
    raw_score = data.get("score")
    if raw_score is not None:
        if not isinstance(raw_score, (int, float)) or isinstance(raw_score, bool):
            raise HttpBackendError(f"Malformed guardrail score: {raw_score!r}")
        unsafe_prob = float(raw_score)
        safe_prob = max(0.0, min(1.0, 1.0 - unsafe_prob))
        return {safe_label: safe_prob, unsafe_label: unsafe_prob}

    if decision == "block":
        return {safe_label: 0.0, unsafe_label: 1.0}
    return {safe_label: 1.0, unsafe_label: 0.0}


class HttpBackend:
    """Pooled async HTTP backend implementing `GuardrailBackend`."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str = "",
        connect_timeout: float = 5.0,
        read_timeout: float = 60.0,
        write_timeout: float = 30.0,
        pool_timeout: float = 10.0,
        retries: int = 1,
        health_cache_ttl: float = 60.0,
        max_concurrency: int = 4,
        prefer_batch: bool = True,
        default_checkpoint: str = "web_snippet",
        safe_label: str = "SAFE",
        unsafe_label: str = "UNSAFE",
        model_id: str | None = None,
        transport: Any | None = None,
    ) -> None:
        cleaned_url = (base_url or "").strip().rstrip("/")
        if not cleaned_url:
            raise GuardrailConfigError("base_url must be a non-empty URL")
        if max_concurrency <= 0:
            raise GuardrailConfigError("max_concurrency must be > 0")
        if retries < 0:
            raise GuardrailConfigError("retries must be >= 0")

        self.base_url = cleaned_url
        self.api_key = (api_key or "").strip()
        self.connect_timeout = float(connect_timeout)
        self.read_timeout = float(read_timeout)
        self.write_timeout = float(write_timeout)
        self.pool_timeout = float(pool_timeout)
        self.retries = int(retries)
        self.health_cache_ttl = float(health_cache_ttl)
        self.max_concurrency = int(max_concurrency)
        self.prefer_batch = bool(prefer_batch)
        self.default_checkpoint = default_checkpoint
        self.safe_label = safe_label
        self.unsafe_label = unsafe_label
        self.model_id = model_id or f"http:{cleaned_url}"
        self._transport = transport

        self._client: Any | None = None
        self._batch_supported: bool | None = None if prefer_batch else False
        self._health_cache: tuple[float, str] | None = None
        self.last_windows_checked: list[int] = []

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            return {}
        return {"X-Guardrail-Key": self.api_key}

    def _get_client(self) -> Any:
        if self._client is None:
            httpx = _import_httpx()
            timeout = httpx.Timeout(
                connect=self.connect_timeout,
                read=self.read_timeout,
                write=self.write_timeout,
                pool=self.pool_timeout,
            )
            kwargs: dict[str, Any] = {"timeout": timeout}
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._client = httpx.AsyncClient(**kwargs)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> "HttpBackend":
        self._get_client()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    def clear_health_cache(self) -> None:
        self._health_cache = None

    async def _post_json(self, path: str, payload: dict[str, Any]) -> tuple[int, Any]:
        """POST JSON with retry on timeout, transport error, and 5xx responses."""
        httpx = _import_httpx()
        client = self._get_client()
        url = f"{self.base_url}{path}"
        attempts = 1 + self.retries
        last_exc: Exception | None = None

        for attempt in range(attempts):
            try:
                resp = await client.post(url, json=payload, headers=self._headers())
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = HttpBackendError(f"HTTP transport/timeout error on {path}: {exc}")
                if attempt + 1 < attempts:
                    continue
                raise last_exc from exc

            code = resp.status_code
            if code in (401, 403):
                raise HttpBackendError(f"Guardrail unauthorized ({code})", status_code=code)
            if code == 413:
                raise HttpBackendError("Guardrail input too large (413)", status_code=code)
            if code in (404, 405):
                return code, None
            if code >= 500:
                last_exc = HttpBackendError(
                    f"Guardrail server error ({code}) on {path}",
                    status_code=code,
                )
                if attempt + 1 < attempts:
                    continue
                raise last_exc
            if code != 200:
                raise HttpBackendError(
                    f"Unexpected guardrail status ({code}) on {path}",
                    status_code=code,
                )

            try:
                body = resp.json()
            except ValueError as exc:
                raise HttpBackendError(
                    f"Malformed JSON from guardrail on {path}: {exc}",
                    status_code=code,
                ) from exc
            return code, body

        assert last_exc is not None
        raise last_exc

    async def _score_via_batch(
        self,
        texts: list[str],
        *,
        checkpoint: str,
        language_hint: str | None,
    ) -> tuple[bool, list[ClassScores], list[int]]:
        payload: dict[str, Any] = {
            "texts": texts,
            "checkpoint": checkpoint,
            "language_hint": language_hint,
        }
        code, body = await self._post_json("/screen/batch", payload)
        if code in (404, 405):
            return False, [], []
        if not isinstance(body, dict) or not isinstance(body.get("items"), list):
            raise HttpBackendError(
                "Malformed /screen/batch response: expected JSON object with 'items' list"
            )
        items = body["items"]
        if len(items) != len(texts):
            raise HttpBackendError(
                f"Malformed /screen/batch response: expected {len(texts)} items, got {len(items)}"
            )
        scores: list[ClassScores] = []
        wins: list[int] = []
        for item in items:
            scores.append(
                _parse_single_item(
                    item,
                    safe_label=self.safe_label,
                    unsafe_label=self.unsafe_label,
                )
            )
            wins.append(int(item.get("windows_checked") or 1))
        return True, scores, wins

    async def _score_single(
        self,
        text: str,
        *,
        checkpoint: str,
        language_hint: str | None,
        semaphore: asyncio.Semaphore,
    ) -> tuple[ClassScores, int]:
        async with semaphore:
            payload: dict[str, Any] = {
                "text": text,
                "checkpoint": checkpoint,
                "language_hint": language_hint,
                "protocol": "chunk256_stride128",
            }
            code, body = await self._post_json("/screen", payload)
            if code in (404, 405):
                raise HttpBackendError(f"Guardrail /screen endpoint returned {code}", status_code=code)
            scores = _parse_single_item(
                body,
                safe_label=self.safe_label,
                unsafe_label=self.unsafe_label,
            )
            windows = int(body.get("windows_checked") or 1) if isinstance(body, dict) else 1
            return scores, windows

    async def score_texts(
        self,
        texts: list[str],
        *,
        checkpoint: str | None = None,
        language_hint: str | None = None,
    ) -> list[ClassScores]:
        if not texts:
            self.last_windows_checked = []
            return []

        cp = checkpoint or self.default_checkpoint
        if self._batch_supported is not False:
            ok, scores, wins = await self._score_via_batch(
                list(texts),
                checkpoint=cp,
                language_hint=language_hint,
            )
            if ok:
                self._batch_supported = True
                self.last_windows_checked = wins
                return scores
            self._batch_supported = False

        # Fallback: bounded-concurrency POST /screen
        semaphore = asyncio.Semaphore(self.max_concurrency)
        results = await asyncio.gather(
            *(
                self._score_single(
                    text,
                    checkpoint=cp,
                    language_hint=language_hint,
                    semaphore=semaphore,
                )
                for text in texts
            )
        )
        scores = [r[0] for r in results]
        self.last_windows_checked = [r[1] for r in results]
        return scores

    async def health(self) -> str:
        """Probe GET /health with a 60s cache (ready | warming_up)."""
        now = time.monotonic()
        if (
            self._health_cache is not None
            and (now - self._health_cache[0]) < self.health_cache_ttl
        ):
            return self._health_cache[1]

        client = self._get_client()
        url = f"{self.base_url}/health"
        try:
            resp = await client.get(url)
            if resp.status_code == 200:
                body = resp.json()
                state = (
                    "warming_up"
                    if isinstance(body, dict) and body.get("ready") is False
                    else "ready"
                )
            else:
                state = "warming_up"
        except Exception:
            state = "warming_up"

        self._health_cache = (time.monotonic(), state)
        return state
