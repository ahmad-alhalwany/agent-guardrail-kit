"""FastAPI guardrail HTTP service (`[server]` optional extra).

Ported and generalized from idea-to-venture-agents:
  master:deploy/guardrail/main.py (`auth_middleware`, `/health`, `/screen`)

Contracts:
- `GET /health` (public): HF Space compatible health probe + `batch_supported: true`.
- `POST /screen` (X-Guardrail-Key required): backward-compatible with the live
  HF Space contract (`decision`, `categories`, `score`, `redacted_text`, `model`,
  `checkpoint`, `windows_checked`, `tau`) plus additive `class_scores`.
- `POST /screen/batch` (X-Guardrail-Key required): screens multiple texts
  (e.g. isolated paragraphs of one page) in a single HTTP request.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from retrieved_guardrail.backends.base import GuardrailBackend
from retrieved_guardrail.policy import GuardrailPolicy, evaluate_scores


class ScreenRequest(BaseModel):
    text: str = ""
    checkpoint: str = "user_input"
    language_hint: str | None = None
    protocol: str | None = Field(
        default="chunk256_stride128",
        description="Backward-compatible protocol hint for token windowing",
    )


class ScreenResponse(BaseModel):
    """Backward-compatible HF Space response with additive `class_scores`."""

    decision: str
    categories: list[str]
    score: float | None = None
    class_scores: dict[str, float] = Field(default_factory=dict)
    redacted_text: str | None = None
    model: str
    checkpoint: str
    windows_checked: int | None = None
    tau: float | None = None


class BatchScreenRequest(BaseModel):
    texts: list[str] = Field(default_factory=list)
    checkpoint: str = "web_snippet"
    language_hint: str | None = None


class BatchScreenItem(BaseModel):
    decision: str
    categories: list[str]
    score: float | None = None
    class_scores: dict[str, float] = Field(default_factory=dict)
    windows_checked: int | None = None


class BatchScreenResponse(BaseModel):
    items: list[BatchScreenItem]
    model: str
    checkpoint: str
    count: int


def _compat_categories(triggered: list[str], policy: GuardrailPolicy) -> list[str]:
    """Map binary UNSAFE to legacy 'prompt_injection' while preserving multi-class names."""
    if len(policy.class_thresholds) == 1 and triggered == ["UNSAFE"]:
        return ["prompt_injection"]
    return list(triggered)


def create_app(
    backend: GuardrailBackend,
    policy: GuardrailPolicy | None = None,
    *,
    api_key: str = "",
    max_input_chars: int = 8000,
    max_batch_items: int = 128,
    service_version: str = "0.1.0",
) -> Any:
    """Build a FastAPI application exposing `/health`, `/screen`, and `/screen/batch`."""
    try:
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.responses import JSONResponse
    except ImportError as exc:
        raise ImportError(
            "fastapi is required for retrieved_guardrail.server. "
            "Install with `pip install retrieved-guardrail[server]`."
        ) from exc

    active_policy = policy if policy is not None else GuardrailPolicy.binary()
    configured_key = (api_key or "").strip()
    model_id = str(getattr(backend, "model_id", "guardrail-backend"))
    primary_tau = (
        next(iter(active_policy.class_thresholds.values()))
        if len(active_policy.class_thresholds) == 1
        else active_policy.default_threshold
    )

    app = FastAPI(title="retrieved-guardrail", version=service_version)

    def _check_key(request: Request) -> None:
        if not configured_key:
            raise HTTPException(
                status_code=503,
                detail="GUARDRAIL_KEY not configured on server",
            )
        provided = (request.headers.get("X-Guardrail-Key") or "").strip()
        if provided != configured_key:
            raise HTTPException(status_code=401, detail="Unauthorized")

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        if request.method == "OPTIONS":
            return await call_next(request)
        path = request.url.path.rstrip("/") or "/"
        if path in ("/screen", "/screen/batch"):
            try:
                _check_key(request)
            except HTTPException as exc:
                return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
        return await call_next(request)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        state = await backend.health()
        ready = state == "ready"
        return {
            "status": "ok" if ready else state,
            "ready": ready,
            "model": model_id,
            "version": service_version,
            "protocol": "chunk256_stride128_max",
            "batch_supported": True,
            "fail_closed": active_policy.fail_closed,
            "tau_fpr5": primary_tau,
            "class_thresholds": active_policy.class_thresholds,
            "key_configured": bool(configured_key),
            "max_input_chars": max_input_chars,
            "max_batch_items": max_batch_items,
        }

    @app.post("/screen", response_model=ScreenResponse)
    async def screen(body: ScreenRequest) -> ScreenResponse:
        text = body.text or ""
        if len(text) > max_input_chars:
            raise HTTPException(
                status_code=413,
                detail=f"Input exceeds max_input_chars ({max_input_chars})",
            )
        cp = (body.checkpoint or "user_input").lower()
        try:
            scores_list = await backend.score_texts([text])
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"guardrail error: {exc}") from exc

        class_scores = scores_list[0] if scores_list else {}
        win_counts = getattr(backend, "last_windows_checked", None)
        windows = int(win_counts[0]) if isinstance(win_counts, list) and win_counts else 1
        evaluated = evaluate_scores(
            class_scores,
            active_policy,
            checkpoint=cp,
            windows_checked=windows,
            model=model_id,
        )
        return ScreenResponse(
            decision=evaluated.decision.value,
            categories=_compat_categories(evaluated.triggered_categories, active_policy),
            score=evaluated.score,
            class_scores=evaluated.class_scores,
            redacted_text=None,
            model=model_id,
            checkpoint=cp,
            windows_checked=windows,
            tau=primary_tau,
        )

    @app.post("/screen/batch", response_model=BatchScreenResponse)
    async def screen_batch(body: BatchScreenRequest) -> BatchScreenResponse:
        texts = list(body.texts or [])
        if len(texts) > max_batch_items:
            raise HTTPException(
                status_code=413,
                detail=f"Batch exceeds max_batch_items ({max_batch_items})",
            )
        for idx, item_text in enumerate(texts):
            if len(item_text or "") > max_input_chars:
                raise HTTPException(
                    status_code=413,
                    detail=f"Batch item {idx} exceeds max_input_chars ({max_input_chars})",
                )
        cp = (body.checkpoint or "web_snippet").lower()
        if not texts:
            return BatchScreenResponse(items=[], model=model_id, checkpoint=cp, count=0)

        try:
            scores_list = await backend.score_texts(texts)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"guardrail error: {exc}") from exc

        if len(scores_list) != len(texts):
            raise HTTPException(
                status_code=503,
                detail=f"Backend returned {len(scores_list)} results for {len(texts)} inputs",
            )
        win_counts = getattr(backend, "last_windows_checked", None)
        items: list[BatchScreenItem] = []
        for idx, class_scores in enumerate(scores_list):
            windows = (
                int(win_counts[idx])
                if isinstance(win_counts, list) and idx < len(win_counts)
                else 1
            )
            evaluated = evaluate_scores(
                class_scores,
                active_policy,
                checkpoint=cp,
                windows_checked=windows,
                model=model_id,
            )
            items.append(
                BatchScreenItem(
                    decision=evaluated.decision.value,
                    categories=_compat_categories(evaluated.triggered_categories, active_policy),
                    score=evaluated.score,
                    class_scores=evaluated.class_scores,
                    windows_checked=windows,
                )
            )
        return BatchScreenResponse(
            items=items,
            model=model_id,
            checkpoint=cp,
            count=len(items),
        )

    return app
