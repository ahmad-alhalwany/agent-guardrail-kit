"""High-level Guardrail orchestrator: per-paragraph screening + provenance + policy."""

from __future__ import annotations

import hashlib
import hmac
import inspect
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import Any

from retrieved_guardrail.backends.base import ClassScores, GuardrailBackend
from retrieved_guardrail.errors import GuardrailBlockedError
from retrieved_guardrail.language import detect_language
from retrieved_guardrail.policy import (
    GuardrailPolicy,
    aggregate_paragraph_results,
    evaluate_scores,
    handle_backend_failure,
    is_low_evidence,
)
from retrieved_guardrail.segmentation import split_paragraphs
from retrieved_guardrail.types import (
    Checkpoint,
    Decision,
    ParagraphScore,
    RetrievedItem,
    RetrievedScreenReport,
    ScreenedItem,
    ScreenResult,
    SourceProvenance,
    VerificationStatus,
)


def hmac_text_hash(text: str, key: str) -> str:
    """Compute HMAC-SHA256 digest of text so logs never need raw input text.

    Ported from idea-to-venture-agents master:backend/app/guardrail/client.py (`_hash_text`).
    """
    return hmac.new(
        key.encode("utf-8"),
        (text or "").encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


class Guardrail:
    """Coordinates segmentation, backend scoring, policy evaluation, and provenance."""

    def __init__(
        self,
        backend: GuardrailBackend,
        policy: GuardrailPolicy | None = None,
        *,
        per_paragraph: bool = True,
        max_paragraph_chars: int | None = None,
        detect_lang: bool = True,
        hash_key: str | None = None,
        on_event: Callable[[ScreenResult], Any] | None = None,
    ) -> None:
        self.backend = backend
        self.policy = policy if policy is not None else GuardrailPolicy.binary()
        self.per_paragraph = bool(per_paragraph)
        self.max_paragraph_chars = max_paragraph_chars
        self.detect_lang = bool(detect_lang)
        self.hash_key = hash_key
        self.on_event = on_event

    async def _emit_event(self, result: ScreenResult) -> None:
        if self.on_event is None:
            return
        maybe = self.on_event(result)
        if inspect.isawaitable(maybe):
            await maybe

    def _resolve_language(self, text: str, language_hint: str | None) -> str | None:
        hint = (language_hint or "").strip().lower()
        if hint:
            return hint
        if not self.detect_lang:
            return None
        return detect_language(text)

    def _hash(self, text: str) -> str | None:
        if not self.hash_key:
            return None
        return hmac_text_hash(text, self.hash_key)

    async def _call_backend(
        self,
        segments: list[str],
        *,
        checkpoint: Checkpoint | str,
        language: str | None,
    ) -> tuple[list[ClassScores], list[int]]:
        """Invoke backend.score_texts, passing optional checkpoint/language if accepted."""
        sig = inspect.signature(self.backend.score_texts)
        kwargs: dict[str, Any] = {}
        if "checkpoint" in sig.parameters:
            kwargs["checkpoint"] = str(checkpoint)
        if "language_hint" in sig.parameters:
            kwargs["language_hint"] = language

        scores = await self.backend.score_texts(segments, **kwargs)
        if len(scores) != len(segments):
            raise ValueError(
                f"Backend returned {len(scores)} score dicts for {len(segments)} segments"
            )
        win_counts = getattr(self.backend, "last_windows_checked", None)
        if isinstance(win_counts, list) and len(win_counts) == len(segments):
            windows = [int(w) for w in win_counts]
        else:
            windows = [1] * len(segments)
        return scores, windows

    def _backend_metadata(self) -> dict[str, Any]:
        meta = getattr(self.backend, "last_metadata", None)
        if isinstance(meta, dict):
            return dict(meta)
        cfg = getattr(self.backend, "inference_config", None)
        if cfg is not None and hasattr(cfg, "to_dict"):
            return {
                "inference_config": cfg.to_dict(),
                "onnxruntime_version": getattr(cfg, "onnxruntime_version", None),
            }
        return {}

    async def screen_text(
        self,
        text: str,
        *,
        checkpoint: Checkpoint | str = Checkpoint.USER_INPUT,
        per_paragraph: bool | None = None,
        language_hint: str | None = None,
        raise_on_block: bool = False,
    ) -> ScreenResult:
        """Screen a single text (default: per-paragraph isolation + fail-closed)."""
        use_paragraphs = self.per_paragraph if per_paragraph is None else per_paragraph
        lang = self._resolve_language(text, language_hint)
        text_hash = self._hash(text)
        model_id = getattr(self.backend, "model_id", None)

        if use_paragraphs:
            segments = split_paragraphs(text, max_paragraph_chars=self.max_paragraph_chars)
        else:
            cleaned = (text or "").strip()
            segments = [cleaned] if cleaned else []

        if not segments:
            result = ScreenResult(
                decision=Decision.ALLOW,
                class_scores={},
                score=None,
                triggered_categories=[],
                thresholds_applied={},
                language=lang,
                paragraphs_checked=0,
                windows_checked=0,
                paragraphs=[],
                latency_ms=0,
                text_hash=text_hash,
                model=model_id,
                checkpoint=checkpoint,
                fail_closed_triggered=False,
                metadata=self._backend_metadata(),
            )
            await self._emit_event(result)
            return result

        started = time.perf_counter()
        try:
            raw_scores, win_counts = await self._call_backend(
                segments,
                checkpoint=checkpoint,
                language=lang,
            )
        except Exception as exc:
            latency_ms = int((time.perf_counter() - started) * 1000)
            result = handle_backend_failure(
                exc,
                self.policy,
                checkpoint=checkpoint,
                language=lang,
                latency_ms=latency_ms,
                text_hash=text_hash,
                raise_on_block=False,
            ).model_copy(update={"metadata": self._backend_metadata()})
            await self._emit_event(result)
            if raise_on_block and result.fail_closed_triggered:
                handle_backend_failure(
                    exc,
                    self.policy,
                    checkpoint=checkpoint,
                    language=lang,
                    latency_ms=latency_ms,
                    text_hash=text_hash,
                    raise_on_block=True,
                )
            return result

        latency_ms = int((time.perf_counter() - started) * 1000)
        para_results: list[ScreenResult] = []
        para_breakdown: list[ParagraphScore] = []
        for idx, (class_scores, n_win) in enumerate(zip(raw_scores, win_counts)):
            part = evaluate_scores(
                class_scores,
                self.policy,
                checkpoint=checkpoint,
                language=lang,
                paragraphs_checked=1,
                windows_checked=n_win,
                latency_ms=0,
                model=model_id,
                text_hash=None,
            )
            para_results.append(part)
            para_breakdown.append(
                ParagraphScore(
                    index=idx,
                    decision=part.decision,
                    class_scores=part.class_scores,
                    score=part.score,
                    triggered_categories=part.triggered_categories,
                    windows_checked=n_win,
                )
            )

        aggregated = aggregate_paragraph_results(
            para_results,
            self.policy,
            checkpoint=checkpoint,
            language=lang,
            latency_ms=latency_ms,
            model=model_id,
            text_hash=text_hash,
        ).model_copy(
            update={
                "paragraphs": para_breakdown,
                "metadata": self._backend_metadata(),
            }
        )

        await self._emit_event(aggregated)

        if aggregated.decision == Decision.BLOCK and raise_on_block:
            raise GuardrailBlockedError(aggregated, checkpoint=checkpoint)
        return aggregated

    async def screen_retrieved(
        self,
        items: Sequence[RetrievedItem],
        *,
        checkpoint: Checkpoint | str = Checkpoint.WEB_SNIPPET,
        per_paragraph: bool | None = None,
        retrieved_at: datetime | None = None,
    ) -> RetrievedScreenReport:
        """Screen retrieved items with per-paragraph isolation, provenance, and low_evidence."""
        use_paragraphs = True if per_paragraph is None else per_paragraph
        stamp = retrieved_at or datetime.now(timezone.utc)

        screened_all: list[ScreenedItem] = []
        kept: list[ScreenedItem] = []
        blocked: list[ScreenedItem] = []

        for item in items:
            result = await self.screen_text(
                item.text,
                checkpoint=checkpoint,
                per_paragraph=use_paragraphs,
                raise_on_block=False,
            )
            provenance = SourceProvenance(
                source_id=item.source_id,
                url=item.url,
                origin=item.origin,
                retrieved_at=stamp,
                verification_status=VerificationStatus.UNVERIFIED,
            )
            entry = ScreenedItem(item=item, result=result, provenance=provenance)
            screened_all.append(entry)
            if result.decision == Decision.ALLOW:
                kept.append(entry)
            else:
                blocked.append(entry)

        screened_n = len(screened_all)
        kept_n = len(kept)
        return RetrievedScreenReport(
            items=screened_all,
            kept_items=kept,
            blocked_items=blocked,
            screened_count=screened_n,
            kept_count=kept_n,
            blocked_count=len(blocked),
            low_evidence=is_low_evidence(
                screened_n,
                kept_n,
                ratio=self.policy.low_evidence_ratio,
            ),
        )

    async def health(self) -> str:
        return await self.backend.health()
