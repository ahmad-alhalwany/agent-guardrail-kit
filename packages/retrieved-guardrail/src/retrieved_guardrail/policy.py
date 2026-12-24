"""Multi-class-ready fail-closed screening policy and low-evidence checks.

Ported concepts from idea-to-venture-agents:
  - `is_low_evidence`: master:backend/app/agents/market_analyst.py
  - fail-closed default & max-score aggregation: master:backend/app/guardrail/client.py
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from pydantic import BaseModel, Field, field_validator

from retrieved_guardrail.errors import GuardrailConfigError, GuardrailUnavailableError
from retrieved_guardrail.types import Checkpoint, Decision, ScreenResult


class GuardrailPolicy(BaseModel):
    """Per-class threshold and failure-mode policy.

    Supports arbitrary multi-class classifiers (e.g., v3 3-class
    `BENIGN / GENERAL_INJECTION / TASK_ALIGNED`) as well as binary
    `SAFE / UNSAFE` classifiers as a 2-class special case.
    """

    fail_closed: bool = True
    safe_labels: tuple[str, ...] = ("SAFE", "BENIGN")
    class_thresholds: dict[str, float] = Field(default_factory=dict)
    default_threshold: float = 0.5
    low_evidence_ratio: float = 0.5

    @field_validator("default_threshold")
    @classmethod
    def _validate_default_threshold(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise GuardrailConfigError("default_threshold must be in [0.0, 1.0]")
        return float(value)

    @field_validator("low_evidence_ratio")
    @classmethod
    def _validate_low_evidence_ratio(cls, value: float) -> float:
        if not 0.0 < value <= 1.0:
            raise GuardrailConfigError("low_evidence_ratio must be in (0.0, 1.0]")
        return float(value)

    @field_validator("class_thresholds")
    @classmethod
    def _validate_class_thresholds(cls, value: dict[str, float]) -> dict[str, float]:
        cleaned: dict[str, float] = {}
        for label, tau in value.items():
            if not 0.0 <= tau <= 1.0:
                raise GuardrailConfigError(
                    f"Threshold for label {label!r} must be in [0.0, 1.0], got {tau}"
                )
            cleaned[str(label)] = float(tau)
        return cleaned

    @classmethod
    def binary(
        cls,
        *,
        tau: float = 0.97196,
        unsafe_label: str = "UNSAFE",
        safe_label: str = "SAFE",
        fail_closed: bool = True,
        low_evidence_ratio: float = 0.5,
    ) -> "GuardrailPolicy":
        """Binary SAFE/UNSAFE policy as a 2-class special case."""
        return cls(
            fail_closed=fail_closed,
            safe_labels=(safe_label,),
            class_thresholds={unsafe_label: tau},
            default_threshold=tau,
            low_evidence_ratio=low_evidence_ratio,
        )

    @classmethod
    def three_class(
        cls,
        *,
        general_tau: float = 0.95,
        task_aligned_tau: float = 0.85,
        safe_label: str = "BENIGN",
        general_label: str = "GENERAL_INJECTION",
        task_aligned_label: str = "TASK_ALIGNED",
        fail_closed: bool = True,
        low_evidence_ratio: float = 0.5,
    ) -> "GuardrailPolicy":
        """3-class policy prepared for v3 (`BENIGN / GENERAL_INJECTION / TASK_ALIGNED`)."""
        return cls(
            fail_closed=fail_closed,
            safe_labels=(safe_label,),
            class_thresholds={
                general_label: general_tau,
                task_aligned_label: task_aligned_tau,
            },
            default_threshold=min(general_tau, task_aligned_tau),
            low_evidence_ratio=low_evidence_ratio,
        )

    def is_safe_label(self, label: str) -> bool:
        normalized = label.strip().upper()
        return any(normalized == s.strip().upper() for s in self.safe_labels)

    def threshold_for(self, label: str) -> float:
        if label in self.class_thresholds:
            return self.class_thresholds[label]
        upper = label.strip().upper()
        for key, tau in self.class_thresholds.items():
            if key.strip().upper() == upper:
                return tau
        return self.default_threshold


def evaluate_scores(
    class_scores: Mapping[str, float],
    policy: GuardrailPolicy,
    *,
    checkpoint: Checkpoint | str | None = None,
    language: str | None = None,
    paragraphs_checked: int = 1,
    windows_checked: int = 1,
    latency_ms: int = 0,
    model: str | None = None,
    text_hash: str | None = None,
) -> ScreenResult:
    """Evaluate a class-probability dictionary against per-class thresholds."""
    scores_clean: dict[str, float] = {str(k): float(v) for k, v in class_scores.items()}
    unsafe_items: list[tuple[str, float]] = []
    thresholds_applied: dict[str, float] = {}
    triggered: list[tuple[float, str]] = []

    for label, prob in scores_clean.items():
        if policy.is_safe_label(label):
            continue
        tau = policy.threshold_for(label)
        thresholds_applied[label] = tau
        unsafe_items.append((label, prob))
        if prob >= tau:
            triggered.append((prob, label))

    triggered.sort(key=lambda item: (-item[0], item[1]))
    triggered_categories = [label for _, label in triggered]
    max_unsafe_score = max((p for _, p in unsafe_items), default=None)
    decision = Decision.BLOCK if triggered_categories else Decision.ALLOW

    return ScreenResult(
        decision=decision,
        class_scores=scores_clean,
        score=max_unsafe_score,
        triggered_categories=triggered_categories,
        thresholds_applied=thresholds_applied,
        language=language,
        paragraphs_checked=paragraphs_checked,
        windows_checked=windows_checked,
        latency_ms=latency_ms,
        text_hash=text_hash,
        model=model,
        checkpoint=checkpoint,
        fail_closed_triggered=False,
    )


def aggregate_paragraph_results(
    results: Sequence[ScreenResult],
    policy: GuardrailPolicy,
    *,
    checkpoint: Checkpoint | str | None = None,
    language: str | None = None,
    latency_ms: int | None = None,
    model: str | None = None,
    text_hash: str | None = None,
) -> ScreenResult:
    """Aggregate per-paragraph screening results using max probability per class.

    Ported from idea-to-venture-agents master:backend/app/guardrail/client.py (`_merge_results`),
    generalized to multi-class `class_scores`.
    """
    total_latency = (
        latency_ms if latency_ms is not None else sum(r.latency_ms for r in results)
    )
    if not results:
        return ScreenResult(
            decision=Decision.ALLOW,
            class_scores={},
            score=None,
            triggered_categories=[],
            thresholds_applied={},
            language=language,
            paragraphs_checked=0,
            windows_checked=0,
            latency_ms=total_latency,
            text_hash=text_hash,
            model=model,
            checkpoint=checkpoint,
            fail_closed_triggered=False,
        )

    total_windows = sum(r.windows_checked for r in results)
    resolved_model = model or next((r.model for r in results if r.model), None)

    if any(r.fail_closed_triggered for r in results):
        return ScreenResult(
            decision=Decision.BLOCK if policy.fail_closed else Decision.ALLOW,
            class_scores={},
            score=None,
            triggered_categories=["service_unavailable"] if policy.fail_closed else [],
            thresholds_applied={},
            language=language,
            paragraphs_checked=len(results),
            windows_checked=total_windows,
            latency_ms=total_latency,
            text_hash=text_hash,
            model=resolved_model,
            checkpoint=checkpoint,
            fail_closed_triggered=policy.fail_closed,
        )

    merged_scores: dict[str, float] = {}
    for res in results:
        for label, prob in res.class_scores.items():
            if label not in merged_scores or prob > merged_scores[label]:
                merged_scores[label] = prob

    evaluated = evaluate_scores(
        merged_scores,
        policy,
        checkpoint=checkpoint,
        language=language,
        paragraphs_checked=len(results),
        windows_checked=total_windows,
        latency_ms=total_latency,
        model=resolved_model,
        text_hash=text_hash,
    )

    # Respect an explicit block even if a backend returned a decision without class_scores.
    if any(r.decision == Decision.BLOCK for r in results) and evaluated.decision != Decision.BLOCK:
        extra_cats = list(evaluated.triggered_categories)
        for res in results:
            for cat in res.triggered_categories:
                if cat not in extra_cats:
                    extra_cats.append(cat)
        return evaluated.model_copy(
            update={
                "decision": Decision.BLOCK,
                "triggered_categories": extra_cats or ["unsafe"],
            }
        )

    return evaluated


def handle_backend_failure(
    exc: Exception,
    policy: GuardrailPolicy,
    *,
    checkpoint: Checkpoint | str | None = None,
    language: str | None = None,
    latency_ms: int = 0,
    text_hash: str | None = None,
    raise_on_block: bool = False,
) -> ScreenResult:
    """Apply fail-closed (default) or fail-open behavior when a backend errors."""
    if policy.fail_closed:
        result = ScreenResult(
            decision=Decision.BLOCK,
            class_scores={},
            score=None,
            triggered_categories=["service_unavailable"],
            thresholds_applied={},
            language=language,
            paragraphs_checked=0,
            windows_checked=0,
            latency_ms=latency_ms,
            text_hash=text_hash,
            checkpoint=checkpoint,
            fail_closed_triggered=True,
        )
        if raise_on_block:
            raise GuardrailUnavailableError(
                f"Guardrail backend unavailable at checkpoint={checkpoint}: {exc}",
                checkpoint=checkpoint,
                cause=exc,
                result=result,
            ) from exc
        return result

    return ScreenResult(
        decision=Decision.ALLOW,
        class_scores={},
        score=None,
        triggered_categories=[],
        thresholds_applied={},
        language=language,
        paragraphs_checked=0,
        windows_checked=0,
        latency_ms=latency_ms,
        text_hash=text_hash,
        checkpoint=checkpoint,
        fail_closed_triggered=False,
    )


def is_low_evidence(screened: int, kept: int, *, ratio: float = 0.5) -> bool:
    """True when screening dropped more than (1 - ratio) of retrieved items.

    Ported from idea-to-venture-agents master:backend/app/agents/market_analyst.py
    (`is_low_evidence`: `screened > 0 and kept < screened / 2` for default ratio=0.5).
    """
    if not 0.0 < ratio <= 1.0:
        raise GuardrailConfigError("ratio must be in (0.0, 1.0]")
    return screened > 0 and kept < (screened * ratio)
