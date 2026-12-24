"""Typed exceptions for retrieved-guardrail (framework-agnostic)."""

from __future__ import annotations

from retrieved_guardrail.types import Checkpoint, ScreenResult


class GuardrailError(Exception):
    """Base error for all retrieved-guardrail failures."""


class GuardrailConfigError(GuardrailError):
    """Raised when policy, threshold, or segmentation configuration is invalid."""


class GuardrailBlockedError(GuardrailError):
    """Raised when screened content is blocked and the caller requested enforcement."""

    def __init__(
        self,
        result: ScreenResult,
        *,
        checkpoint: Checkpoint | str | None = None,
        message: str | None = None,
    ) -> None:
        self.result = result
        self.checkpoint = checkpoint or result.checkpoint
        if message is None:
            cats = ", ".join(result.triggered_categories) or "unsafe"
            score_str = f"{result.score:.4f}" if result.score is not None else "n/a"
            message = (
                f"Content blocked by guardrail at checkpoint={self.checkpoint} "
                f"(categories={cats}, score={score_str})"
            )
        super().__init__(message)


class GuardrailUnavailableError(GuardrailError):
    """Raised under fail-closed policy when the screening backend fails or times out."""

    def __init__(
        self,
        message: str = "Guardrail backend unavailable (fail-closed)",
        *,
        checkpoint: Checkpoint | str | None = None,
        cause: Exception | None = None,
        result: ScreenResult | None = None,
    ) -> None:
        self.checkpoint = checkpoint
        self.cause = cause
        self.result = result
        super().__init__(message)
