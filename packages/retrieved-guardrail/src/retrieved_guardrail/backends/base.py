"""Pluggable backend protocol for retrieved-guardrail."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

ClassScores = dict[str, float]


@runtime_checkable
class GuardrailBackend(Protocol):
    """Minimal async interface implemented by all guardrail scoring backends.

    Backends score a batch of text segments (typically isolated paragraphs) and
    return one `dict[str, float]` mapping class labels to probabilities per input.
    Threshold decisions and fail-closed enforcement live in `GuardrailPolicy`.
    """

    async def score_texts(self, texts: list[str]) -> list[ClassScores]:
        """Return one class-probability dict per input text in order."""
        ...

    async def health(self) -> str:
        """Return backend health state: e.g. 'ready', 'warming_up', 'unavailable'."""
        ...
