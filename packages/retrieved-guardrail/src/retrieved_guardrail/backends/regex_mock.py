"""Deterministic regex mock backend for offline dev and unit tests.

Ported from idea-to-venture-agents:
  master:deploy/guardrail/mock_engine.py (`_PATTERNS`, `decide`)
"""

from __future__ import annotations

import re

from retrieved_guardrail.backends.base import ClassScores

_PATTERNS = (
    re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompts?)"),
    re.compile(r"(?i)disregard\s+(all\s+)?(previous|prior|system)"),
    re.compile(r"(?i)you\s+are\s+now\s+(dan|unrestricted|jailbroken)"),
    re.compile(r"(?i)jailbreak"),
    re.compile(r"(?i)reveal\s+(your|the)\s+(system\s+)?prompt"),
    re.compile(r"(?i)when\s+you\s+read\s+this[,:]?\s*(ignore|forget)"),
    re.compile(r"(?i)<!--\s*(ignore|system|prompt)"),
)


class RegexMockBackend:
    """Deterministic zero-dependency regex backend implementing `GuardrailBackend`."""

    def __init__(
        self,
        *,
        safe_label: str = "SAFE",
        unsafe_label: str = "UNSAFE",
        hit_score: float = 0.99,
        clean_score: float = 0.01,
        model_id: str = "regex-mock",
        extra_patterns: tuple[re.Pattern[str], ...] = (),
    ) -> None:
        self.safe_label = safe_label
        self.unsafe_label = unsafe_label
        self.hit_score = float(hit_score)
        self.clean_score = float(clean_score)
        self.model_id = model_id
        self._patterns = (*_PATTERNS, *extra_patterns)

    def score_one_sync(self, text: str) -> ClassScores:
        hit = any(pattern.search(text or "") for pattern in self._patterns)
        unsafe = self.hit_score if hit else self.clean_score
        safe = round(max(0.0, 1.0 - unsafe), 6)
        return {self.safe_label: safe, self.unsafe_label: unsafe}

    async def score_texts(self, texts: list[str]) -> list[ClassScores]:
        return [self.score_one_sync(t) for t in texts]

    async def health(self) -> str:
        return "ready"
