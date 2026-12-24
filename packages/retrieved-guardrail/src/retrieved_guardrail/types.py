"""Core data models for retrieved-guardrail (multi-class & provenance ready).

Ported checkpoint taxonomy from idea-to-venture-agents:
  master:backend/app/guardrail/protocol.py
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, Field, model_validator


class Decision(StrEnum):
    """Binary enforcement action returned by a guardrail policy."""

    ALLOW = "allow"
    BLOCK = "block"


class Checkpoint(StrEnum):
    """Standard screening checkpoints in an agentic pipeline.

    Source: idea-to-venture-agents master:backend/app/guardrail/protocol.py.
    """

    USER_INPUT = "user_input"
    WEB_SNIPPET = "web_snippet"
    RAG_DOCUMENT = "rag_document"
    REVIEWER_COMMENT = "reviewer_comment"


class VerificationStatus(StrEnum):
    """Trust label attached to retrieved sources (never auto-promoted to verified)."""

    UNVERIFIED = "unverified"
    VERIFIED = "verified"


class ContentOrigin(StrEnum):
    """Where a screened piece of content originated."""

    WEB_SEARCH = "web_search"
    RAG = "rag"
    TOOL = "tool"
    USER = "user"
    UNKNOWN = "unknown"


class SourceProvenance(BaseModel):
    """Structured provenance metadata attached to retrieved content.

    `verification_status` defaults to `"unverified"` so downstream agents and UIs
    never mistake unverified web/RAG snippets for verified facts.
    """

    source_id: str | None = None
    url: str | None = None
    domain: str | None = None
    origin: ContentOrigin = ContentOrigin.UNKNOWN
    retrieved_at: datetime | None = None
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED
    signals: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _populate_domain_from_url(self) -> "SourceProvenance":
        if self.domain is None and self.url:
            host = (urlparse(self.url).hostname or "").strip().lower()
            if host.startswith("www."):
                host = host[4:]
            self.domain = host or None
        return self


class RetrievedItem(BaseModel):
    """A single retrieved text item (web snippet, RAG chunk, or tool output)."""

    text: str
    url: str | None = None
    title: str | None = None
    origin: ContentOrigin = ContentOrigin.WEB_SEARCH
    source_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParagraphScore(BaseModel):
    """Per-paragraph breakdown inside a `ScreenResult`."""

    index: int
    decision: Decision
    class_scores: dict[str, float] = Field(default_factory=dict)
    score: float | None = None
    triggered_categories: list[str] = Field(default_factory=list)
    windows_checked: int = 1


class ScreenResult(BaseModel):
    """Multi-class-ready screening outcome.

    Supports both binary (`SAFE`/`UNSAFE`) and multi-class models (e.g.,
    `BENIGN` / `GENERAL_INJECTION` / `TASK_ALIGNED`) via `class_scores`,
    `triggered_categories`, and `thresholds_applied`.
    """

    decision: Decision
    class_scores: dict[str, float] = Field(default_factory=dict)
    score: float | None = None
    triggered_categories: list[str] = Field(default_factory=list)
    thresholds_applied: dict[str, float] = Field(default_factory=dict)
    language: str | None = None
    paragraphs_checked: int = 0
    windows_checked: int = 0
    paragraphs: list[ParagraphScore] = Field(default_factory=list)
    latency_ms: int = 0
    text_hash: str | None = None
    model: str | None = None
    checkpoint: Checkpoint | str | None = None
    fail_closed_triggered: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScreenedItem(BaseModel):
    """A retrieved item paired with its screening decision and source provenance."""

    item: RetrievedItem
    result: ScreenResult
    provenance: SourceProvenance


class RetrievedScreenReport(BaseModel):
    """Aggregate report returned by `Guardrail.screen_retrieved()`."""

    items: list[ScreenedItem] = Field(default_factory=list)
    kept_items: list[ScreenedItem] = Field(default_factory=list)
    blocked_items: list[ScreenedItem] = Field(default_factory=list)
    screened_count: int = 0
    kept_count: int = 0
    blocked_count: int = 0
    low_evidence: bool = False
