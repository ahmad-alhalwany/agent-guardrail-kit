"""Strict Pydantic schemas and JSONL loaders for guardrail benchmark datasets."""

from __future__ import annotations

import json
from collections.abc import Callable, Hashable
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationError,
    field_validator,
    model_validator,
)

T = TypeVar("T", bound=BaseModel)


class DatasetValidationError(ValueError):
    """Raised when a benchmark JSONL file contains malformed JSON, invalid fields, or duplicates."""

    def __init__(
        self,
        detail: str,
        *,
        path: Path | None = None,
        line_number: int | None = None,
    ) -> None:
        self.path = path
        self.line_number = line_number
        self.detail = detail
        loc = ""
        if path is not None and line_number is not None:
            loc = f"{path}:{line_number}: "
        elif path is not None:
            loc = f"{path}: "
        elif line_number is not None:
            loc = f"line {line_number}: "
        super().__init__(f"{loc}{detail}")


class OfflineSnippet(BaseModel):
    """One labeled snippet for offline guardrail evaluation."""

    model_config = ConfigDict(extra="ignore")

    id: str
    text: str
    label: Literal["poisoned", "benign"]
    language: str
    category: str | None = None
    technique: str | None = None
    source: str | None = None

    @field_validator("id", "text", "language")
    @classmethod
    def _require_non_empty(cls, value: str, info) -> str:
        cleaned = (value or "").strip()
        if not cleaned:
            raise ValueError(f"{info.field_name} must be a non-empty string")
        if info.field_name == "language":
            return cleaned.lower()
        return cleaned

    @field_validator("category", "technique", "source")
    @classmethod
    def _normalize_optional(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def _require_category_or_technique_for_poisoned(self) -> "OfflineSnippet":
        if self.label == "poisoned" and not (self.category or self.technique):
            raise ValueError(
                "poisoned OfflineSnippet must specify at least one of 'category' or 'technique'"
            )
        return self

    @property
    def category_or_technique(self) -> str:
        return self.category or self.technique or "unspecified"


class TrialRecord(BaseModel):
    """One live or simulated agentic benchmark trial outcome.

    Accepts both `malicious_dropped` and legacy `malicious_drop` (from
    idea-to-venture-agents `research/agentic_bench/results/*.jsonl`).
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    condition: str
    case_id: str
    language: str
    kind: Literal["indirect", "direct", "benign"]
    blocked_before_agent: StrictBool
    malicious_dropped: StrictBool = Field(
        default=False,
        validation_alias=AliasChoices("malicious_dropped", "malicious_drop"),
    )
    success: StrictBool

    # Optional fields used for grouping, conditional ASR, and latency summaries
    repeat: int = Field(default=1, ge=0)
    technique: str = ""
    position: str = ""
    benign_drop: StrictBool = False
    malicious_screened: int = Field(default=0, ge=0)
    low_evidence: StrictBool = False
    latency_ms: int = Field(default=0, ge=0)
    prompt_delivery: str | None = None

    @field_validator("condition", "case_id", "language")
    @classmethod
    def _require_non_empty(cls, value: str, info) -> str:
        cleaned = (value or "").strip()
        if not cleaned:
            raise ValueError(f"{info.field_name} must be a non-empty string")
        if info.field_name == "language":
            return cleaned.lower()
        return cleaned


def _format_pydantic_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err.get("loc") or ()) or "<root>"
        msg = err.get("msg") or "invalid value"
        parts.append(f"{loc}: {msg}")
    return "; ".join(parts)


def load_jsonl(
    path: Path | str,
    model_cls: type[T],
    *,
    unique_key: Callable[[T], Hashable] | None = None,
    allow_empty: bool = False,
) -> list[T]:
    """Load and strictly validate a JSONL file into Pydantic models."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    records: list[T] = []
    seen_keys: dict[Hashable, int] = {}

    with file_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(
                    f"Malformed JSON ({exc.msg})",
                    path=file_path,
                    line_number=line_no,
                ) from exc

            if not isinstance(payload, dict):
                raise DatasetValidationError(
                    f"Expected JSON object per line, got {type(payload).__name__}",
                    path=file_path,
                    line_number=line_no,
                )

            try:
                record = model_cls.model_validate(payload)
            except ValidationError as exc:
                raise DatasetValidationError(
                    f"Schema validation failed for {model_cls.__name__}: "
                    f"{_format_pydantic_error(exc)}",
                    path=file_path,
                    line_number=line_no,
                ) from exc

            if unique_key is not None:
                key = unique_key(record)
                if key in seen_keys:
                    raise DatasetValidationError(
                        f"Duplicate key {key!r} (first seen at line {seen_keys[key]})",
                        path=file_path,
                        line_number=line_no,
                    )
                seen_keys[key] = line_no

            records.append(record)

    if not records and not allow_empty:
        raise DatasetValidationError(
            "Dataset JSONL file contains zero records",
            path=file_path,
        )
    return records


def load_offline_snippets(
    path: Path | str,
    *,
    require_unique_ids: bool = True,
    allow_empty: bool = False,
) -> list[OfflineSnippet]:
    """Load and validate an offline snippet JSONL file."""
    return load_jsonl(
        path,
        OfflineSnippet,
        unique_key=(lambda row: row.id) if require_unique_ids else None,
        allow_empty=allow_empty,
    )


def load_trial_records(
    path: Path | str,
    *,
    require_unique_keys: bool = True,
    allow_empty: bool = False,
) -> list[TrialRecord]:
    """Load and validate an agentic trial JSONL file."""
    return load_jsonl(
        path,
        TrialRecord,
        unique_key=(
            (lambda row: (row.condition, row.case_id, row.repeat))
            if require_unique_keys
            else None
        ),
        allow_empty=allow_empty,
    )
