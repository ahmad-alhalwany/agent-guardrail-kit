"""retrieved-guardrail: Multilingual screening primitives, backends, and provenance."""

from retrieved_guardrail.backends.base import ClassScores, GuardrailBackend
from retrieved_guardrail.backends.regex_mock import RegexMockBackend
from retrieved_guardrail.errors import (
    GuardrailBlockedError,
    GuardrailConfigError,
    GuardrailError,
    GuardrailUnavailableError,
)
from retrieved_guardrail.guardrail import Guardrail, hmac_text_hash
from retrieved_guardrail.language import detect_language, has_langid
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
    ContentOrigin,
    Decision,
    ParagraphScore,
    RetrievedItem,
    RetrievedScreenReport,
    ScreenedItem,
    ScreenResult,
    SourceProvenance,
    VerificationStatus,
)

__all__ = [
    "Checkpoint",
    "ClassScores",
    "ContentOrigin",
    "Decision",
    "Guardrail",
    "GuardrailBackend",
    "GuardrailBlockedError",
    "GuardrailConfigError",
    "GuardrailError",
    "GuardrailPolicy",
    "GuardrailUnavailableError",
    "ParagraphScore",
    "RegexMockBackend",
    "RetrievedItem",
    "RetrievedScreenReport",
    "ScreenResult",
    "ScreenedItem",
    "SourceProvenance",
    "VerificationStatus",
    "aggregate_paragraph_results",
    "detect_language",
    "evaluate_scores",
    "handle_backend_failure",
    "has_langid",
    "hmac_text_hash",
    "is_low_evidence",
    "split_paragraphs",
]
