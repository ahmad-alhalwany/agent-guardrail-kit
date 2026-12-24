"""retrieved-guardrail: Phase 1a multilingual screening primitives."""

from retrieved_guardrail.errors import (
    GuardrailBlockedError,
    GuardrailConfigError,
    GuardrailError,
    GuardrailUnavailableError,
)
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
    RetrievedItem,
    ScreenedItem,
    ScreenResult,
    SourceProvenance,
    VerificationStatus,
)

__all__ = [
    "Checkpoint",
    "ContentOrigin",
    "Decision",
    "GuardrailBlockedError",
    "GuardrailConfigError",
    "GuardrailError",
    "GuardrailPolicy",
    "GuardrailUnavailableError",
    "RetrievedItem",
    "ScreenResult",
    "ScreenedItem",
    "SourceProvenance",
    "VerificationStatus",
    "aggregate_paragraph_results",
    "detect_language",
    "evaluate_scores",
    "handle_backend_failure",
    "has_langid",
    "is_low_evidence",
    "split_paragraphs",
]
