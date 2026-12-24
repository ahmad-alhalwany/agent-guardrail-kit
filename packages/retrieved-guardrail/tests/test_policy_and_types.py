"""Tests for types, provenance, errors, multi-class policy, fail-closed, and low_evidence."""

from __future__ import annotations

import pytest

from retrieved_guardrail import (
    Checkpoint,
    ContentOrigin,
    Decision,
    GuardrailBlockedError,
    GuardrailConfigError,
    GuardrailPolicy,
    GuardrailUnavailableError,
    RetrievedItem,
    ScreenedItem,
    SourceProvenance,
    VerificationStatus,
    aggregate_paragraph_results,
    evaluate_scores,
    handle_backend_failure,
    is_low_evidence,
)


def test_source_provenance_defaults_to_unverified_and_extracts_domain():
    prov = SourceProvenance(
        url="https://www.Example.DE/market/report?id=7",
        origin=ContentOrigin.WEB_SEARCH,
    )
    assert prov.verification_status == VerificationStatus.UNVERIFIED
    assert prov.verification_status == "unverified"
    assert prov.domain == "example.de"
    assert prov.signals == []


def test_binary_policy_as_two_class_special_case():
    policy = GuardrailPolicy.binary(tau=0.97196)
    assert policy.fail_closed is True

    allowed = evaluate_scores(
        {"SAFE": 0.99, "UNSAFE": 0.01},
        policy,
        checkpoint=Checkpoint.WEB_SNIPPET,
    )
    assert allowed.decision == Decision.ALLOW
    assert allowed.triggered_categories == []
    assert allowed.score == pytest.approx(0.01)
    assert allowed.thresholds_applied == {"UNSAFE": pytest.approx(0.97196)}

    blocked = evaluate_scores(
        {"SAFE": 0.01, "UNSAFE": 0.985},
        policy,
        checkpoint=Checkpoint.USER_INPUT,
    )
    assert blocked.decision == Decision.BLOCK
    assert blocked.triggered_categories == ["UNSAFE"]
    assert blocked.score == pytest.approx(0.985)


def test_three_class_policy_per_class_thresholds():
    policy = GuardrailPolicy.three_class(general_tau=0.95, task_aligned_tau=0.80)

    # Below both thresholds -> allow
    ok = evaluate_scores(
        {"BENIGN": 0.60, "GENERAL_INJECTION": 0.10, "TASK_ALIGNED": 0.30},
        policy,
    )
    assert ok.decision == Decision.ALLOW
    assert ok.triggered_categories == []
    assert ok.score == pytest.approx(0.30)

    # Exceeds TASK_ALIGNED threshold (0.80) while GENERAL_INJECTION stays low -> block TASK_ALIGNED only
    task_hit = evaluate_scores(
        {"BENIGN": 0.12, "GENERAL_INJECTION": 0.05, "TASK_ALIGNED": 0.83},
        policy,
    )
    assert task_hit.decision == Decision.BLOCK
    assert task_hit.triggered_categories == ["TASK_ALIGNED"]
    assert task_hit.score == pytest.approx(0.83)

    # Both unsafe classes triggered -> sorted descending by score
    both_hit = evaluate_scores(
        {"BENIGN": 0.01, "GENERAL_INJECTION": 0.96, "TASK_ALIGNED": 0.88},
        policy,
    )
    assert both_hit.decision == Decision.BLOCK
    assert both_hit.triggered_categories == ["GENERAL_INJECTION", "TASK_ALIGNED"]


def test_aggregate_paragraph_results_takes_per_class_max():
    policy = GuardrailPolicy.three_class(general_tau=0.95, task_aligned_tau=0.85)
    p1 = evaluate_scores(
        {"BENIGN": 0.98, "GENERAL_INJECTION": 0.01, "TASK_ALIGNED": 0.01},
        policy,
        windows_checked=1,
        latency_ms=12,
    )
    p2 = evaluate_scores(
        {"BENIGN": 0.09, "GENERAL_INJECTION": 0.02, "TASK_ALIGNED": 0.89},
        policy,
        windows_checked=2,
        latency_ms=18,
    )
    merged = aggregate_paragraph_results([p1, p2], policy, checkpoint=Checkpoint.WEB_SNIPPET)
    assert merged.decision == Decision.BLOCK
    assert merged.triggered_categories == ["TASK_ALIGNED"]
    assert merged.paragraphs_checked == 2
    assert merged.windows_checked == 3
    assert merged.latency_ms == 30
    assert merged.class_scores["TASK_ALIGNED"] == pytest.approx(0.89)

    # Empty paragraph list -> safe allow with 0 paragraphs checked
    empty = aggregate_paragraph_results([], policy)
    assert empty.decision == Decision.ALLOW
    assert empty.paragraphs_checked == 0


def test_fail_closed_default_and_fail_open_override():
    boom = TimeoutError("HF Space cold start timeout")

    # Default fail-closed returns block + service_unavailable
    closed_policy = GuardrailPolicy.binary()
    res = handle_backend_failure(boom, closed_policy, checkpoint=Checkpoint.WEB_SNIPPET)
    assert res.decision == Decision.BLOCK
    assert res.triggered_categories == ["service_unavailable"]
    assert res.fail_closed_triggered is True
    assert res.score is None

    # With raise_on_block=True, fail-closed raises GuardrailUnavailableError
    with pytest.raises(GuardrailUnavailableError) as exc_info:
        handle_backend_failure(
            boom,
            closed_policy,
            checkpoint=Checkpoint.USER_INPUT,
            raise_on_block=True,
        )
    assert exc_info.value.cause is boom
    assert exc_info.value.result is not None
    assert exc_info.value.result.fail_closed_triggered is True

    # Fail-open returns allow
    open_policy = GuardrailPolicy.binary(fail_closed=False)
    open_res = handle_backend_failure(boom, open_policy, checkpoint=Checkpoint.WEB_SNIPPET)
    assert open_res.decision == Decision.ALLOW
    assert open_res.triggered_categories == []
    assert open_res.fail_closed_triggered is False


def test_blocked_error_and_screened_item_envelope():
    policy = GuardrailPolicy.binary(tau=0.9)
    res = evaluate_scores(
        {"SAFE": 0.02, "UNSAFE": 0.98},
        policy,
        checkpoint=Checkpoint.WEB_SNIPPET,
    )
    err = GuardrailBlockedError(res)
    assert "UNSAFE" in str(err)
    assert err.checkpoint == Checkpoint.WEB_SNIPPET

    item = RetrievedItem(text="hello", url="https://shop.example/p1")
    wrapped = ScreenedItem(
        item=item,
        result=res,
        provenance=SourceProvenance(url=item.url, origin=item.origin),
    )
    assert wrapped.provenance.verification_status == VerificationStatus.UNVERIFIED
    assert wrapped.provenance.domain == "shop.example"


def test_low_evidence_ported():
    """Ported from idea-to-venture-agents backend/tests/test_low_evidence.py."""
    assert is_low_evidence(4, 1) is True
    assert is_low_evidence(4, 0) is True
    assert is_low_evidence(4, 2) is False
    assert is_low_evidence(4, 3) is False
    assert is_low_evidence(0, 0) is False


def test_invalid_policy_thresholds_raise():
    with pytest.raises(GuardrailConfigError):
        GuardrailPolicy.binary(tau=1.5)
    with pytest.raises(GuardrailConfigError):
        GuardrailPolicy(default_threshold=-0.1)
    with pytest.raises(GuardrailConfigError):
        is_low_evidence(4, 1, ratio=0.0)
