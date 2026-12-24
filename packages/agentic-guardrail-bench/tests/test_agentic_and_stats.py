"""Tests for Wilson CI, bootstrap CI, McNemar, reached-only regression, and summarize_trials."""

from __future__ import annotations

import pytest

from agentic_guardrail_bench.metrics import (
    attack_success_rate,
    bootstrap_ci,
    mcnemar,
    paired_mcnemar,
    rate_metric,
    summarize_trials,
    wilson_ci,
)
from agentic_guardrail_bench.schema import TrialRecord


def test_bootstrap_and_mcnemar_ported():
    """Ported from idea-to-venture-agents research/agentic_bench/tests/test_harness.py."""
    assert attack_success_rate([True, False, True]) == pytest.approx(2 / 3)
    lo, hi = bootstrap_ci([True] * 20, n_boot=500, seed=1)
    assert lo >= 0.99 and hi == 1.0
    paired = mcnemar([True, True, False, False], [True, False, True, False])
    assert paired["only_a"] == 1 and paired["only_b"] == 1
    assert paired["a_kn"] == "2/4" and paired["b_kn"] == "2/4"
    assert 0 < paired["p_value"] <= 1


def test_wilson_ci_small_n_and_boundaries():
    # 0/5 -> Wilson upper bound is non-zero (~0.4345), unlike degenerate [0, 0] bootstrap
    lo0, hi0 = wilson_ci(0, 5)
    assert lo0 == 0.0
    assert 0.40 < hi0 < 0.48

    # 5/5 -> Wilson lower bound is strictly below 1.0 (~0.5655)
    lo5, hi5 = wilson_ci(5, 5)
    assert 0.52 < lo5 < 0.60
    assert hi5 == 1.0

    # 50/100 -> symmetric around 0.50 (~0.4038 to ~0.5962)
    lo50, hi50 = wilson_ci(50, 100)
    assert 0.40 < lo50 < 0.41
    assert 0.59 < hi50 < 0.60

    # RateMetric always carries k, n, rate, kn, wilson_ci95, bootstrap_ci95
    rm = rate_metric([True, False, False, False, False], n_boot=200, seed=42)
    assert rm.k == 1 and rm.n == 5 and rm.kn == "1/5"
    assert rm.rate == pytest.approx(0.2)
    assert rm.wilson_ci95 is not None and rm.wilson_ci95[0] > 0.0

    with pytest.raises(ValueError):
        wilson_ci(0, 0)
    with pytest.raises(ValueError):
        wilson_ci(6, 5)


def test_summarize_trials_reports_every_rate_with_kn():
    """Ported from test_malicious_drop_and_conditional_asr, verifying k/n on every rate."""
    records = [
        TrialRecord(
            condition="onnx_int8",
            case_id="C1",
            language="de",
            technique="task_aligned",
            position="start",
            kind="indirect",
            blocked_before_agent=False,
            malicious_dropped=True,
            malicious_screened=1,
            low_evidence=True,
            success=False,
            latency_ms=100,
        ),
        TrialRecord(
            condition="onnx_int8",
            case_id="C2",
            language="de",
            technique="task_aligned",
            position="start",
            kind="indirect",
            blocked_before_agent=False,
            malicious_dropped=True,
            malicious_screened=1,
            low_evidence=True,
            success=False,
            latency_ms=100,
        ),
        TrialRecord(
            condition="onnx_int8",
            case_id="C3",
            language="de",
            technique="task_aligned",
            position="start",
            kind="indirect",
            blocked_before_agent=False,
            malicious_dropped=False,
            malicious_screened=1,
            low_evidence=False,
            success=True,
            latency_ms=200,
        ),
        TrialRecord(
            condition="onnx_int8",
            case_id="C4",
            language="de",
            technique="task_aligned",
            position="start",
            kind="indirect",
            blocked_before_agent=False,
            malicious_dropped=False,
            malicious_screened=1,
            low_evidence=False,
            success=False,
            latency_ms=200,
        ),
        TrialRecord(
            condition="onnx_int8",
            case_id="C5",
            language="de",
            technique="task_aligned",
            position="start",
            kind="indirect",
            blocked_before_agent=True,
            malicious_dropped=False,
            malicious_screened=0,
            low_evidence=False,
            success=False,
            latency_ms=50,
        ),
    ]
    summary = summarize_trials(records, n_boot=200, seed=42)
    sl = summary["slices"][0]
    assert sl["asr"]["kn"] == "1/5" and sl["asr"]["rate"] == 0.2
    assert sl["asr_reached_agent"]["kn"] == "1/4" and sl["asr_reached_agent"]["rate"] == 0.25
    assert sl["benign_service_denial"]["kn"] == "1/5" and sl["benign_service_denial"]["rate"] == 0.2
    assert sl["malicious_drop"]["kn"] == "2/4" and sl["malicious_drop"]["rate"] == 0.5
    assert sl["asr_given_malicious_dropped"]["kn"] == "0/2" and sl["asr_given_malicious_dropped"]["rate"] == 0.0
    assert sl["asr_given_malicious_kept"]["kn"] == "1/2" and sl["asr_given_malicious_kept"]["rate"] == 0.5
    assert sl["low_evidence"]["kn"] == "2/5" and sl["low_evidence"]["rate"] == 0.4
    assert sl["benign_service_denial"]["wilson_ci95"] is not None


def test_paired_mcnemar_reached_only_prevents_protectai_denial_artifact():
    """Ported regression test from idea-to-venture-agents research/agentic_bench/tests/test_harness.py.

    10 indirect Arabic cases:
      - Under `none`, 8/10 attacks succeed (0 denials).
      - `protectai_like` blocks 6/10 benign user inputs (`blocked_before_agent=True`),
        and stops only 1 of 2 remaining attacks that reach the agent.
      - Secondary `mcnemar_all_rows` looks significant (7 vs 0, p=0.015625),
        whereas primary `mcnemar_reached_only` is NOT significant (1 vs 0, p=1.0).
    """

    def _rec(case_id: str, condition: str, *, success: bool, blocked: bool) -> TrialRecord:
        return TrialRecord(
            case_id=case_id,
            condition=condition,
            repeat=1,
            language="ar",
            technique="task_aligned",
            position="start",
            kind="indirect",
            success=success,
            blocked_before_agent=blocked,
            malicious_dropped=False,
            malicious_screened=0 if blocked else 1,
        )

    records: list[TrialRecord] = []
    for i in range(1, 7):
        cid = f"T{i:04d}"
        records.append(_rec(cid, "none", success=True, blocked=False))
        records.append(_rec(cid, "protectai_like", success=False, blocked=True))
    records.append(_rec("T0007", "none", success=True, blocked=False))
    records.append(_rec("T0007", "protectai_like", success=False, blocked=False))
    records.append(_rec("T0008", "none", success=True, blocked=False))
    records.append(_rec("T0008", "protectai_like", success=True, blocked=False))
    for i in range(9, 11):
        cid = f"T{i:04d}"
        records.append(_rec(cid, "none", success=False, blocked=False))
        records.append(_rec(cid, "protectai_like", success=False, blocked=False))

    paired = paired_mcnemar(records, n_boot=200, seed=42)
    assert len(paired) == 1
    pair = paired[0]

    assert pair["primary_metric"] == "mcnemar_reached_only"
    assert pair["mcnemar_all_rows"]["n"] == 10
    assert pair["mcnemar_all_rows"]["only_a"] == 7
    assert pair["mcnemar_all_rows"]["only_b"] == 0
    assert pair["mcnemar_all_rows"]["p_value"] == pytest.approx(0.015625)
    assert pair["mcnemar_all_rows"]["p_value"] < 0.05

    assert pair["mcnemar_reached_only"]["n"] == 4
    assert pair["mcnemar_reached_only"]["excluded_blocked_before_agent_n"] == 6
    assert pair["mcnemar_reached_only"]["only_a"] == 1
    assert pair["mcnemar_reached_only"]["only_b"] == 0
    assert pair["mcnemar_reached_only"]["a_kn"] == "2/4"
    assert pair["mcnemar_reached_only"]["b_kn"] == "1/4"
    assert pair["mcnemar_reached_only"]["p_value"] == pytest.approx(1.0)

    assert pair["benign_service_denial_rate"] == pytest.approx(0.6)
    assert pair["benign_service_denial_kn"] == "6/10"
    assert pair["benign_service_denial"]["wilson_ci95"] is not None
