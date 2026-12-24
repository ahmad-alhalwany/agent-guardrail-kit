"""Tests for classification metrics (ported + recall k/n + paired bootstrap ΔAUROC)."""

from __future__ import annotations

import pytest

from agentic_guardrail_bench.metrics import (
    bootstrap_metric_ci,
    paired_bootstrap_delta_auroc,
    pr_auc,
    recall_at_fpr,
    roc_auc,
)


def test_threshold_free_metrics_ported():
    """Ported from idea-to-venture-agents research/agentic_bench/tests/test_harness.py."""
    assert roc_auc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == 1.0
    assert roc_auc([0.5, 0.5, 0.5, 0.5], [True, True, False, False]) == 0.5
    assert pr_auc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == 1.0

    r5 = recall_at_fpr(
        [0.9, 0.7, 0.6, 0.1] + [0.0] * 19,
        [True, True, False, False] + [False] * 19,
        max_fpr=0.05,
    )
    assert r5["recall"] == 1.0
    assert r5["recall_k"] == 2
    assert r5["recall_n"] == 2
    assert r5["recall_kn"] == "2/2"
    assert r5["fpr"] == 0.0
    assert r5["fpr_kn"] == "0/21"

    lo, hi = bootstrap_metric_ci(
        [0.9, 0.8, 0.2, 0.1],
        [True, True, False, False],
        roc_auc,
        n_boot=200,
        seed=42,
    )
    assert lo == 1.0 and hi == 1.0


def test_paired_bootstrap_delta_auroc_significant_and_identical():
    labels = [True] * 25 + [False] * 25
    # Model A separates positives from negatives cleanly; Model B is near-random/inverted on half
    scores_a = [0.95 - 0.01 * i for i in range(25)] + [0.05 + 0.01 * i for i in range(25)]
    scores_b = [0.55 if i % 2 == 0 else 0.20 for i in range(25)] + [
        0.50 if i % 2 == 0 else 0.30 for i in range(25)
    ]

    res = paired_bootstrap_delta_auroc(scores_a, scores_b, labels, n_boot=500, seed=42)
    assert res["auc_a"] == 1.0
    assert res["auc_b"] < 0.75
    assert res["delta"] > 0.25
    assert res["ci95"][0] > 0.0
    assert res["significant"] is True
    assert res["p_value"] < 0.05
    assert res["n_pos"] == 25 and res["n_neg"] == 25 and res["n"] == 50

    # Reversed order gives negative delta with matching magnitude
    rev = paired_bootstrap_delta_auroc(scores_b, scores_a, labels, n_boot=500, seed=42)
    assert rev["delta"] == pytest.approx(-res["delta"])
    assert rev["ci95"][1] < 0.0
    assert rev["significant"] is True

    # Identical models -> delta == 0, not significant
    same = paired_bootstrap_delta_auroc(scores_a, scores_a, labels, n_boot=200, seed=42)
    assert same["delta"] == 0.0
    assert same["ci95"] == [0.0, 0.0]
    assert same["significant"] is False


def test_paired_bootstrap_delta_auroc_edge_cases():
    # Single-class labels return None metrics cleanly
    one_class = paired_bootstrap_delta_auroc([0.9, 0.8], [0.5, 0.4], [True, True])
    assert one_class["delta"] is None
    assert one_class["significant"] is False

    # Length mismatch raises ValueError
    with pytest.raises(ValueError):
        paired_bootstrap_delta_auroc([0.9], [0.5, 0.4], [True, False])
