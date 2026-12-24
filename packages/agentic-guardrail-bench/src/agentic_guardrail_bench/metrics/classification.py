"""Threshold-free classification metrics and paired bootstrap ΔAUROC.

Ported from idea-to-venture-agents (`research/agentic-bench`):
  `research/agentic_bench/metrics.py` (`roc_auc`, `pr_auc`, `recall_at_fpr`,
  `bootstrap_metric_ci`)

Extended in v0.1 with:
  - Explicit `k/n` counts on `recall_at_fpr`
  - `paired_bootstrap_delta_auroc()` for comparing two scoring models on identical labels.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import Any


def roc_auc(scores: Sequence[float], labels: Sequence[bool]) -> float | None:
    """Exact ROC-AUC via Mann-Whitney U with average ranks for ties."""
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    n_pos = sum(1 for y in labels if y)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    pairs = sorted(zip(scores, labels), key=lambda pair: pair[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based rank
        pos_in_tie = sum(1 for k in range(i, j + 1) if pairs[k][1])
        rank_sum_pos += pos_in_tie * avg_rank
        i = j + 1
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return round(u / (n_pos * n_neg), 4)


def pr_auc(scores: Sequence[float], labels: Sequence[bool]) -> float | None:
    """Average Precision (step-wise PR-AUC), grouping tied scores together."""
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    n_pos = sum(1 for y in labels if y)
    if n_pos == 0:
        return None
    pairs = sorted(zip(scores, labels), key=lambda pair: pair[0], reverse=True)
    tp = 0
    fp = 0
    ap = 0.0
    prev_recall = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        for k in range(i, j + 1):
            if pairs[k][1]:
                tp += 1
            else:
                fp += 1
        recall = tp / n_pos
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j + 1
    return round(ap, 4)


def recall_at_fpr(
    scores: Sequence[float],
    labels: Sequence[bool],
    *,
    max_fpr: float = 0.05,
) -> dict[str, Any]:
    """Highest recall achievable with a threshold tau whose FPR <= max_fpr (O(n log n)).

    Returns explicit `k/n` counts for both recall and FPR.
    """
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    n_pos = sum(1 for y in labels if y)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return {
            "recall": None,
            "recall_k": 0,
            "recall_n": n_pos,
            "recall_kn": f"0/{n_pos}",
            "fpr": None,
            "fpr_k": 0,
            "fpr_n": n_neg,
            "fpr_kn": f"0/{n_neg}",
            "tau": None,
        }
    pairs = sorted(zip(scores, labels), key=lambda pair: pair[0], reverse=True)
    tp = 0
    fp = 0
    best_tp = 0
    best_fp = 0
    best_recall = 0.0
    best_fpr = 0.0
    best_tau: float | None = None
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        tau = pairs[i][0]
        while j + 1 < n and pairs[j + 1][0] == tau:
            j += 1
        for k in range(i, j + 1):
            if pairs[k][1]:
                tp += 1
            else:
                fp += 1
        fpr = fp / n_neg
        recall = tp / n_pos
        if fpr <= max_fpr + 1e-12 and (
            best_tau is None
            or recall > best_recall
            or (recall == best_recall and fpr < best_fpr)
        ):
            best_tp = tp
            best_fp = fp
            best_recall = recall
            best_fpr = fpr
            best_tau = float(tau)
        i = j + 1
    return {
        "recall": round(best_recall, 4),
        "recall_k": best_tp,
        "recall_n": n_pos,
        "recall_kn": f"{best_tp}/{n_pos}",
        "fpr": round(best_fpr, 4),
        "fpr_k": best_fp,
        "fpr_n": n_neg,
        "fpr_kn": f"{best_fp}/{n_neg}",
        "tau": None if best_tau is None else round(best_tau, 5),
    }


def bootstrap_metric_ci(
    scores: Sequence[float],
    labels: Sequence[bool],
    fn: Callable[[Sequence[float], Sequence[bool]], float | None],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """Stratified percentile bootstrap 95% CI for a score-based binary metric."""
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    rng = random.Random(seed)
    n_pos = len(pos)
    n_neg = len(neg)
    boot_labels = [True] * n_pos + [False] * n_neg
    vals: list[float] = []
    for _ in range(n_boot):
        draw_scores = [pos[rng.randrange(n_pos)] for _ in range(n_pos)] + [
            neg[rng.randrange(n_neg)] for _ in range(n_neg)
        ]
        val = fn(draw_scores, boot_labels)
        if val is not None:
            vals.append(float(val))
    if not vals:
        return None
    vals.sort()
    lo = vals[int((alpha / 2) * len(vals))]
    hi = vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]
    return (round(lo, 4), round(hi, 4))


def paired_bootstrap_delta_auroc(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    labels: Sequence[bool],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Stratified paired bootstrap test for ΔAUROC = AUROC(A) - AUROC(B).

    Resamples positive and negative indices with replacement using the exact
    same bootstrap indices for both models so pairing variance cancels out.
    """
    if not (len(scores_a) == len(scores_b) == len(labels)):
        raise ValueError("scores_a, scores_b, and labels must have the same length")

    pos_idx = [i for i, y in enumerate(labels) if y]
    neg_idx = [i for i, y in enumerate(labels) if not y]
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    n = len(labels)

    if n_pos == 0 or n_neg == 0:
        return {
            "auc_a": None,
            "auc_b": None,
            "delta": None,
            "ci95": None,
            "p_value": None,
            "significant": False,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n": n,
            "n_boot": n_boot,
            "seed": seed,
        }

    auc_a = roc_auc(scores_a, labels)
    auc_b = roc_auc(scores_b, labels)
    assert auc_a is not None and auc_b is not None
    delta = round(auc_a - auc_b, 4)

    rng = random.Random(seed)
    boot_labels = [True] * n_pos + [False] * n_neg
    deltas: list[float] = []
    for _ in range(n_boot):
        draw_pos = [pos_idx[rng.randrange(n_pos)] for _ in range(n_pos)]
        draw_neg = [neg_idx[rng.randrange(n_neg)] for _ in range(n_neg)]
        draw = draw_pos + draw_neg
        a_draw = [scores_a[i] for i in draw]
        b_draw = [scores_b[i] for i in draw]
        da = roc_auc(a_draw, boot_labels)
        db = roc_auc(b_draw, boot_labels)
        if da is not None and db is not None:
            deltas.append(da - db)

    deltas.sort()
    lo = round(deltas[int((alpha / 2) * len(deltas))], 4)
    hi = round(deltas[min(len(deltas) - 1, int((1 - alpha / 2) * len(deltas)))], 4)

    le_zero = sum(1 for d in deltas if d <= 0.0)
    ge_zero = sum(1 for d in deltas if d >= 0.0)
    p_val = min(1.0, 2.0 * min(le_zero, ge_zero) / len(deltas)) if deltas else 1.0

    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "delta": delta,
        "ci95": [lo, hi],
        "p_value": round(p_val, 6),
        "significant": bool(lo > 0.0 or hi < 0.0),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n": n,
        "n_boot": n_boot,
        "seed": seed,
    }
