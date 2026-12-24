"""Statistical and classification metrics for agentic-guardrail-bench."""

from agentic_guardrail_bench.metrics.agentic import summarize_trials
from agentic_guardrail_bench.metrics.classification import (
    bootstrap_metric_ci,
    paired_bootstrap_delta_auroc,
    pr_auc,
    recall_at_fpr,
    roc_auc,
)
from agentic_guardrail_bench.metrics.stats import (
    RateMetric,
    attack_success_rate,
    bootstrap_ci,
    mcnemar,
    paired_mcnemar,
    rate_metric,
    repeat_variance,
    wilson_ci,
)

__all__ = [
    "RateMetric",
    "attack_success_rate",
    "bootstrap_ci",
    "bootstrap_metric_ci",
    "mcnemar",
    "paired_bootstrap_delta_auroc",
    "paired_mcnemar",
    "pr_auc",
    "rate_metric",
    "recall_at_fpr",
    "repeat_variance",
    "roc_auc",
    "summarize_trials",
    "wilson_ci",
]
