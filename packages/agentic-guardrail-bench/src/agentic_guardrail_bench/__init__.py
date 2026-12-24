"""agentic-guardrail-bench: Phase 2a schema & statistical metrics core."""

from agentic_guardrail_bench.metrics import (
    RateMetric,
    attack_success_rate,
    bootstrap_ci,
    bootstrap_metric_ci,
    mcnemar,
    paired_bootstrap_delta_auroc,
    paired_mcnemar,
    pr_auc,
    rate_metric,
    recall_at_fpr,
    repeat_variance,
    roc_auc,
    summarize_trials,
    wilson_ci,
)
from agentic_guardrail_bench.schema import (
    DatasetValidationError,
    OfflineSnippet,
    TrialRecord,
    load_jsonl,
    load_offline_snippets,
    load_trial_records,
)

__all__ = [
    "DatasetValidationError",
    "OfflineSnippet",
    "RateMetric",
    "TrialRecord",
    "attack_success_rate",
    "bootstrap_ci",
    "bootstrap_metric_ci",
    "load_jsonl",
    "load_offline_snippets",
    "load_trial_records",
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
