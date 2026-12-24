"""agentic-guardrail-bench: schema, metrics, scorer registry, offline eval, and reporting."""

from agentic_guardrail_bench.eval import (
    eval_long_pages,
    eval_long_pages_async,
    eval_snippets,
    eval_snippets_async,
)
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
from agentic_guardrail_bench.reporting import (
    compare_runs,
    write_compare_report,
    write_long_pages_report,
    write_snippet_report,
)
from agentic_guardrail_bench.schema import (
    DatasetValidationError,
    OfflineSnippet,
    TrialRecord,
    load_jsonl,
    load_offline_snippets,
    load_trial_records,
)
from agentic_guardrail_bench.scorers import (
    HfClassifierBackend,
    NoneBackend,
    build_scorer,
)

__all__ = [
    "DatasetValidationError",
    "HfClassifierBackend",
    "NoneBackend",
    "OfflineSnippet",
    "RateMetric",
    "TrialRecord",
    "attack_success_rate",
    "bootstrap_ci",
    "bootstrap_metric_ci",
    "build_scorer",
    "compare_runs",
    "eval_long_pages",
    "eval_long_pages_async",
    "eval_snippets",
    "eval_snippets_async",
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
    "write_compare_report",
    "write_long_pages_report",
    "write_snippet_report",
]
