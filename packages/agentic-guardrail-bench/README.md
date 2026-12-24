# agentic-guardrail-bench

**Status:** v0.1 in development; results apply to our benchmark only. Not yet published to PyPI.

Benchmark schema and statistical evaluation core extracted from [idea-to-venture-agents](https://github.com/ahmad-alhalwany/idea-to-venture-agents) (`research/agentic-bench`).

## What Is Included in Phase 2a

- **`schema`**: Strict Pydantic v2 models (`OfflineSnippet`, `TrialRecord`) and JSONL loaders (`load_offline_snippets`, `load_trial_records`) with line-numbered validation errors and duplicate-key detection.
- **`metrics.classification`**: Exact Mann-Whitney `roc_auc`, step-wise `pr_auc`, `recall_at_fpr` (with `k/n`), stratified `bootstrap_metric_ci`, and **`paired_bootstrap_delta_auroc`**.
- **`metrics.stats`**: `RateMetric` (`k`, `n`, `rate`, `kn`, Wilson + bootstrap CIs), **`wilson_ci`**, `bootstrap_ci`, exact binomial `mcnemar`, and **`paired_mcnemar`** reporting **`mcnemar_reached_only` (PRIMARY)** alongside **`mcnemar_all_rows` (secondary)** and `benign_service_denial` (`k/n`).
- **`metrics.agentic`**: `summarize_trials()` returning every rate with `k/n`, Wilson CI, and bootstrap CI.

Not yet implemented in Phase 2a (scheduled for Phase 2b):
- CLI entrypoint, pluggable scorer registry, offline evaluation runner, and Markdown/CSV writers.

## Local Install (Monorepo)

```bash
pip install -e ../retrieved-guardrail -e ".[dev]"
pytest -v
```

## License

Apache-2.0 — see the repository root `LICENSE` and `NOTICE`.
