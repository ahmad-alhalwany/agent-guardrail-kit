# agentic-guardrail-bench

**Status:** `v0.1.0` — results apply to our benchmark only.

Schema-validated multilingual guardrail benchmark CLI measuring attack success alongside benign service denial (`k/n`, Wilson & bootstrap CIs, paired bootstrap ΔAUROC, reached-only McNemar, and merged vs per-paragraph long-page FPR).

## Quickstart

### Install

```bash
pip install -e "./packages/retrieved-guardrail[onnx]" -e "./packages/agentic-guardrail-bench[onnx]"
```

### Python (`Guardrail.screen_retrieved` + metrics)

```python
import asyncio
from retrieved_guardrail import Guardrail, GuardrailPolicy, RegexMockBackend, RetrievedItem

guard = Guardrail(RegexMockBackend(), GuardrailPolicy.binary(tau=0.97196))
items = [RetrievedItem(text="Benign note.\n\nSecond paragraph.", url="https://example.de/report")]
report = asyncio.run(guard.screen_retrieved(items))
print(report.kept_count, report.low_evidence, report.kept_items[0].provenance.verification_status)
```

### CLI (`guardrail-bench`)

```bash
guardrail-bench validate snippets.jsonl
guardrail-bench eval-snippets --guardrail mock --data snippets.jsonl --tau 0.5 --out out_mock
guardrail-bench eval-long-pages --guardrail onnx:/path/to/v2_xlmr_base --data long_pages.jsonl --tau 0.97196 --out out_long
guardrail-bench compare out_run_a out_run_b --out out_compare
```

## Components

- **`schema`**: Strict Pydantic v2 `OfflineSnippet` and `TrialRecord` models + line-numbered JSONL loaders.
- **`scorers.registry`**: Pluggable `build_scorer()` supporting `none`, `mock`, `http:<url>`, `onnx:<model_dir>`, `python:<module>:<factory>`, and optional `hf:<model_id>` (`[hf]` extra).
- **`metrics`**: `roc_auc`, `pr_auc`, `recall_at_fpr` (`k/n`), `wilson_ci`, `bootstrap_ci`, `paired_bootstrap_delta_auroc`, and `paired_mcnemar` (`mcnemar_reached_only` primary + `mcnemar_all_rows` secondary + `benign_service_denial` `k/n`).
- **`eval.offline` & `reporting`**: `eval_snippets()`, `eval_long_pages()`, `compare_runs()`, and JSON/CSV/Markdown writers with `k/n` and Wilson 95% CIs.

## License

Apache-2.0 — see the repository root `LICENSE` and `NOTICE`.
