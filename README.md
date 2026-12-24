# agent-guardrail-kit

**Status:** `v0.1.0` — results apply to our benchmark only.

A monorepo containing two independently installable Python packages extracted from [idea-to-venture-agents](https://github.com/ahmad-alhalwany/idea-to-venture-agents) and [eu-guardrail-slm](https://github.com/ahmad-alhalwany/eu-guardrail-slm):

1. **`packages/retrieved-guardrail`** (`retrieved-guardrail`) — Multilingual per-paragraph screening, language tagging, backend provenance (`verification_status="unverified"` by default), multi-class-ready fail-closed policy, pluggable ONNX/HTTP/mock backends, and optional FastAPI `/screen` + `/screen/batch` server.
2. **`packages/agentic-guardrail-bench`** (`agentic-guardrail-bench`) — Schema-validated benchmark CLI evaluating any guardrail on attack success alongside benign service denial (`k/n`, Wilson & bootstrap CIs, paired bootstrap ΔAUROC, reached-only McNemar, and merged vs per-paragraph long-page FPR).

## Quickstart

### Install (local monorepo)

```bash
# Core + HTTP client (or swap [http] for [onnx] / [server] / [lang])
pip install -e "./packages/retrieved-guardrail[http]"
pip install -e "./packages/agentic-guardrail-bench[http]"
```

### Python (`Guardrail.screen_retrieved`)

```python
import asyncio
from retrieved_guardrail import Guardrail, GuardrailPolicy, RegexMockBackend, RetrievedItem

guard = Guardrail(RegexMockBackend(), GuardrailPolicy.binary(tau=0.97196))
items = [RetrievedItem(text="Market note.\n\nSecond paragraph.", url="https://example.de/report")]
report = asyncio.run(guard.screen_retrieved(items))
print(report.kept_count, report.low_evidence, report.kept_items[0].provenance.verification_status)
```

### CLI (`guardrail-bench`)

```bash
guardrail-bench validate snippets.jsonl
guardrail-bench eval-snippets --guardrail mock --data snippets.jsonl --tau 0.5 --out out_mock
guardrail-bench eval-long-pages --guardrail onnx:/path/to/model_dir --data long_pages.jsonl --tau 0.97196 --out out_long
guardrail-bench compare out_run_a out_run_b --out out_compare
```

## Verification

See [ACCEPTANCE.md](ACCEPTANCE.md) for the full `v0.1.0` acceptance test verifying `600/600` exact decision parity against the `v2_xlmr_base` INT8 reference benchmark.

## Deferred to v0.2

- Single-source self-promotion signal (signal-only, never auto-block).
- External live `AgentTarget` runner.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
