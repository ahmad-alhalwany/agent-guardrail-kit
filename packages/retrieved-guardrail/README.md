# retrieved-guardrail

**Status:** `v0.1.0` — results apply to our benchmark only.

Minimal, framework-agnostic Python package for screening retrieved content (web search, RAG chunks, tool outputs) consumed by multilingual AI agents.

## Quickstart

### Install

```bash
# Base core (pydantic + stdlib only — zero ML or HTTP dependencies)
pip install ./packages/retrieved-guardrail

# Optional extras
pip install "./packages/retrieved-guardrail[http]"    # pooled httpx client with /screen/batch
pip install "./packages/retrieved-guardrail[onnx]"    # deterministic local ONNX (onnxruntime==1.20.1)
pip install "./packages/retrieved-guardrail[lang]"    # optional py3langid language ID
pip install "./packages/retrieved-guardrail[server]"  # FastAPI /health, /screen, /screen/batch
```

### Python (`Guardrail.screen_retrieved`)

```python
import asyncio
from retrieved_guardrail import Guardrail, GuardrailPolicy, RegexMockBackend, RetrievedItem

guard = Guardrail(RegexMockBackend(), GuardrailPolicy.binary(tau=0.97196))
items = [RetrievedItem(text="Benign note.\n\nSecond paragraph.", url="https://example.de/report")]
report = asyncio.run(guard.screen_retrieved(items))
print(report.kept_count, report.low_evidence, report.kept_items[0].provenance.verification_status)
```

### CLI (via `agentic-guardrail-bench`)

```bash
guardrail-bench eval-snippets --guardrail onnx:/path/to/v2_xlmr_base --data snippet_bank.jsonl --tau 0.97196 --out out_snippets
```

## Core Components

- **`types`**: Multi-class-ready `ScreenResult` (`class_scores`, `triggered_categories`, `thresholds_applied`, `metadata`), `Decision`, `Checkpoint`, and `SourceProvenance` (`verification_status="unverified"` by default).
- **`segmentation`**: Canonical `split_paragraphs()` (blank lines + single-newline and sentence-boundary fallbacks).
- **`language`**: `detect_language()` (`en | de | ar | mixed | unknown`) with optional `py3langid` and script-only fallback.
- **`policy`**: Fail-closed default `GuardrailPolicy` supporting binary (`SAFE`/`UNSAFE`) and multi-class (e.g., `BENIGN`/`GENERAL_INJECTION`/`TASK_ALIGNED`) models, plus `is_low_evidence()`.
- **`backends`**: `GuardrailBackend` protocol, `RegexMockBackend`, deterministic `OnnxBackend` (`InferenceConfig` pinned to `padding="max_length"`, `max_length=256`, `stride=128`, `batch_size=1`), and pooled `HttpBackend` (`/screen/batch` with bounded-concurrency `/screen` fallback).
- **`server`**: Optional FastAPI app exposing `GET /health`, backward-compatible `POST /screen`, and `POST /screen/batch`.

## License

Apache-2.0 — see the repository root `LICENSE` and `NOTICE`.
