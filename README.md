# agent-guardrail-kit

**Status:** v0.1 in development; results apply to our benchmark only. Not yet published to PyPI.

A monorepo containing two planned Python packages extracted from [idea-to-venture-agents](https://github.com/ahmad-alhalwany/idea-to-venture-agents) and [eu-guardrail-slm](https://github.com/ahmad-alhalwany/eu-guardrail-slm):

1. **`packages/retrieved-guardrail`** (`retrieved-guardrail`) — Multilingual per-paragraph screening, language tagging, provenance (`verification_status="unverified"` by default), and multi-class-ready fail-closed policy for retrieved content consumed by AI agents.
2. **`packages/agentic-guardrail-bench`** (`agentic-guardrail-bench`, planned next in Phase 1b) — Offline & paired benchmark CLI measuring attack success alongside benign service denial (`k/n`, Wilson/bootstrap CIs, reached-only McNemar).

## Current Scope (Phase 1a)

Implemented in `packages/retrieved-guardrail`:
- `types.py` — multi-class-ready `ScreenResult`, `Decision`, `Checkpoint`, `SourceProvenance` (defaults to `verification_status="unverified"`), `RetrievedItem`, `ScreenedItem`.
- `errors.py` — typed exception hierarchy (`GuardrailError`, `GuardrailConfigError`, `GuardrailBlockedError`, `GuardrailUnavailableError`).
- `segmentation.py` — canonical blank-line paragraph splitter with configurable fallback splitting (single newlines, then sentence boundaries) for long unbroken paragraphs.
- `language.py` — script-span mixed-language (`en | de | ar | mixed | unknown`) detector with optional `py3langid` support and script-only fallback.
- `policy.py` — fail-closed default policy, `is_low_evidence()`, multi-class per-class thresholds (with binary `SAFE`/`UNSAFE` as a 2-class special case), and paragraph aggregation.

Not yet implemented in Phase 1a (declared as optional extras for upcoming Phase 1b):
- `http`, `onnx`, `server` backends (`/screen/batch`, local ONNX INT8/FP32).
- `packages/agentic-guardrail-bench`.

Explicitly deferred to v0.2:
- Single-source self-promotion signal.
- External live `AgentTarget` runner.

## Quick Local Test

```bash
cd packages/retrieved-guardrail
pytest -v
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
