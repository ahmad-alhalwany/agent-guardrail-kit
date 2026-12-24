# retrieved-guardrail

**Status:** v0.1 in development; results apply to our benchmark only.

Minimal, zero-framework Python core for screening retrieved content (web search, RAG, tool outputs) consumed by multilingual AI agents.

## What Is Included in Phase 1a

- **`types`**: Multi-class-ready `ScreenResult` (`class_scores` dict, `triggered_categories`, `thresholds_applied`), `Decision`, `Checkpoint`, and `SourceProvenance` (`verification_status="unverified"` by default).
- **`errors`**: `GuardrailError`, `GuardrailConfigError`, `GuardrailBlockedError`, `GuardrailUnavailableError`.
- **`segmentation`**: Canonical `split_paragraphs()` splitting on blank lines so downstream token windows never cross paragraph boundaries, plus configurable fallback splitting (single newlines, then sentence boundaries) for long single-paragraph blobs.
- **`language`**: `detect_language()` returning `en | de | ar | mixed | unknown` with optional `py3langid` (`[lang]` extra) and script-only fallback when `py3langid` is not installed.
- **`policy`**: Fail-closed default `GuardrailPolicy`, per-class thresholds supporting both binary (`SAFE`/`UNSAFE`) and multi-class (e.g. `BENIGN`/`GENERAL_INJECTION`/`TASK_ALIGNED`) models, paragraph score aggregation, and `is_low_evidence()`.

Optional extras (`[http]`, `[onnx]`, `[lang]`, `[server]`) are declared in `pyproject.toml`; HTTP/ONNX/server backends are scheduled for the next milestone.

## License

Apache-2.0 — see the repository root `LICENSE` and `NOTICE`.
