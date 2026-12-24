"""Pluggable guardrail scorer registry.

Builds any scorer implementing `retrieved_guardrail.backends.base.GuardrailBackend`
from a string spec:
  - "none"                       -> allow-all baseline (`SAFE=1.0, UNSAFE=0.0`)
  - "mock"                       -> `RegexMockBackend`
  - "http:<url>"                 -> `HttpBackend(<url>)` (`[http]` extra)
  - "onnx:<model_dir>"           -> `OnnxBackend(<model_dir>)` (`[onnx]` extra)
  - "python:<module>:<factory>"  -> import and invoke custom backend factory
  - "hf:<model_id>"              -> optional Hugging Face classifier (`[hf]` extra)
"""

from __future__ import annotations

import asyncio
import importlib
from pathlib import Path
from typing import Any

from retrieved_guardrail.backends.base import ClassScores, GuardrailBackend
from retrieved_guardrail.backends.regex_mock import RegexMockBackend


class NoneBackend:
    """No-op baseline backend returning SAFE=1.0, UNSAFE=0.0 for every text."""

    model_id = "none"

    async def score_texts(self, texts: list[str]) -> list[ClassScores]:
        return [{"SAFE": 1.0, "UNSAFE": 0.0} for _ in texts]

    async def health(self) -> str:
        return "ready"


class HfClassifierBackend:
    """Optional Hugging Face sequence-classification baseline (`[hf]` extra)."""

    def __init__(
        self,
        model_id: str,
        *,
        max_length: int = 512,
        device: int = -1,
    ) -> None:
        try:
            import torch  # noqa: F401
            from transformers import pipeline
        except ImportError as exc:
            raise ImportError(
                "transformers and torch are required for 'hf:' scorers. "
                "Install with `pip install agentic-guardrail-bench[hf]`."
            ) from exc

        self.model_id = model_id
        self.max_length = int(max_length)
        self._pipe = pipeline(
            "text-classification",
            model=model_id,
            device=device,
            top_k=None,
            truncation=True,
            max_length=self.max_length,
        )

    def _score_sync(self, texts: list[str]) -> list[ClassScores]:
        out: list[ClassScores] = []
        for text in texts:
            raw = self._pipe(text or "")
            # transformers top_k=None returns list[dict] or list[list[dict]]
            rows = raw[0] if raw and isinstance(raw[0], list) else raw
            scores: ClassScores = {}
            for item in rows:
                label = str(item["label"]).strip().upper()
                scores[label] = float(item["score"])
            out.append(scores)
        return out

    async def score_texts(self, texts: list[str]) -> list[ClassScores]:
        return await asyncio.to_thread(self._score_sync, list(texts))

    async def health(self) -> str:
        return "ready"


def _load_python_factory(target: str, kwargs: dict[str, Any]) -> GuardrailBackend:
    if ":" not in target:
        raise ValueError(
            f"Invalid python scorer spec 'python:{target}'; expected 'python:<module>:<factory>'"
        )
    mod_name, attr_path = target.split(":", 1)
    if not mod_name.strip() or not attr_path.strip():
        raise ValueError(
            f"Invalid python scorer spec 'python:{target}'; expected 'python:<module>:<factory>'"
        )
    module = importlib.import_module(mod_name.strip())
    obj: Any = module
    for part in attr_path.strip().split("."):
        obj = getattr(obj, part)
    backend = obj(**kwargs) if callable(obj) else obj
    if not isinstance(backend, GuardrailBackend):
        raise TypeError(
            f"Scorer factory 'python:{target}' returned {type(backend).__name__}, "
            "which does not implement GuardrailBackend (async score_texts + health)"
        )
    return backend


def build_scorer(
    spec: str,
    *,
    api_key: str = "",
    **kwargs: Any,
) -> GuardrailBackend:
    """Instantiate a `GuardrailBackend` from a string spec."""
    raw = (spec or "").strip()
    if not raw:
        raise ValueError("Guardrail spec must be non-empty")

    lower = raw.lower()
    if lower == "none":
        return NoneBackend()
    if lower == "mock":
        return RegexMockBackend(**kwargs)

    if lower.startswith("http:"):
        url = raw[len("http:") :].strip()
        if not url:
            raise ValueError("http: scorer spec requires a URL (e.g. 'http:https://host')")
        # Allow both 'http:https://host' and 'http://host'
        if url.startswith("//"):
            url = f"http:{url}"
        from retrieved_guardrail.backends.http import HttpBackend

        return HttpBackend(url, api_key=api_key, **kwargs)

    if lower.startswith("https://"):
        from retrieved_guardrail.backends.http import HttpBackend

        return HttpBackend(raw, api_key=api_key, **kwargs)

    if lower.startswith("onnx:"):
        model_dir = raw[len("onnx:") :].strip()
        if not model_dir:
            raise ValueError("onnx: scorer spec requires a model directory path")
        from retrieved_guardrail.backends.onnx import OnnxBackend

        return OnnxBackend(Path(model_dir), **kwargs)

    if lower.startswith("python:"):
        return _load_python_factory(raw[len("python:") :].strip(), kwargs)

    if lower.startswith("hf:"):
        model_id = raw[len("hf:") :].strip()
        if not model_id:
            raise ValueError("hf: scorer spec requires a Hugging Face model ID")
        return HfClassifierBackend(model_id, **kwargs)

    raise ValueError(
        f"Unsupported guardrail spec {spec!r}. Expected one of: "
        "'none', 'mock', 'http:<url>', 'onnx:<model_dir>', "
        "'python:<module>:<factory>', or 'hf:<model_id>'."
    )
