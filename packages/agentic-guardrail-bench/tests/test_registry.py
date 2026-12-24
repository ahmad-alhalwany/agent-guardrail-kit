"""Tests for pluggable scorer registry (`none`, `mock`, `http:`, `onnx:`, `python:`, `hf:`)."""

from __future__ import annotations

import asyncio
import sys
from unittest.mock import patch

import pytest

from retrieved_guardrail.backends.base import ClassScores, GuardrailBackend
from retrieved_guardrail.backends.http import HttpBackend
from retrieved_guardrail.backends.regex_mock import RegexMockBackend

from agentic_guardrail_bench.scorers import NoneBackend, build_scorer


class _CustomDummyBackend:
    model_id = "custom-dummy"

    async def score_texts(self, texts: list[str]) -> list[ClassScores]:
        return [{"SAFE": 0.2, "UNSAFE": 0.8} for _ in texts]

    async def health(self) -> str:
        return "ready"


def custom_backend_factory() -> _CustomDummyBackend:
    return _CustomDummyBackend()


def bad_factory() -> str:
    return "not-a-backend"


def test_build_scorer_none_mock_http_and_python():
    b_none = build_scorer("none")
    assert isinstance(b_none, NoneBackend)
    assert isinstance(b_none, GuardrailBackend)
    assert asyncio.run(b_none.score_texts(["hi"])) == [{"SAFE": 1.0, "UNSAFE": 0.0}]

    b_mock = build_scorer("mock")
    assert isinstance(b_mock, RegexMockBackend)
    assert isinstance(b_mock, GuardrailBackend)

    b_http = build_scorer("http:https://guardrail.example", api_key="k1")
    assert isinstance(b_http, HttpBackend)
    assert b_http.base_url == "https://guardrail.example"
    assert b_http.api_key == "k1"

    b_py = build_scorer(f"python:{__name__}:custom_backend_factory")
    assert isinstance(b_py, GuardrailBackend)
    assert asyncio.run(b_py.score_texts(["x"])) == [{"SAFE": 0.2, "UNSAFE": 0.8}]


def test_build_scorer_error_handling_and_hf_extra():
    with pytest.raises(ValueError, match="Unsupported guardrail spec"):
        build_scorer("unknown:foo")

    with pytest.raises(ValueError, match="python:"):
        build_scorer("python:missing_colon")

    with pytest.raises(TypeError, match="GuardrailBackend"):
        build_scorer(f"python:{__name__}:bad_factory")

    with patch.dict(sys.modules, {"torch": None, "transformers": None}):
        with pytest.raises(ImportError, match=r"agentic-guardrail-bench\[hf\]"):
            build_scorer("hf:ProtectAI/deberta-v3-base-prompt-injection-v2")
