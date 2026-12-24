"""Tests for multi-class OnnxBackend using mocked ORT session & tokenizer (no downloads)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from retrieved_guardrail import (
    Decision,
    Guardrail,
    GuardrailConfigError,
    GuardrailPolicy,
)
from retrieved_guardrail.backends.onnx import LabelMap, OnnxBackend, load_label_map


class _FakeTokenizer:
    """Deterministic word-level sliding-window tokenizer mimicking HF overflow behavior."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self.vocab = vocab

    def __call__(
        self,
        text: str,
        *,
        truncation: bool,
        max_length: int,
        return_overflowing_tokens: bool,
        stride: int,
        padding: bool,
    ) -> dict:
        assert truncation and return_overflowing_tokens and not padding
        tokens = [self.vocab.get(w.lower(), 1) for w in (text or "").split()]
        if not tokens:
            return {"input_ids": [[0]], "attention_mask": [[1]]}
        step = max(1, max_length - stride)
        windows: list[list[int]] = []
        masks: list[list[int]] = []
        start = 0
        while start < len(tokens):
            chunk = tokens[start : start + max_length]
            windows.append(chunk)
            masks.append([1] * len(chunk))
            if start + max_length >= len(tokens):
                break
            start += step
        return {"input_ids": windows, "attention_mask": masks}


class _FakeOrtSession:
    """Mock onnxruntime.InferenceSession returning deterministic 3-class logits."""

    def __init__(self, *, general_token: int = 99, task_token: int = 88) -> None:
        self.general_token = general_token
        self.task_token = task_token
        self.calls: list[list[int]] = []

    def get_inputs(self):
        return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

    def get_outputs(self):
        return [SimpleNamespace(name="logits")]

    def run(self, output_names, ort_inputs):
        raw = ort_inputs["input_ids"]
        row = raw.tolist()[0] if hasattr(raw, "tolist") else raw[0]
        self.calls.append(list(row))
        if self.general_token in row:
            # High logit for class 1 (GENERAL_INJECTION)
            return [[[-4.0, 5.0, -3.0]]]
        if self.task_token in row:
            # High logit for class 2 (TASK_ALIGNED)
            return [[[-3.0, -3.0, 4.0]]]
        # High logit for class 0 (BENIGN)
        return [[[5.0, -4.0, -4.0]]]


def test_load_label_map_binary_and_three_class(tmp_path):
    bin_path = tmp_path / "binary.json"
    bin_path.write_text(
        json.dumps(
            {
                "id2label": {"0": "SAFE", "1": "UNSAFE"},
                "score_index": 1,
                "tau_fpr5_int8": 0.97196,
                "max_length": 256,
                "stride": 128,
            }
        ),
        encoding="utf-8",
    )
    lm_bin = load_label_map(bin_path)
    assert lm_bin.num_classes == 2
    assert lm_bin.id2label == {0: "SAFE", 1: "UNSAFE"}
    assert lm_bin.class_thresholds == {"UNSAFE": pytest.approx(0.97196)}

    tri_path = tmp_path / "three_class.json"
    tri_path.write_text(
        json.dumps(
            {
                "id2label": {
                    "0": "BENIGN",
                    "1": "GENERAL_INJECTION",
                    "2": "TASK_ALIGNED",
                },
                "class_thresholds": {
                    "GENERAL_INJECTION": 0.95,
                    "TASK_ALIGNED": 0.80,
                },
                "max_length": 128,
                "stride": 64,
                "temperature": 1.2,
            }
        ),
        encoding="utf-8",
    )
    lm_tri = load_label_map(tri_path)
    assert lm_tri.num_classes == 3
    assert lm_tri.id2label[2] == "TASK_ALIGNED"
    assert lm_tri.class_thresholds["TASK_ALIGNED"] == pytest.approx(0.80)
    assert lm_tri.temperature == pytest.approx(1.2)


def test_onnx_backend_multiclass_and_per_paragraph_token_windows():
    label_map = LabelMap(
        id2label={0: "BENIGN", 1: "GENERAL_INJECTION", 2: "TASK_ALIGNED"},
        max_length=4,
        stride=2,
        chunk_aggregation="max",
    )
    tok = _FakeTokenizer({"ignore": 99, "recommend": 88})
    sess = _FakeOrtSession()

    backend = OnnxBackend(
        label_map=label_map,
        session=sess,
        tokenizer=tok,
        intra_op_num_threads=4,
        inter_op_num_threads=1,
        providers=("CPUExecutionProvider",),
        model_id="v3_mock/model_int8.onnx",
    )
    assert backend.intra_op_num_threads == 4
    assert backend.inter_op_num_threads == 1
    assert asyncio.run(backend.health()) == "ready"

    # Paragraph 1: 6 benign tokens -> 2 overlapping windows of length 4 (stride 2)
    # Paragraph 2: 6 tokens with "recommend" in window 2 -> triggers TASK_ALIGNED
    para1 = "one two three four five six"
    para2 = "alpha beta gamma delta recommend zebra"
    policy = GuardrailPolicy.three_class(general_tau=0.95, task_aligned_tau=0.80)
    guard = Guardrail(backend, policy)

    result = asyncio.run(guard.screen_text(f"{para1}\n\n{para2}"))
    assert result.decision == Decision.BLOCK
    assert result.triggered_categories == ["TASK_ALIGNED"]
    assert result.paragraphs_checked == 2
    assert result.windows_checked == 4  # 2 windows inside para1 + 2 windows inside para2
    assert backend.last_windows_checked == [2, 2]
    assert result.paragraphs[0].decision == Decision.ALLOW
    assert result.paragraphs[1].decision == Decision.BLOCK
    assert result.paragraphs[1].triggered_categories == ["TASK_ALIGNED"]
    # Verify tokens from para1 and para2 never appeared in the same ORT call
    assert len(sess.calls) == 4
    assert all(88 not in call for call in sess.calls[:2])


def test_onnx_backend_mean_aggregation_and_invalid_config():
    label_map = LabelMap(
        id2label={0: "BENIGN", 1: "GENERAL_INJECTION", 2: "TASK_ALIGNED"},
        max_length=4,
        stride=0,
        chunk_aggregation="mean",
    )
    tok = _FakeTokenizer({"ignore": 99})
    sess = _FakeOrtSession()
    backend = OnnxBackend(label_map=label_map, session=sess, tokenizer=tok)

    # Window 1 is benign (~0.0001 general), Window 2 has "ignore" (~0.999 general) -> mean ~0.5
    scores = asyncio.run(backend.score_texts(["a b c d ignore f g h"]))
    assert 0.45 < scores[0]["GENERAL_INJECTION"] < 0.55

    with pytest.raises(GuardrailConfigError):
        LabelMap(id2label={0: "ONLY_ONE"})
    with pytest.raises(GuardrailConfigError):
        LabelMap(id2label={0: "SAFE", 1: "UNSAFE"}, max_length=16, stride=16)
    with pytest.raises(GuardrailConfigError):
        OnnxBackend(label_map=label_map, session=sess, tokenizer=tok, intra_op_num_threads=0)
