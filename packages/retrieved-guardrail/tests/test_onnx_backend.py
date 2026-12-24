"""Tests for deterministic multi-class OnnxBackend using mocked ORT session & tokenizer."""

from __future__ import annotations

import asyncio
import json
import warnings
from types import SimpleNamespace

import pytest

from retrieved_guardrail import (
    Decision,
    Guardrail,
    GuardrailConfigError,
    GuardrailPolicy,
)
from retrieved_guardrail.backends.onnx import (
    InferenceConfig,
    LabelMap,
    OnnxBackend,
    load_label_map,
)


class _FakeTokenizer:
    """Deterministic word-level sliding-window tokenizer supporting padding='max_length'."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self.vocab = vocab
        self.last_kwargs: dict = {}

    def __call__(
        self,
        text: str,
        *,
        truncation: bool,
        max_length: int,
        return_overflowing_tokens: bool,
        stride: int,
        padding: str | bool,
    ) -> dict:
        assert truncation and return_overflowing_tokens
        self.last_kwargs = {
            "truncation": truncation,
            "max_length": max_length,
            "return_overflowing_tokens": return_overflowing_tokens,
            "stride": stride,
            "padding": padding,
        }
        tokens = [self.vocab.get(w.lower(), 1) for w in (text or "").split()]
        if not tokens:
            tokens = [0]
        step = max(1, max_length - stride)
        windows: list[list[int]] = []
        masks: list[list[int]] = []
        start = 0
        while start < len(tokens):
            chunk = tokens[start : start + max_length]
            mask = [1] * len(chunk)
            if padding == "max_length" and len(chunk) < max_length:
                pad_n = max_length - len(chunk)
                chunk = chunk + [0] * pad_n
                mask = mask + [0] * pad_n
            windows.append(chunk)
            masks.append(mask)
            if start + max_length >= len(tokens):
                break
            start += step
        return {"input_ids": windows, "attention_mask": masks}


class _FakeOrtSession:
    """Mock onnxruntime.InferenceSession recording input shapes & returning 3-class logits."""

    def __init__(self, *, general_token: int = 99, task_token: int = 88) -> None:
        self.general_token = general_token
        self.task_token = task_token
        self.calls: list[list[int]] = []
        self.input_shapes: list[tuple[int, int]] = []
        self.mask_shapes: list[tuple[int, int]] = []

    def get_inputs(self):
        return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

    def get_outputs(self):
        return [SimpleNamespace(name="logits")]

    def run(self, output_names, ort_inputs):
        raw_ids = ort_inputs["input_ids"]
        raw_mask = ort_inputs["attention_mask"]
        ids_list = raw_ids.tolist() if hasattr(raw_ids, "tolist") else raw_ids
        mask_list = raw_mask.tolist() if hasattr(raw_mask, "tolist") else raw_mask
        self.input_shapes.append((len(ids_list), len(ids_list[0])))
        self.mask_shapes.append((len(mask_list), len(mask_list[0])))

        row = ids_list[0]
        self.calls.append(list(row))
        if self.general_token in row:
            return [[[-4.0, 5.0, -3.0]]]
        if self.task_token in row:
            return [[[-3.0, -3.0, 4.0]]]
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
                "onnxruntime_version": "1.20.1",
            }
        ),
        encoding="utf-8",
    )
    lm_bin = load_label_map(bin_path)
    assert lm_bin.num_classes == 2
    assert lm_bin.id2label == {0: "SAFE", 1: "UNSAFE"}
    assert lm_bin.class_thresholds == {"UNSAFE": pytest.approx(0.97196)}
    assert lm_bin.padding == "max_length"
    assert lm_bin.onnxruntime_version == "1.20.1"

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


def test_onnx_default_determinism_shapes_1x256_max_length_and_metadata():
    """Assert exact (1, 256) shapes, padding='max_length', and ScreenResult.metadata."""
    label_map = LabelMap(
        id2label={0: "BENIGN", 1: "GENERAL_INJECTION", 2: "TASK_ALIGNED"},
        onnxruntime_version="1.20.1",
    )
    tok = _FakeTokenizer({"ignore": 99, "recommend": 88})
    sess = _FakeOrtSession()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        backend = OnnxBackend(
            label_map=label_map,
            session=sess,
            tokenizer=tok,
            installed_ort_version="1.20.1",
        )
    assert len(caught) == 0  # Matching version -> no warning

    assert isinstance(backend.inference_config, InferenceConfig)
    assert backend.inference_config.padding == "max_length"
    assert backend.inference_config.max_length == 256
    assert backend.inference_config.stride == 128
    assert backend.inference_config.batch_size == 1
    assert backend.inference_config.intra_op_num_threads == 2
    assert backend.inference_config.inter_op_num_threads == 1
    assert backend.inference_config.providers == ("CPUExecutionProvider",)

    guard = Guardrail(
        backend,
        GuardrailPolicy.three_class(general_tau=0.95, task_aligned_tau=0.80),
    )
    result = asyncio.run(guard.screen_text("Short benign German note.\n\nSecond short note."))
    assert result.decision == Decision.ALLOW
    assert tok.last_kwargs["padding"] == "max_length"
    assert tok.last_kwargs["max_length"] == 256
    assert tok.last_kwargs["stride"] == 128
    assert sess.input_shapes == [(1, 256), (1, 256)]
    assert sess.mask_shapes == [(1, 256), (1, 256)]

    # Verify frozen InferenceConfig + onnxruntime version recorded in ScreenResult.metadata
    assert "inference_config" in result.metadata
    cfg = result.metadata["inference_config"]
    assert cfg["padding"] == "max_length"
    assert cfg["max_length"] == 256
    assert cfg["stride"] == 128
    assert cfg["batch_size"] == 1
    assert cfg["intra_op_num_threads"] == 2
    assert cfg["inter_op_num_threads"] == 1
    assert cfg["providers"] == ["CPUExecutionProvider"]
    assert cfg["onnxruntime_version"] == "1.20.1"
    assert result.metadata["onnxruntime_version"] == "1.20.1"


def test_onnx_runtime_version_mismatch_warns_without_raising():
    label_map = LabelMap(
        id2label={0: "BENIGN", 1: "GENERAL_INJECTION", 2: "TASK_ALIGNED"},
        onnxruntime_version="1.20.1",
    )
    tok = _FakeTokenizer({})
    sess = _FakeOrtSession()

    with pytest.warns(RuntimeWarning, match=r"onnxruntime==1\.22\.0.*1\.20\.1"):
        backend = OnnxBackend(
            label_map=label_map,
            session=sess,
            tokenizer=tok,
            installed_ort_version="1.22.0",
        )
    assert backend.inference_config.onnxruntime_version == "1.22.0"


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

    para1 = "one two three four five six"
    para2 = "alpha beta gamma delta recommend zebra"
    policy = GuardrailPolicy.three_class(general_tau=0.95, task_aligned_tau=0.80)
    guard = Guardrail(backend, policy)

    result = asyncio.run(guard.screen_text(f"{para1}\n\n{para2}"))
    assert result.decision == Decision.BLOCK
    assert result.triggered_categories == ["TASK_ALIGNED"]
    assert result.paragraphs_checked == 2
    assert result.windows_checked == 4
    assert backend.last_windows_checked == [2, 2]
    assert sess.input_shapes == [(1, 4), (1, 4), (1, 4), (1, 4)]
    assert result.paragraphs[0].decision == Decision.ALLOW
    assert result.paragraphs[1].decision == Decision.BLOCK
    assert result.paragraphs[1].triggered_categories == ["TASK_ALIGNED"]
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

    scores = asyncio.run(backend.score_texts(["a b c d ignore f g h"]))
    assert 0.45 < scores[0]["GENERAL_INJECTION"] < 0.55

    with pytest.raises(GuardrailConfigError):
        LabelMap(id2label={0: "ONLY_ONE"})
    with pytest.raises(GuardrailConfigError):
        LabelMap(id2label={0: "SAFE", 1: "UNSAFE"}, max_length=16, stride=16)
    with pytest.raises(GuardrailConfigError):
        OnnxBackend(label_map=label_map, session=sess, tokenizer=tok, intra_op_num_threads=0)
    with pytest.raises(GuardrailConfigError):
        InferenceConfig(batch_size=4)
