"""Multi-class local ONNX Runtime guardrail backend (`[onnx]` optional extra).

Ported and generalized from idea-to-venture-agents:
  master:deploy/guardrail/onnx_engine.py (`LabelMap`, `load_label_map`,
  `ensure_model_files`, `_softmax`, `OnnxGuardrail`)

Determinism defaults (matching the audited v2 ONNX INT8 evaluation):
- `padding="max_length"`, `max_length=256`, `stride=128`, `truncation=True`,
  `return_overflowing_tokens=True`, `batch_size=1` per window
- `intra_op_num_threads=2`, `inter_op_num_threads=1`, `providers=("CPUExecutionProvider",)`
- Exposed via a frozen `InferenceConfig` dataclass and recorded (alongside the
  installed `onnxruntime` version) in `ScreenResult.metadata`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import shutil
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from retrieved_guardrail.backends.base import ClassScores
from retrieved_guardrail.errors import GuardrailConfigError

logger = logging.getLogger(__name__)


def get_installed_onnxruntime_version() -> str | None:
    """Return installed `onnxruntime.__version__`, or None if onnxruntime is not installed."""
    try:
        import onnxruntime as ort

        return str(getattr(ort, "__version__", "") or "") or None
    except ImportError:
        return None


@dataclass(frozen=True)
class InferenceConfig:
    """Frozen ONNX inference and tokenization contract for deterministic scoring."""

    padding: str = "max_length"
    max_length: int = 256
    stride: int = 128
    truncation: bool = True
    return_overflowing_tokens: bool = True
    batch_size: int = 1
    intra_op_num_threads: int = 2
    inter_op_num_threads: int = 1
    providers: tuple[str, ...] = ("CPUExecutionProvider",)
    onnxruntime_version: str | None = None

    def __post_init__(self) -> None:
        if self.max_length <= 0:
            raise GuardrailConfigError("max_length must be > 0")
        if self.stride < 0 or self.stride >= self.max_length:
            raise GuardrailConfigError("stride must satisfy 0 <= stride < max_length")
        if self.batch_size != 1:
            raise GuardrailConfigError(
                f"batch_size must be 1 for deterministic per-window inference, got {self.batch_size}"
            )
        if self.intra_op_num_threads <= 0:
            raise GuardrailConfigError("intra_op_num_threads must be > 0")
        if self.inter_op_num_threads <= 0:
            raise GuardrailConfigError("inter_op_num_threads must be > 0")
        if not self.providers:
            raise GuardrailConfigError("providers must be a non-empty sequence")

    def to_dict(self) -> dict[str, Any]:
        return {
            "padding": self.padding,
            "max_length": self.max_length,
            "stride": self.stride,
            "truncation": self.truncation,
            "return_overflowing_tokens": self.return_overflowing_tokens,
            "batch_size": self.batch_size,
            "intra_op_num_threads": self.intra_op_num_threads,
            "inter_op_num_threads": self.inter_op_num_threads,
            "providers": list(self.providers),
            "onnxruntime_version": self.onnxruntime_version,
        }


@dataclass(frozen=True)
class LabelMap:
    """Model label schema and token-windowing configuration."""

    id2label: dict[int, str]
    max_length: int = 256
    stride: int = 128
    padding: str = "max_length"
    temperature: float = 1.0
    chunk_aggregation: str = "max"
    onnx_file: str = "model_int8.onnx"
    onnxruntime_version: str | None = None
    class_thresholds: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.id2label) < 2:
            raise GuardrailConfigError(
                f"label_map must define at least 2 classes, got {len(self.id2label)}"
            )
        expected_ids = set(range(len(self.id2label)))
        if set(self.id2label.keys()) != expected_ids:
            raise GuardrailConfigError(
                f"label_map id2label keys must be contiguous 0..{len(self.id2label) - 1}, "
                f"got {sorted(self.id2label.keys())}"
            )
        if self.max_length <= 0:
            raise GuardrailConfigError("max_length must be > 0")
        if self.stride < 0 or self.stride >= self.max_length:
            raise GuardrailConfigError("stride must satisfy 0 <= stride < max_length")
        if self.temperature <= 0:
            raise GuardrailConfigError("temperature must be > 0")
        if self.chunk_aggregation not in ("max", "mean"):
            raise GuardrailConfigError(
                f"Unsupported chunk_aggregation={self.chunk_aggregation!r}; expected 'max' or 'mean'"
            )

    @property
    def num_classes(self) -> int:
        return len(self.id2label)


def load_label_map(path: Path) -> LabelMap:
    """Load an arbitrary-size `label_map.json` (binary or multi-class)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_id2label = data.get("id2label")
    if not isinstance(raw_id2label, dict) or not raw_id2label:
        raise GuardrailConfigError(f"label_map at {path} is missing a non-empty 'id2label' object")

    id2label = {int(k): str(v) for k, v in raw_id2label.items()}
    raw_thresholds = data.get("class_thresholds")
    class_thresholds: dict[str, float] = {}
    if isinstance(raw_thresholds, dict):
        class_thresholds = {str(k): float(v) for k, v in raw_thresholds.items()}
    elif "tau_fpr5_int8" in data and len(id2label) == 2:
        score_index = int(data.get("score_index", 1))
        if score_index in id2label:
            class_thresholds = {id2label[score_index]: float(data["tau_fpr5_int8"])}

    raw_ort_ver = data.get("onnxruntime_version")
    ort_ver = str(raw_ort_ver).strip() if raw_ort_ver else None

    return LabelMap(
        id2label=id2label,
        max_length=int(data.get("max_length", 256)),
        stride=int(data.get("stride", 128)),
        padding=str(data.get("padding", "max_length")),
        temperature=float(data.get("temperature", 1.0)),
        chunk_aggregation=str(data.get("chunk_aggregation", "max")).lower(),
        onnx_file=str(data.get("onnx_file", "model_int8.onnx")),
        onnxruntime_version=ort_ver,
        class_thresholds=class_thresholds,
    )


def ensure_model_files(
    *,
    repo_id: str,
    variant: str,
    cache_dir: Path,
    bundled_label_map: Path | None = None,
    onnx_file: str = "model_int8.onnx",
) -> Path:
    """Download ONNX weights and tokenizer from Hugging Face Hub if not cached locally."""
    target = cache_dir / variant
    onnx_path = target / onnx_file
    if not onnx_path.is_file():
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "huggingface_hub is required to download ONNX models. "
                "Install with `pip install retrieved-guardrail[onnx]`."
            ) from exc

        cache_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=[f"{variant}/*"],
            local_dir=str(cache_dir),
        )
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found at {onnx_path}")

    label_map_path = target / "label_map.json"
    if not label_map_path.is_file() and bundled_label_map and bundled_label_map.is_file():
        shutil.copy2(bundled_label_map, label_map_path)
    return target


def _softmax_vector(logits: Sequence[float], *, temperature: float = 1.0) -> list[float]:
    scaled = [float(v) / temperature for v in logits]
    peak = max(scaled)
    exps = [math.exp(v - peak) for v in scaled]
    total = sum(exps) or 1.0
    return [v / total for v in exps]


def _extract_first_row_logits(raw_output: Any) -> list[float]:
    """Normalize ORT output (numpy ndarray or nested Python list) to a 1-D logit list."""
    data = raw_output.tolist() if hasattr(raw_output, "tolist") else raw_output
    if isinstance(data, list) and data and isinstance(data[0], list):
        return [float(x) for x in data[0]]
    if isinstance(data, list):
        return [float(x) for x in data]
    raise ValueError(f"Unexpected ONNX output shape: {type(raw_output)!r}")


class OnnxBackend:
    """Multi-class CPU ONNX Runtime backend implementing `GuardrailBackend`.

    Token sliding windows (`padding="max_length"`, `max_length=256`, `stride=128`,
    `batch_size=1`) are computed independently for every item in `score_texts(texts)`,
    preserving paragraph isolation and matching audited INT8 calibration.
    """

    def __init__(
        self,
        model_dir: Path | str | None = None,
        *,
        label_map: LabelMap | None = None,
        session: Any | None = None,
        tokenizer: Any | None = None,
        padding: str | None = None,
        intra_op_num_threads: int = 2,
        inter_op_num_threads: int = 1,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        model_id: str | None = None,
        installed_ort_version: str | None = None,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else None

        if label_map is not None:
            self.label_map = label_map
        elif self.model_dir is not None:
            self.label_map = load_label_map(self.model_dir / "label_map.json")
        else:
            raise GuardrailConfigError("Either model_dir or label_map must be provided")

        detected_ort = (
            installed_ort_version
            if installed_ort_version is not None
            else get_installed_onnxruntime_version()
        )

        self.inference_config = InferenceConfig(
            padding=padding if padding is not None else self.label_map.padding,
            max_length=self.label_map.max_length,
            stride=self.label_map.stride,
            truncation=True,
            return_overflowing_tokens=True,
            batch_size=1,
            intra_op_num_threads=intra_op_num_threads,
            inter_op_num_threads=inter_op_num_threads,
            providers=tuple(providers),
            onnxruntime_version=detected_ort,
        )
        self.intra_op_num_threads = self.inference_config.intra_op_num_threads
        self.inter_op_num_threads = self.inference_config.inter_op_num_threads
        self.providers = self.inference_config.providers

        # Warn (never error) on ONNX Runtime version mismatch because dynamic INT8
        # scores can shift across runtimes and padding modes.
        expected_ort = self.label_map.onnxruntime_version
        if expected_ort and detected_ort and expected_ort != detected_ort:
            msg = (
                f"Installed onnxruntime=={detected_ort} differs from model label_map "
                f"onnxruntime_version=={expected_ort}. Dynamic INT8 scores can shift "
                f"between runtimes and padding modes; re-verify thresholds if needed."
            )
            logger.warning(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            if self.model_dir is None:
                raise GuardrailConfigError("model_dir is required when tokenizer is not injected")
            try:
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise ImportError(
                    "transformers is required for OnnxBackend. "
                    "Install with `pip install retrieved-guardrail[onnx]`."
                ) from exc
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))

        if session is not None:
            self.session = session
        else:
            if self.model_dir is None:
                raise GuardrailConfigError("model_dir is required when session is not injected")
            onnx_path = self.model_dir / self.label_map.onnx_file
            if not onnx_path.is_file():
                raise FileNotFoundError(f"ONNX model file not found: {onnx_path}")
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise ImportError(
                    "onnxruntime is required for OnnxBackend. "
                    "Install with `pip install retrieved-guardrail[onnx]`."
                ) from exc

            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = self.inference_config.intra_op_num_threads
            sess_options.inter_op_num_threads = self.inference_config.inter_op_num_threads
            self.session = ort.InferenceSession(
                str(onnx_path),
                sess_options=sess_options,
                providers=list(self.inference_config.providers),
            )

        self._input_names = {inp.name for inp in self.session.get_inputs()}
        self._output_name = self.session.get_outputs()[0].name
        self.model_id = model_id or (
            f"{self.model_dir.name}/{self.label_map.onnx_file}"
            if self.model_dir is not None
            else f"onnx/{self.label_map.onnx_file}"
        )
        self.last_windows_checked: list[int] = []
        self.last_metadata: dict[str, Any] = {
            "inference_config": self.inference_config.to_dict(),
            "onnxruntime_version": self.inference_config.onnxruntime_version,
        }

    def _to_feed_tensor(self, row: Sequence[int]) -> Any:
        try:
            import numpy as np

            return np.asarray([row], dtype=np.int64)
        except ImportError:
            return [list(row)]

    def _windows(self, text: str) -> list[dict[str, Any]]:
        """Tokenize one paragraph into fixed-shape `(1, max_length)` overlapping windows."""
        cfg = self.inference_config
        enc = self.tokenizer(
            text or "",
            truncation=cfg.truncation,
            max_length=cfg.max_length,
            return_overflowing_tokens=cfg.return_overflowing_tokens,
            stride=cfg.stride,
            padding=cfg.padding,
        )
        input_ids_list = enc["input_ids"]
        attn_list = enc["attention_mask"]
        token_types_list = enc.get("token_type_ids")

        windows: list[dict[str, Any]] = []
        for idx in range(len(input_ids_list)):
            feed: dict[str, Any] = {
                "input_ids": self._to_feed_tensor(input_ids_list[idx]),
                "attention_mask": self._to_feed_tensor(attn_list[idx]),
            }
            if token_types_list is not None and "token_type_ids" in self._input_names:
                feed["token_type_ids"] = self._to_feed_tensor(token_types_list[idx])
            windows.append(feed)
        return windows

    def score_one_sync(self, text: str) -> tuple[ClassScores, int]:
        """Score one text segment across its internal token windows (`batch_size=1`)."""
        windows = self._windows(text)
        if not windows:
            return ({label: 0.0 for label in self.label_map.id2label.values()}, 0)

        window_probs: list[list[float]] = []
        for feed in windows:
            ort_inputs = {k: v for k, v in feed.items() if k in self._input_names}
            raw_out = self.session.run([self._output_name], ort_inputs)[0]
            logits = _extract_first_row_logits(raw_out)
            if len(logits) != self.label_map.num_classes:
                raise ValueError(
                    f"ONNX output class count ({len(logits)}) does not match "
                    f"label_map ({self.label_map.num_classes})"
                )
            probs = _softmax_vector(logits, temperature=self.label_map.temperature)
            window_probs.append(probs)

        agg: ClassScores = {}
        for cls_idx, label in self.label_map.id2label.items():
            col = [row[cls_idx] for row in window_probs]
            if self.label_map.chunk_aggregation == "mean":
                agg[label] = sum(col) / len(col)
            else:
                agg[label] = max(col)
        return agg, len(windows)

    def score_texts_sync(self, texts: list[str]) -> list[ClassScores]:
        scores: list[ClassScores] = []
        win_counts: list[int] = []
        for text in texts:
            class_scores, n_win = self.score_one_sync(text)
            scores.append(class_scores)
            win_counts.append(n_win)
        self.last_windows_checked = win_counts
        self.last_metadata = {
            "inference_config": self.inference_config.to_dict(),
            "onnxruntime_version": self.inference_config.onnxruntime_version,
        }
        return scores

    async def score_texts(self, texts: list[str]) -> list[ClassScores]:
        return await asyncio.to_thread(self.score_texts_sync, list(texts))

    async def health(self) -> str:
        return "ready" if self.session is not None else "unavailable"
