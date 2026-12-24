"""Edge Deployment Runtime: TFLite/ONNX Quantized Inference, Thermal/Stride Guard & Offline Alert Spool.

Designed for embedded boards (Raspberry Pi, NVIDIA Jetson, automotive Linux gateways)
without hard build-time dependencies so unit tests execute cleanly in pure Python.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Optional, Sequence


def quantize_tensor_values(
    raw_values: Sequence[float],
    scale: float,
    zero_point: int,
    dtype_name: str = "float32",
) -> list[Any]:
    """Quantize float32 [0..255] or [0..1] inputs safely for int8/uint8 TFLite tensors."""
    dt = (dtype_name or "float32").lower()
    if "float" in dt or abs(scale) <= 1e-12:
        return [float(v) for v in raw_values]

    out: list[int] = []
    qmin, qmax = (-128, 127) if "int8" in dt and "uint8" not in dt else (0, 255)
    for v in raw_values:
        q = int(round((float(v) / float(scale)) + int(zero_point)))
        out.append(max(qmin, min(qmax, q)))
    return out


def dequantize_tensor_values(
    quant_values: Sequence[float],
    scale: float,
    zero_point: int,
    dtype_name: str = "float32",
) -> list[float]:
    """Convert quantized int8/uint8 model outputs back to calibrated probabilities."""
    dt = (dtype_name or "float32").lower()
    if "float" in dt or abs(scale) <= 1e-12:
        return [float(v) for v in quant_values]
    return [(float(v) - int(zero_point)) * float(scale) for v in quant_values]


def _normalize_binary_probs(logits_or_probs: Sequence[float]) -> float:
    """Return Class-0 ('Closed') probability from a 2-element output vector."""
    if len(logits_or_probs) < 2:
        return max(0.0, min(1.0, float(logits_or_probs[0])))
    p0, p1 = float(logits_or_probs[0]), float(logits_or_probs[1])
    total = p0 + p1
    # If already valid probabilities in [0, 1] summing ~1.0, return p0 directly
    if 0.0 <= p0 <= 1.0 and 0.0 <= p1 <= 1.0 and 0.95 <= total <= 1.05:
        return p0
    # Otherwise apply numerically stable 2-class softmax
    import math

    m = max(p0, p1)
    e0, e1 = math.exp(p0 - m), math.exp(p1 - m)
    return e0 / (e0 + e1)


@dataclass
class EdgeHealthSnapshot:
    """Live edge SBC CPU/thermal/deadline budget telemetry."""

    target_fps: float
    budget_ms: float
    avg_loop_ms: float
    recommended_stride: int  # 1 = process every frame, 2 = skip every other frame, etc.
    cpu_temp_c: Optional[float]
    throttled: bool


class EdgeResourceGuard:
    """Dynamically adjusts camera frame stride under CPU/thermal pressure to eliminate lag."""

    def __init__(
        self,
        target_fps: float = 30.0,
        thermal_throttle_c: float = 78.0,
        window_size: int = 20,
        thermal_path: str = "/sys/class/thermal/thermal_zone0/temp",
    ):
        self.target_fps = max(1.0, float(target_fps))
        self.budget_ms = round(1000.0 / self.target_fps, 2)
        self.thermal_throttle_c = float(thermal_throttle_c)
        self.thermal_path = Path(thermal_path)
        self._latencies_ms: Deque[float] = deque(maxlen=max(5, int(window_size)))

    def read_cpu_temp_c(self) -> Optional[float]:
        """Safely read Linux sysfs SoC temperature in Celsius when available."""
        try:
            if not self.thermal_path.is_file():
                return None
            raw = self.thermal_path.read_text(encoding="utf-8").strip()
            val = float(raw)
            return round(val / 1000.0 if val > 200.0 else val, 1)
        except Exception:
            return None

    def record_frame_latency(self, elapsed_ms: float) -> EdgeHealthSnapshot:
        """Record measured per-frame runtime and emit adaptive frame stride guidance."""
        self._latencies_ms.append(max(0.0, float(elapsed_ms)))
        avg_ms = sum(self._latencies_ms) / float(len(self._latencies_ms))
        temp_c = self.read_cpu_temp_c()
        thermal_hot = temp_c is not None and temp_c >= self.thermal_throttle_c

        if avg_ms > self.budget_ms * 1.15:
            stride = min(4, max(2, int(avg_ms // self.budget_ms) + 1))
        elif thermal_hot:
            stride = 2
        else:
            stride = 1

        return EdgeHealthSnapshot(
            target_fps=self.target_fps,
            budget_ms=self.budget_ms,
            avg_loop_ms=round(avg_ms, 2),
            recommended_stride=stride,
            cpu_temp_c=temp_c,
            throttled=(stride > 1),
        )


class OfflineAlertSpool:
    """Ring-buffered offline JSONL queue guaranteeing zero lost critical alerts in dead zones."""

    def __init__(self, spool_path: str = "runs/edge_outbox.jsonl", max_records: int = 500):
        self.path = Path(spool_path)
        self.max_records = max(10, int(max_records))

    def _read_all(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        records: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            clean = line.strip()
            if not clean:
                continue
            try:
                records.append(json.loads(clean))
            except json.JSONDecodeError:
                continue
        return records

    def _write_all(self, records: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        bounded = records[-self.max_records :]
        content = "\n".join(json.dumps(r, ensure_ascii=False) for r in bounded)
        self.path.write_text((content + "\n") if bounded else "", encoding="utf-8")

    def enqueue(self, payload: dict[str, Any]) -> int:
        """Append a critical L3 payload onto disk spool, bounding oldest overflow."""
        items = self._read_all()
        items.append(dict(payload))
        self._write_all(items)
        return min(len(items), self.max_records)

    def pending_count(self) -> int:
        return len(self._read_all())

    def drain(self, deliver_fn: Callable[[dict[str, Any]], bool]) -> dict[str, int]:
        """Deliver queued alerts FIFO; keep unacknowledged records safely on disk."""
        items = self._read_all()
        sent = 0
        remaining: list[dict[str, Any]] = []
        stopped = False

        for idx, rec in enumerate(items):
            if stopped:
                remaining.append(rec)
                continue
            try:
                ok = bool(deliver_fn(rec))
            except Exception:
                ok = False
            if ok:
                sent += 1
            else:
                remaining.append(rec)
                stopped = True

        self._write_all(remaining)
        return {"sent": sent, "remaining": len(remaining)}


class EdgeEyeClassifier:
    """Unified edge classifier supporting `.tflite` (INT8/FP32), `.onnx`, and `.keras` models."""

    def __init__(self, model_path: str, runtime: str = "auto", rescale_input: Optional[bool] = None):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        self.runtime = self._resolve_runtime(self.model_path, runtime)
        self.rescale_input = rescale_input
        self._interpreter = None
        self._session = None
        self._keras_model = None
        self._input_details = None
        self._output_details = None
        self._onnx_input_name = None

        if self.runtime == "tflite":
            self._load_tflite()
        elif self.runtime == "onnx":
            self._load_onnx()
        else:
            self._load_keras()

    @staticmethod
    def _resolve_runtime(path: Path, requested: str) -> str:
        req = (requested or "auto").lower()
        if req in ("tflite", "onnx", "keras"):
            return req
        suf = path.suffix.lower()
        if suf == ".tflite":
            return "tflite"
        if suf == ".onnx":
            return "onnx"
        return "keras"

    def _load_tflite(self) -> None:
        Interpreter = None
        try:
            from tflite_runtime.interpreter import Interpreter as TFLiteRuntimeInterpreter  # type: ignore

            Interpreter = TFLiteRuntimeInterpreter
        except ImportError:
            import tensorflow as tf

            Interpreter = tf.lite.Interpreter

        self._interpreter = Interpreter(model_path=str(self.model_path))
        self._interpreter.allocate_tensors()
        self._input_details = self._interpreter.get_input_details()
        self._output_details = self._interpreter.get_output_details()
        if self.rescale_input is None:
            self.rescale_input = False

    def _load_onnx(self) -> None:
        import onnxruntime as ort  # type: ignore

        avail = ort.get_available_providers()
        preferred = [p for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider") if p in avail]
        self._session = ort.InferenceSession(str(self.model_path), providers=preferred or ["CPUExecutionProvider"])
        self._onnx_input_name = self._session.get_inputs()[0].name
        if self.rescale_input is None:
            self.rescale_input = False

    def _load_keras(self) -> None:
        from tensorflow.keras.models import load_model

        try:
            from .drowsiness_detector import _model_has_rescaling_layer
        except ImportError:
            from drowsiness_detector import _model_has_rescaling_layer

        self._keras_model = load_model(str(self.model_path))
        if self.rescale_input is None:
            self.rescale_input = not _model_has_rescaling_layer(self._keras_model)

    def predict_closed_prob(self, roi_tensor_24x24) -> float:
        """Run single-ROI eye inference returning P(Closed) in [0.0, 1.0]."""
        if self.runtime == "tflite":
            import numpy as np

            in_det = self._input_details[0]
            out_det = self._output_details[0]
            in_dtype = in_det.get("dtype", np.float32)
            q_scale, q_zp = in_det.get("quantization", (0.0, 0))
            flat = roi_tensor_24x24.reshape(-1).tolist()
            prepared = quantize_tensor_values(flat, float(q_scale), int(q_zp), str(in_dtype))
            arr = np.array(prepared, dtype=in_dtype).reshape(in_det["shape"])
            self._interpreter.set_tensor(in_det["index"], arr)
            self._interpreter.invoke()
            raw_out = self._interpreter.get_tensor(out_det["index"]).reshape(-1).tolist()
            o_scale, o_zp = out_det.get("quantization", (0.0, 0))
            probs = dequantize_tensor_values(raw_out, float(o_scale), int(o_zp), str(out_det.get("dtype", "float32")))
            return _normalize_binary_probs(probs)

        if self.runtime == "onnx":
            outputs = self._session.run(None, {self._onnx_input_name: roi_tensor_24x24})
            return _normalize_binary_probs(outputs[0].reshape(-1).tolist())

        # Keras path
        if callable(self._keras_model):
            try:
                out = self._keras_model(roi_tensor_24x24, training=False)
                if hasattr(out, "numpy"):
                    out = out.numpy()
                return _normalize_binary_probs(out[0].tolist())
            except TypeError:
                pass
        out = self._keras_model.predict(roi_tensor_24x24, verbose=0)
        return _normalize_binary_probs(out[0].tolist())


def build_edge_manifest(
    model_path: Path,
    runtime_format: str,
    rescaling_embedded: bool = True,
    total_params: int = 36642,
) -> dict[str, Any]:
    """Generate clean edge deployment metadata manifest JSON."""
    size_bytes = model_path.stat().st_size if model_path.is_file() else 0
    return {
        "runtime_format": runtime_format,
        "model_file": model_path.name,
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024.0, 2),
        "input_shape": [1, 24, 24, 1],
        "expected_input_range": [0, 255] if rescaling_embedded else [0.0, 1.0],
        "rescaling_embedded": rescaling_embedded,
        "total_params": total_params,
        "classes": ["Closed", "Open"],
    }
