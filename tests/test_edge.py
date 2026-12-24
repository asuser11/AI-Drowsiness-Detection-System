"""Unit tests for v3.1 Edge Deployment runtime, quantization, offline spool, and container artifacts."""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from drowsiness_detector import parse_args
from edge_runtime import (
    EdgeEyeClassifier,
    EdgeResourceGuard,
    OfflineAlertSpool,
    _normalize_binary_probs,
    build_edge_manifest,
    dequantize_tensor_values,
    quantize_tensor_values,
)


class _FakeArray:
    """Minimal pure-Python stand-in for numpy.ndarray used in headless CI tests."""

    def __init__(self, data, dtype="float32"):
        self.data = list(data)
        self.dtype = dtype

    def reshape(self, *shape):
        return _FakeArray(self.data, dtype=self.dtype)

    def tolist(self):
        return list(self.data)


class QuantizationAndLogitTests(unittest.TestCase):
    def test_quantize_int8_and_uint8_clamping(self):
        q_int8 = quantize_tensor_values([0.0, 128.0, 255.0], scale=1.0, zero_point=-128, dtype_name="int8")
        self.assertEqual(q_int8, [-128, 0, 127])

        q_uint8 = quantize_tensor_values([-10.0, 0.5, 2.0], scale=0.01, zero_point=0, dtype_name="uint8")
        self.assertEqual(q_uint8, [0, 50, 200])

        passthru = quantize_tensor_values([12.5, 240.0], scale=0.004, zero_point=0, dtype_name="float32")
        self.assertEqual(passthru, [12.5, 240.0])

    def test_dequantize_roundtrip(self):
        deq = dequantize_tensor_values([-128, 0, 127], scale=0.5, zero_point=-128, dtype_name="int8")
        self.assertEqual(deq, [0.0, 64.0, 127.5])

        deq_float = dequantize_tensor_values([0.85, 0.15], scale=0.1, zero_point=0, dtype_name="float32")
        self.assertEqual(deq_float, [0.85, 0.15])

    def test_normalize_binary_probs_probabilities_and_logits(self):
        self.assertAlmostEqual(_normalize_binary_probs([0.82, 0.18]), 0.82, places=6)
        self.assertAlmostEqual(_normalize_binary_probs([2.0, 0.0]), 0.880797, places=5)
        self.assertEqual(_normalize_binary_probs([1.4]), 1.0)
        self.assertEqual(_normalize_binary_probs([-0.3]), 0.0)


class EdgeResourceGuardTests(unittest.TestCase):
    def test_adaptive_stride_under_latency_and_thermal_pressure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            thermal_file = Path(tmpdir) / "temp"
            thermal_file.write_text("55000\n", encoding="utf-8")

            guard = EdgeResourceGuard(target_fps=30.0, thermal_throttle_c=78.0, window_size=5, thermal_path=str(thermal_file))
            ok_snap = guard.record_frame_latency(12.0)
            self.assertEqual(ok_snap.recommended_stride, 1)
            self.assertFalse(ok_snap.throttled)
            self.assertEqual(ok_snap.cpu_temp_c, 55.0)

            # Exceeding 33.33ms budget triggers stride increase
            for _ in range(5):
                slow_snap = guard.record_frame_latency(80.0)
            self.assertEqual(slow_snap.recommended_stride, 3)
            self.assertTrue(slow_snap.throttled)

            # Normal latency but hot SoC (>= 78 C) engages thermal stride=2
            thermal_file.write_text("82500\n", encoding="utf-8")
            cool_guard = EdgeResourceGuard(target_fps=30.0, thermal_throttle_c=78.0, window_size=5, thermal_path=str(thermal_file))
            hot_snap = cool_guard.record_frame_latency(10.0)
            self.assertEqual(hot_snap.cpu_temp_c, 82.5)
            self.assertEqual(hot_snap.recommended_stride, 2)
            self.assertTrue(hot_snap.throttled)


class OfflineAlertSpoolTests(unittest.TestCase):
    def test_ring_buffer_bound_and_fifo_retry_drain(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            spool = OfflineAlertSpool(spool_path=str(Path(tmpdir) / "outbox.jsonl"), max_records=10)
            for idx in range(12):
                spool.enqueue({"seq": idx, "level": "L3_CRITICAL_INTERVENTION"})

            # Minimum ring capacity is 10; oldest 2 records (0, 1) evicted cleanly
            self.assertEqual(spool.pending_count(), 10)

            attempts = []

            def flaky_deliver(payload: dict) -> bool:
                attempts.append(payload["seq"])
                return payload["seq"] == 2  # deliver seq=2, fail at seq=3

            first_pass = spool.drain(flaky_deliver)
            self.assertEqual(first_pass, {"sent": 1, "remaining": 9})
            self.assertEqual(attempts, [2, 3])

            delivered_rest = []
            second_pass = spool.drain(lambda p: delivered_rest.append(p["seq"]) is None or True)
            self.assertEqual(second_pass, {"sent": 9, "remaining": 0})
            self.assertEqual(delivered_rest, list(range(3, 12)))
            self.assertEqual(spool.pending_count(), 0)


class MockedEdgeClassifierAndCLITests(unittest.TestCase):
    def test_mocked_tflite_int8_dispatch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_file = Path(tmpdir) / "eye_int8.tflite"
            model_file.write_bytes(b"TFL3MOCK")

            class _FakeInterpreter:
                def __init__(self, model_path: str):
                    self.model_path = model_path
                    self.tensor_val = None

                def allocate_tensors(self):
                    return None

                def get_input_details(self):
                    return [{"index": 0, "shape": (1, 24, 24, 1), "dtype": "int8", "quantization": (1.0, -128)}]

                def get_output_details(self):
                    return [{"index": 1, "dtype": "uint8", "quantization": (1.0 / 255.0, 0)}]

                def set_tensor(self, idx: int, arr):
                    self.tensor_val = arr

                def invoke(self):
                    return None

                def get_tensor(self, idx: int):
                    # 230 / 255 ~= 0.902 P(Closed), 25 / 255 ~= 0.098 P(Open)
                    return _FakeArray([230, 25], dtype="uint8")

            fake_np = types.ModuleType("numpy")
            fake_np.float32 = "float32"
            fake_np.array = lambda data, dtype="float32": _FakeArray(data, dtype=dtype)

            fake_tflite_pkg = types.ModuleType("tflite_runtime")
            fake_tflite_interp = types.ModuleType("tflite_runtime.interpreter")
            fake_tflite_interp.Interpreter = _FakeInterpreter
            fake_tflite_pkg.interpreter = fake_tflite_interp

            with mock.patch.dict(
                sys.modules,
                {
                    "numpy": fake_np,
                    "tflite_runtime": fake_tflite_pkg,
                    "tflite_runtime.interpreter": fake_tflite_interp,
                },
            ):
                clf = EdgeEyeClassifier(str(model_file), runtime="auto")
                self.assertEqual(clf.runtime, "tflite")
                self.assertFalse(clf.rescale_input)
                prob = clf.predict_closed_prob(_FakeArray([128.0] * (24 * 24)))
                self.assertAlmostEqual(prob, 230.0 / 255.0, places=3)

    def test_mocked_onnx_runtime_dispatch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_file = Path(tmpdir) / "eye.onnx"
            model_file.write_bytes(b"ONNXMOCK")

            class _FakeSession:
                def __init__(self, model_path: str, providers=None):
                    self.providers = providers

                def get_inputs(self):
                    return [types.SimpleNamespace(name="eye_gray")]

                def run(self, outputs, feed_dict):
                    self.last_feed = feed_dict
                    return [_FakeArray([0.84, 0.16])]

            fake_ort = types.ModuleType("onnxruntime")
            fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]
            fake_ort.InferenceSession = _FakeSession

            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                clf = EdgeEyeClassifier(str(model_file), runtime="auto")
                self.assertEqual(clf.runtime, "onnx")
                self.assertFalse(clf.rescale_input)
                self.assertAlmostEqual(clf.predict_closed_prob(_FakeArray([100.0] * (24 * 24))), 0.84, places=6)

    def test_build_edge_manifest_and_cli_flags(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            edge_file = Path(tmpdir) / "drowsiness_cnn_int8.tflite"
            edge_file.write_bytes(b"\x00" * 2048)
            manifest = build_edge_manifest(edge_file, runtime_format="tflite", rescaling_embedded=True, total_params=36642)
            self.assertEqual(manifest["model_file"], "drowsiness_cnn_int8.tflite")
            self.assertEqual(manifest["size_bytes"], 2048)
            self.assertEqual(manifest["size_kb"], 2.0)
            self.assertEqual(manifest["input_shape"], [1, 24, 24, 1])
            self.assertEqual(manifest["expected_input_range"], [0, 255])

        args = parse_args(["--edge-runtime", "onnx", "--target-fps", "20", "--outbox-path", "runs/custom_outbox.jsonl"])
        self.assertEqual(args.edge_runtime, "onnx")
        self.assertEqual(args.target_fps, 20.0)
        self.assertEqual(args.outbox_path, "runs/custom_outbox.jsonl")

    def test_container_and_sbc_deployment_files(self):
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("HEALTHCHECK", dockerfile)
        self.assertIn("USER dms", dockerfile)
        self.assertIn("--serve", dockerfile)

        service = (ROOT / "deploy" / "dms-edge.service").read_text(encoding="utf-8")
        self.assertIn("--edge-runtime tflite", service)
        self.assertIn("--outbox-path", service)
        self.assertIn("Restart=always", service)

        installer = ROOT / "deploy" / "install_edge_sbc.sh"
        self.assertTrue(installer.is_file())
        self.assertTrue(os.access(installer, os.X_OK))


if __name__ == "__main__":
    unittest.main()
