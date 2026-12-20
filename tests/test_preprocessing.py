"""Unit tests verifying single-step pixel scaling between training and inference."""

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from drowsiness_detector import _model_has_rescaling_layer, _preprocess_eye_roi


class Rescaling:
    """Stand-in mimicking Keras Rescaling layer class name."""


class Conv2D:
    """Stand-in mimicking non-rescaling Keras layer."""


class _FakeModel:
    def __init__(self, layers):
        self.layers = layers


class _FakeArray:
    """Minimal float32 array stub for dependency-free unit testing in CI."""

    def __init__(self, values):
        self.values = list(values)
        self.shape = (len(self.values),)

    def astype(self, _dtype):
        return _FakeArray([float(v) for v in self.values])

    def __truediv__(self, scalar):
        return _FakeArray([v / scalar for v in self.values])

    def reshape(self, *shape):
        out = _FakeArray(self.values)
        out.shape = shape
        return out


class TestPreprocessingScaling(unittest.TestCase):
    def test_detects_direct_rescaling_layer(self):
        model = _FakeModel([Conv2D(), Rescaling()])
        self.assertTrue(_model_has_rescaling_layer(model))

    def test_detects_nested_rescaling_layer(self):
        inner = _FakeModel([Rescaling()])
        outer = _FakeModel([Conv2D(), inner])
        self.assertTrue(_model_has_rescaling_layer(outer))

    def test_returns_false_without_rescaling_layer(self):
        model = _FakeModel([Conv2D()])
        self.assertFalse(_model_has_rescaling_layer(model))

    def _run_preprocess(self, raw_values, rescale=None):
        fake_cv2 = types.SimpleNamespace(
            COLOR_BGR2GRAY=6,
            cvtColor=lambda img, _code: img,
            resize=lambda img, _size: img,
        )
        fake_np = types.SimpleNamespace(float32=float)
        with mock.patch.dict(sys.modules, {"cv2": fake_cv2, "numpy": fake_np}):
            if rescale is None:
                return _preprocess_eye_roi(_FakeArray(raw_values), size=2)
            return _preprocess_eye_roi(_FakeArray(raw_values), size=2, rescale=rescale)

    def test_default_keeps_raw_0_255_range_for_embedded_rescaling(self):
        out = self._run_preprocess([0, 127, 255, 64])
        self.assertEqual(out.shape, (1, 2, 2, 1))
        self.assertEqual(out.values, [0.0, 127.0, 255.0, 64.0])

    def test_explicit_rescale_normalizes_to_0_1_once(self):
        out = self._run_preprocess([0, 255, 127.5, 51], rescale=True)
        self.assertEqual(out.shape, (1, 2, 2, 1))
        for got, exp in zip(out.values, [0.0, 1.0, 0.5, 0.2]):
            self.assertAlmostEqual(got, exp, places=6)


if __name__ == "__main__":
    unittest.main()
