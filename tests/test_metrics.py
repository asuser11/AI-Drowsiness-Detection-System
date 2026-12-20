"""Unit tests for core drowsiness metrics and alertness scoring."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from metrics import (
    evaluate_alertness,
    eye_aspect_ratio,
    mouth_aspect_ratio,
    rgb_to_grayscale_value,
    update_drowsiness_score,
)


class TestMetrics(unittest.TestCase):
    def test_grayscale_bt601(self):
        # Pure white and black
        self.assertAlmostEqual(rgb_to_grayscale_value(255, 255, 255), 255.0, places=3)
        self.assertAlmostEqual(rgb_to_grayscale_value(0, 0, 0), 0.0, places=3)
        # ITU-R BT.601 weights
        self.assertAlmostEqual(rgb_to_grayscale_value(100, 150, 200), 100 * 0.299 + 150 * 0.587 + 200 * 0.114, places=3)

    def test_eye_aspect_ratio_open_vs_closed(self):
        open_eye = [(0, 0), (1, 1.0), (2, 1.0), (3, 0), (2, -1.0), (1, -1.0)]
        closed_eye = [(0, 0), (1, 0.1), (2, 0.1), (3, 0), (2, -0.1), (1, -0.1)]
        self.assertGreater(eye_aspect_ratio(open_eye), 0.5)
        self.assertLess(eye_aspect_ratio(closed_eye), 0.15)

    def test_eye_aspect_ratio_invalid_count(self):
        with self.assertRaises(ValueError):
            eye_aspect_ratio([(0, 0), (1, 1)])

    def test_mouth_aspect_ratio_yawn_vs_closed(self):
        neutral_mouth = [(0, 0), (1, 0.1), (2, 0.1), (4, 0), (2, -0.1), (1, -0.1)]
        yawn_mouth = [(0, 0), (1, 1.5), (2, 1.5), (4, 0), (2, -1.5), (1, -1.5)]
        self.assertLess(mouth_aspect_ratio(neutral_mouth), 0.2)
        self.assertGreater(mouth_aspect_ratio(yawn_mouth), 0.6)

    def test_evaluate_alertness_states(self):
        awake = evaluate_alertness(eye_openness=0.35, mouth_activity=0.05, head_yaw_abs=0.1, head_pitch_abs=0.1)
        self.assertEqual(awake.state, "Awake")
        self.assertGreaterEqual(awake.score, 8.0)

        drowsy = evaluate_alertness(eye_openness=0.14, mouth_activity=0.2, consecutive_closed_frames=12, alarm_frame_threshold=10)
        self.assertEqual(drowsy.state, "Drowsy")
        self.assertLess(drowsy.score, 3.0)

        distracted = evaluate_alertness(eye_openness=0.32, mouth_activity=0.0, head_yaw_abs=0.95)
        self.assertEqual(distracted.state, "Distracted")

    def test_update_drowsiness_score_bounds(self):
        self.assertEqual(update_drowsiness_score(0, both_eyes_closed=False), 0)
        self.assertEqual(update_drowsiness_score(0, both_eyes_closed=True), 1)
        self.assertEqual(update_drowsiness_score(30, both_eyes_closed=True, max_score=30), 30)


if __name__ == "__main__":
    unittest.main()
