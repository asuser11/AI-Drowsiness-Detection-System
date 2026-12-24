"""Comprehensive unit, safety, integration, and latency tests for DMS v3.0 engine."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fusion import MultimodalFusionEngine, ObservationFrame
from head_pose import estimate_head_pose_2d
from perclos import BaselineCalibrator, EMASmoother, TemporalFatigueTracker
from safety_rules import SafetyRuleEngine, VehicleContext
from server import evaluate_payload, simulate_payload
from telemetry import AsyncTelemetryWriter, SCENARIOS, run_simulation
from vision_backend import (
    MP_LEFT_EYE_6,
    MP_MOUTH_6,
    MP_POSE_6,
    MP_RIGHT_EYE_6,
    classify_illumination,
    extract_metrics_from_facemesh,
)


class TestTemporalAndCalibration(unittest.TestCase):
    def test_ema_smoother_ignores_nan_and_inf(self):
        ema = EMASmoother(alpha=0.5)
        self.assertAlmostEqual(ema.update(0.32), 0.32)
        # Flaky sensor glitches must never poison smoothed state
        self.assertAlmostEqual(ema.update(float("nan")), 0.32)
        self.assertAlmostEqual(ema.update(float("inf")), 0.32)
        self.assertAlmostEqual(ema.update(0.28), 0.30)

    def test_baseline_calibrator_adapts_threshold_per_driver(self):
        narrow = BaselineCalibrator(target_samples=20)
        wide = BaselineCalibrator(target_samples=20)
        for _ in range(20):
            narrow.update(ear=0.24, mar=0.10)
            wide.update(ear=0.38, mar=0.10)
        self.assertTrue(narrow.baseline.calibrated)
        self.assertTrue(wide.baseline.calibrated)
        self.assertLess(narrow.baseline.adaptive_ear_threshold, wide.baseline.adaptive_ear_threshold)
        self.assertGreaterEqual(narrow.baseline.adaptive_ear_threshold, 0.16)
        self.assertLessEqual(wide.baseline.adaptive_ear_threshold, 0.25)

    def test_temporal_perclos_blink_and_microsleep(self):
        tracker = TemporalFatigueTracker(window_seconds=10.0, microsleep_ms=500.0)
        # Open baseline (t=0.0..1.0)
        for i in range(11):
            snap = tracker.update(i * 0.1, eyes_closed_p80=False)
        self.assertEqual(snap.perclos_p80, 0.0)
        self.assertFalse(snap.is_microsleep)

        # Normal ~200ms blink (t=1.1, 1.2 closed -> 1.3 open)
        tracker.update(1.1, eyes_closed_p80=True)
        tracker.update(1.2, eyes_closed_p80=True)
        snap_open = tracker.update(1.3, eyes_closed_p80=False)
        self.assertEqual(snap_open.total_blinks, 1)
        self.assertFalse(snap_open.is_microsleep)

        # Sustained microsleep >= 500ms (t=2.0..2.6)
        for k in range(7):
            snap_ms = tracker.update(2.0 + k * 0.1, eyes_closed_p80=True)
        self.assertTrue(snap_ms.is_microsleep)
        self.assertGreaterEqual(snap_ms.current_closure_ms, 500.0)
        self.assertGreater(snap_ms.perclos_p80, 0.25)


class TestHeadPoseAndFaceMesh(unittest.TestCase):
    def test_head_pose_2d_angles(self):
        neutral = estimate_head_pose_2d((200, 200), (300, 200), (250, 236), (250, 270))
        self.assertAlmostEqual(neutral.yaw_deg, 0.0, places=1)
        self.assertAlmostEqual(neutral.roll_deg, 0.0, places=1)

        turned_right = estimate_head_pose_2d((200, 200), (300, 200), (290, 236), (285, 270))
        self.assertGreater(turned_right.yaw_deg, 25.0)
        self.assertGreater(turned_right.yaw_norm, 0.6)

        nod_down = estimate_head_pose_2d((200, 200), (300, 200), (250, 275), (250, 315))
        self.assertLess(nod_down.pitch_deg, -20.0)

    def test_facemesh_468_extraction(self):
        pts = [(0.5, 0.5)] * 468
        # Populate left eye (6 pts)
        left_eye = [(0.30, 0.40), (0.33, 0.37), (0.37, 0.37), (0.40, 0.40), (0.37, 0.43), (0.33, 0.43)]
        for idx, pt in zip(MP_LEFT_EYE_6, left_eye):
            pts[idx] = pt
        # Populate right eye (6 pts)
        right_eye = [(0.60, 0.40), (0.63, 0.37), (0.67, 0.37), (0.70, 0.40), (0.67, 0.43), (0.63, 0.43)]
        for idx, pt in zip(MP_RIGHT_EYE_6, right_eye):
            pts[idx] = pt
        # Mouth (6 pts)
        mouth = [(0.42, 0.72), (0.46, 0.70), (0.54, 0.70), (0.58, 0.72), (0.54, 0.74), (0.46, 0.74)]
        for idx, pt in zip(MP_MOUTH_6, mouth):
            pts[idx] = pt
        # Pose landmarks (note 33 and 263 sit at corners too)
        pose_map = {1: (0.50, 0.54), 152: (0.50, 0.85), 61: (0.42, 0.72), 291: (0.58, 0.72)}
        for idx, pt in pose_map.items():
            pts[idx] = pt

        res = extract_metrics_from_facemesh(pts, frame_width=640, frame_height=480, normalized=True, use_solvepnp=False)
        self.assertGreater(res.avg_ear, 0.4)
        self.assertLess(res.mar, 0.3)
        self.assertLess(res.left_eye_box[0], res.left_eye_box[2])
        self.assertLess(res.right_eye_box[1], res.right_eye_box[3])

        with self.assertRaises(ValueError):
            extract_metrics_from_facemesh(pts[:100])


class TestIlluminationAndSafetyRules(unittest.TestCase):
    def test_illumination_regimes_day_night_glare_ir(self):
        self.assertEqual(classify_illumination(5.0).regime, "PITCH_DARK")
        low = classify_illumination(35.0)
        self.assertEqual(low.regime, "LOW_LIGHT")
        self.assertLess(low.recommended_gamma, 1.0)
        self.assertTrue(low.apply_clahe)

        glare = classify_illumination(225.0, high_clip_ratio=0.4)
        self.assertEqual(glare.regime, "BRIGHT_GLARE")
        self.assertGreater(glare.recommended_gamma, 1.2)

        ir = classify_illumination(35.0, ir_mode=True)
        self.assertEqual(ir.regime, "IR_NIGHT_ACTIVE")
        self.assertEqual(ir.recommended_gamma, 1.0)

    def test_fusion_reweights_under_low_light_and_glare(self):
        engine = MultimodalFusionEngine(calibration_samples=5)
        for i in range(5):
            engine.step(ObservationFrame(timestamp_sec=i * 0.1, ear=0.34, cnn_closed_prob=0.1, ambient_luma=130.0))

        day_res = engine.step(ObservationFrame(timestamp_sec=1.0, ear=0.33, cnn_closed_prob=0.15, ambient_luma=130.0))
        night_res = engine.step(ObservationFrame(timestamp_sec=1.1, ear=0.33, cnn_closed_prob=0.15, ambient_luma=30.0))
        glare_res = engine.step(ObservationFrame(timestamp_sec=1.2, ear=0.33, cnn_closed_prob=0.15, ambient_luma=235.0, high_clip_ratio=0.5))

        self.assertLess(night_res.modality_weights["cnn"], day_res.modality_weights["cnn"])
        self.assertLess(glare_res.modality_weights["cnn"], day_res.modality_weights["cnn"])
        self.assertTrue(night_res.low_light_warning)
        self.assertTrue(glare_res.bright_glare_warning)

    def test_sensor_watchdog_occlusion_and_missing_face_failsafe(self):
        engine = MultimodalFusionEngine(calibration_samples=5)
        rules = SafetyRuleEngine()

        # Occluded dark camera triggers immediate L2 fail-safe alarm
        obs_dark = ObservationFrame(timestamp_sec=0.5, ambient_luma=4.0, face_present=False)
        plan_dark = rules.evaluate(engine.step(obs_dark), ambient_luma=4.0, face_present=False)
        self.assertEqual(plan_dark.sensor_health.diagnostic_code, "CAMERA_OCCLUDED")
        self.assertEqual(plan_dark.level, "L2_ACTIVE_WARNING")
        self.assertTrue(plan_dark.audible_alarm)

        # Missing face under normal light escalates after timeout >= 2.0s
        rules_face = SafetyRuleEngine()
        rules_face.evaluate(engine.step(ObservationFrame(timestamp_sec=1.0, ambient_luma=120.0, face_present=False)), 120.0, False)
        plan_timeout = rules_face.evaluate(
            engine.step(ObservationFrame(timestamp_sec=3.2, ambient_luma=120.0, face_present=False)),
            120.0,
            False,
        )
        self.assertEqual(plan_timeout.sensor_health.diagnostic_code, "NO_FACE_TIMEOUT")
        self.assertEqual(plan_timeout.level, "L2_ACTIVE_WARNING")

    def test_highway_l3_escalation_and_behavior_profiler(self):
        engine = MultimodalFusionEngine(calibration_samples=5, perclos_window_sec=5.0, microsleep_ms=500.0)
        rules = SafetyRuleEngine(highway_speed_kmh=60.0)
        vehicle = VehicleContext(speed_kmh=85.0, continuous_driving_min=135.0)

        for i in range(6):
            engine.step(ObservationFrame(timestamp_sec=i * 0.1, ear=0.34, cnn_closed_prob=0.1))

        # Simulate sustained microsleep closure >= 600ms
        plan = None
        for k in range(8):
            obs = ObservationFrame(timestamp_sec=1.0 + k * 0.1, ear=0.13, cnn_closed_prob=0.95, pitch_deg=-22.0)
            res = engine.step(obs)
            plan = rules.evaluate(res, ambient_luma=125.0, face_present=True, vehicle=vehicle)

        self.assertIsNotNone(plan)
        self.assertEqual(plan.level, "L3_CRITICAL_INTERVENTION")
        self.assertTrue(plan.fleet_alert_dispatch)
        self.assertIsNotNone(plan.dispatch_payload)
        self.assertEqual(plan.behavior_profile.pattern, "MICROSLEEP_HAZARD")
        self.assertLess(plan.behavior_profile.vigilance_index, 95.0)


class TestSimulationAPIAndLatency(unittest.TestCase):
    def test_all_headless_scenarios_and_async_logger(self):
        for sc in SCENARIOS:
            summary = run_simulation(scenario=sc, fps=10.0)
            self.assertGreater(summary["total_frames"], 50)
            if sc == "alert_highway":
                self.assertEqual(summary["final_state"], "Awake")
            elif sc == "gradual_fatigue":
                self.assertGreater(summary["max_perclos_p80"], 0.25)
            elif sc == "microsleep_episode":
                self.assertGreater(summary["critical_microsleep_frames"], 0)
            elif sc == "distracted_phone_glance":
                self.assertGreater(summary["distracted_frames"], 0)
            elif sc == "low_light_degradation":
                self.assertGreater(summary["low_light_frames"], 0)
            elif sc == "bright_glare_sunlight":
                self.assertGreater(summary["bright_glare_frames"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "session.jsonl"
            summary = run_simulation(scenario="gradual_fatigue", jsonl_out=str(out_file))
            self.assertTrue(out_file.is_file())
            lines = out_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), summary["total_frames"])

            # Verify AsyncTelemetryWriter writes reliably without blocking or drops
            async_path = Path(tmp) / "async.jsonl"
            writer = AsyncTelemetryWriter(str(async_path), max_queue=128)
            for idx in range(25):
                self.assertTrue(writer.write_record({"frame": idx, "status": "ok"}))
            writer.close()
            self.assertEqual(writer.dropped_count, 0)
            async_lines = async_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(async_lines), 25)
            self.assertEqual(json.loads(async_lines[-1])["frame"], 24)

    def test_server_handlers(self):
        code, body = evaluate_payload({"timestamp_sec": 0.1, "ear": 0.34, "cnn_closed_prob": 0.1, "speed_kmh": 65})
        self.assertEqual(code, 200)
        self.assertIn("assessment", body)
        self.assertIn("safety", body)

        bad_code, _ = evaluate_payload({"cnn_closed_prob": 1.8})
        self.assertEqual(bad_code, 400)

        sim_code, sim_body = simulate_payload("alert_highway")
        self.assertEqual(sim_code, 200)
        self.assertEqual(sim_body["summary"]["final_state"], "Awake")

    def test_realtime_fusion_submillisecond_latency_sla(self):
        engine = MultimodalFusionEngine(calibration_samples=20)
        rules = SafetyRuleEngine()
        vehicle = VehicleContext(speed_kmh=80.0)

        started = time.perf_counter()
        n_frames = 500
        for i in range(n_frames):
            obs = ObservationFrame(
                timestamp_sec=i * 0.033,
                ear=0.33 if i % 40 else 0.17,
                mar=0.14,
                cnn_closed_prob=0.12 if i % 40 else 0.85,
                yaw_deg=3.0,
                pitch_deg=-1.0,
                ambient_luma=128.0,
            )
            res = engine.step(obs)
            rules.evaluate(res, ambient_luma=128.0, face_present=True, vehicle=vehicle)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        avg_per_frame_ms = elapsed_ms / n_frames
        # Verify real-time DMS overhead stays strictly under 1.0 ms per frame
        self.assertLess(avg_per_frame_ms, 1.0)


if __name__ == "__main__":
    unittest.main()
