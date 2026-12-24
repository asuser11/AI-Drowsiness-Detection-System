"""Real-time Multi-Modal Driver Drowsiness & Safety System (DMS v3.0).

Backwards-compatible with v1/v2 preprocessing & tests:
  - Preserves `_model_has_rescaling_layer(model)` recursive detection
  - Preserves `_preprocess_eye_roi(roi_bgr, size=24, rescale=False)` single-step scaling

v3.0 Upgrades:
  - Pluggable Vision Backend (`auto` prefers MediaPipe 468 Face Mesh + solvePnP Head Pose,
    automatically falling back to OpenCV Haar Cascades if MediaPipe is absent)
  - Bidirectional Day/Night Adaptive Exposure (`adaptive_enhance_gray`: gamma lift + CLAHE
    for dark night drives AND gamma highlight compression for bright sunlight/glare) + `--ir-camera`
  - Personalized human-nature baseline calibration (`--calibrate-frames`) + NHTSA PERCLOS P80
  - Graduated Safety Escalation (`L0_NOMINAL` -> `L3_CRITICAL_INTERVENTION`) with driving context
    (`--speed-kmh`, `--driving-mins`), DriverBehaviorProfiler, and SensorWatchdog fail-safe
  - Zero-hardware headless Scenario Simulator (`--simulate`) & FastAPI server launcher (`--serve`)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

try:
    from .edge_runtime import EdgeEyeClassifier, EdgeResourceGuard, OfflineAlertSpool
    from .fusion import MultimodalFusionEngine, ObservationFrame
    from .safety_rules import SafetyRuleEngine, VehicleContext
    from .telemetry import AsyncTelemetryWriter, SCENARIOS, run_simulation
    from .vision_backend import FaceMeshBackend, adaptive_enhance_gray
except ImportError:
    from edge_runtime import EdgeEyeClassifier, EdgeResourceGuard, OfflineAlertSpool
    from fusion import MultimodalFusionEngine, ObservationFrame
    from safety_rules import SafetyRuleEngine, VehicleContext
    from telemetry import AsyncTelemetryWriter, SCENARIOS, run_simulation
    from vision_backend import FaceMeshBackend, adaptive_enhance_gray

LABELS = ("Closed", "Open")


def _load_haar_cascade(custom_dir: Optional[str], filename: str):
    """Load a Haar cascade from a custom directory or OpenCV's bundled data path."""
    import cv2

    candidates = []
    if custom_dir:
        candidates.append(Path(custom_dir) / filename)
    candidates.append(Path(cv2.data.haarcascades) / filename)
    candidates.append(Path("haar_cascade_files") / filename)

    for path in candidates:
        if path.is_file():
            cascade = cv2.CascadeClassifier(str(path))
            if not cascade.empty():
                return cascade

    raise FileNotFoundError(
        f"Could not load Haar cascade '{filename}'. Searched: "
        + ", ".join(str(c) for c in candidates)
    )


def _init_alarm(alarm_path: Optional[str]):
    """Initialize pygame audio alarm if available and requested."""
    if not alarm_path or not Path(alarm_path).is_file():
        return None
    try:
        from pygame import mixer

        mixer.init()
        return mixer.Sound(alarm_path)
    except Exception as exc:
        print(f"[WARN] Audio alarm disabled ({exc}). Visual alert remains active.")
        return None


def _model_has_rescaling_layer(model) -> bool:
    """Return True if the loaded Keras model already embeds a Rescaling layer."""
    for layer in getattr(model, "layers", ()):
        if type(layer).__name__ == "Rescaling":
            return True
        if getattr(layer, "layers", None) and _model_has_rescaling_layer(layer):
            return True
    return False


def _preprocess_eye_roi(roi_bgr, size: int = 24, rescale: bool = False):
    """Convert BGR eye ROI to (1, size, size, 1) float32 tensor.

    Defaults to raw [0, 255] values because src/train_cnn.py embeds
    layers.Rescaling(1.0 / 255.0) inside the saved model. Pass rescale=True
    only for external models trained without an internal Rescaling layer.
    """
    import cv2
    import numpy as np

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (size, size))
    tensor = resized.astype(np.float32)
    if rescale:
        tensor = tensor / 255.0
    return tensor.reshape(1, size, size, 1)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-Time Multi-Modal Driver Drowsiness & Safety System (v3)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument(
        "--model",
        type=str,
        default="models/drowsiness_cnn.keras",
        help="Optional eye CNN path (.tflite/.onnx/.keras/.h5). MediaPipe mode can run geometry-only if omitted.",
    )
    parser.add_argument(
        "--edge-runtime",
        choices=("auto", "tflite", "onnx", "keras"),
        default="auto",
        help="Edge runtime engine for eye CNN (.tflite/.onnx/.keras, default: auto)",
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        default=30.0,
        help="Target real-time loop FPS for EdgeResourceGuard adaptive stride (default: 30.0)",
    )
    parser.add_argument(
        "--outbox-path",
        type=str,
        default="runs/edge_outbox.jsonl",
        help="Offline L3 fleet alert spool JSONL path (default: runs/edge_outbox.jsonl)",
    )
    parser.add_argument("--backend", choices=("auto", "mediapipe", "haar"), default="auto", help="Facial sensing backend")
    parser.add_argument("--cascades", type=str, default=None, help="Optional Haar cascade XML directory")
    parser.add_argument("--alarm", type=str, default="assets/alarm.wav", help="Optional WAV alert sound path")
    parser.add_argument("--threshold", type=int, default=10, help="Legacy alert threshold compatibility")
    parser.add_argument("--calibrate-frames", type=int, default=45, help="Initial neutral baseline frames (default: 45)")
    parser.add_argument("--speed-kmh", type=float, default=65.0, help="Vehicle speed context for safety rules (km/h)")
    parser.add_argument("--driving-mins", type=float, default=0.0, help="Continuous driving duration (minutes)")
    parser.add_argument("--ir-camera", action="store_true", help="Enable active 850nm Infrared night sensor profile")
    parser.add_argument("--disable-adaptive-lighting", action="store_true", help="Disable auto gamma/CLAHE exposure adjustment")
    parser.add_argument("--save-alert-frame", action="store_true", help="Save alert_frame.jpg on L2/L3 intervention")
    parser.add_argument("--telemetry-out", type=str, default=None, help="Optional JSONL telemetry output file path")
    parser.add_argument("--simulate", choices=SCENARIOS, default=None, help="Run headless multi-sensor simulation")
    parser.add_argument("--json", action="store_true", help="Print simulation output as formatted JSON")
    parser.add_argument("--serve", action="store_true", help="Start FastAPI telemetry & DMS cockpit server")
    parser.add_argument("--port", type=int, default=8000, help="Server port when --serve is set (default: 8000)")
    return parser.parse_args(argv)


def _predict_eye_closed_prob(model, roi_bgr, rescale_input: bool, adaptive_lighting: bool = True, ir_mode: bool = False) -> Optional[float]:
    if model is None or roi_bgr is None or roi_bgr.size == 0:
        return None
    import cv2

    if adaptive_lighting:
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        eq, _ = adaptive_enhance_gray(gray, ir_mode=ir_mode)
        roi_in = cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)
    else:
        roi_in = roi_bgr

    tensor = _preprocess_eye_roi(roi_in, rescale=rescale_input)
    if hasattr(model, "predict_closed_prob"):
        return float(model.predict_closed_prob(tensor))
    if callable(model):
        try:
            probs = model(tensor, training=False)
            if hasattr(probs, "numpy"):
                probs = probs.numpy()
            return float(probs[0][0])
        except TypeError:
            pass
    probs = model.predict(tensor, verbose=0)
    return float(probs[0][0])


def main() -> int:
    args = parse_args()

    if args.simulate:
        summary = run_simulation(scenario=args.simulate, fps=10.0, jsonl_out=args.telemetry_out, speed_kmh=args.speed_kmh)
        if args.json:
            print(json.dumps(summary, indent=2, ensure_ascii=False))
        else:
            print(
                f"[SIMULATION:{summary['scenario']}] frames={summary['total_frames']} | "
                f"avg_score={summary['avg_alertness']} | max_perclos={summary['max_perclos_p80']} | "
                f"final_state={summary['final_state']} ({summary['final_safety_level']})"
            )
        return 0

    if args.serve:
        try:
            import uvicorn
            from server import create_app
        except ImportError as exc:
            print(f"[ERROR] FastAPI/Uvicorn required for --serve mode: {exc}")
            return 1
        uvicorn.run(create_app(), host="0.0.0.0", port=args.port)
        return 0

    import cv2
    import numpy as np

    model_path = Path(args.model)
    model = None
    rescale_input = False
    if model_path.is_file():
        model = EdgeEyeClassifier(str(model_path), runtime=args.edge_runtime)
        rescale_input = bool(model.rescale_input)
        print(f"[INFO] Loaded eye CNN '{model_path}' (runtime={model.runtime}, rescale_input={rescale_input}).")
    else:
        print(f"[WARN] Model '{model_path}' not found; running geometry-only mode if MediaPipe is active.")

    mesh_backend = None
    face_cascade = left_eye_cascade = right_eye_cascade = None

    if args.backend in ("auto", "mediapipe"):
        try:
            mesh_backend = FaceMeshBackend()
            print("[INFO] Using MediaPipe 468 Face Mesh + 3D Head Pose + CNN Fusion.")
        except Exception as exc:
            if args.backend == "mediapipe":
                print(f"[ERROR] MediaPipe backend unavailable: {exc}")
                return 1
            print(f"[WARN] MediaPipe unavailable ({exc}); falling back to OpenCV Haar Cascades.")

    if mesh_backend is None:
        if model is None:
            print("[ERROR] Haar backend requires a trained eye CNN model (--model).")
            return 1
        face_cascade = _load_haar_cascade(args.cascades, "haarcascade_frontalface_alt.xml")
        left_eye_cascade = _load_haar_cascade(args.cascades, "haarcascade_lefteye_2splits.xml")
        right_eye_cascade = _load_haar_cascade(args.cascades, "haarcascade_righteye_2splits.xml")

    alarm_sound = _init_alarm(args.alarm)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open webcam index {args.camera}.")
        return 1

    adaptive_lighting = not args.disable_adaptive_lighting
    fusion = MultimodalFusionEngine(calibration_samples=args.calibrate_frames)
    safety = SafetyRuleEngine()
    vehicle = VehicleContext(
        speed_kmh=args.speed_kmh,
        continuous_driving_min=args.driving_mins,
        ir_camera_active=args.ir_camera,
    )

    telemetry_writer = AsyncTelemetryWriter(args.telemetry_out) if args.telemetry_out else None
    resource_guard = EdgeResourceGuard(target_fps=args.target_fps)
    alert_spool = OfflineAlertSpool(spool_path=args.outbox_path)

    font = cv2.FONT_HERSHEY_SIMPLEX
    t0 = time.monotonic()
    last_alarm_ts = 0.0
    last_snapshot_ts = 0.0
    frame_idx = 0
    frame_stride = 1
    edge_snapshot = None
    outbox_pending = alert_spool.pending_count()
    output_dir = Path.cwd()

    print(f"[INFO] DMS v3.1 running (target_fps={args.target_fps}, edge_runtime={args.edge_runtime}). Press 'q' to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[WARN] Failed to read frame from webcam; stopping.")
                break

            frame_idx += 1
            if frame_stride > 1 and (frame_idx % frame_stride) != 0:
                continue
            t_frame_start = time.monotonic()

            now_sec = time.monotonic() - t0
            height, width = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ambient_luma = float(np.mean(gray))
            high_clip_ratio = float(np.mean(gray >= 245))

            face_present = False
            ear_val = None
            mar_val = 0.0
            cnn_closed_prob = None
            yaw_deg = pitch_deg = roll_deg = 0.0

            if mesh_backend is not None:
                extraction = mesh_backend.process_bgr(frame, use_solvepnp=True, ir_mode=args.ir_camera)
                if extraction is not None:
                    face_present = True
                    ear_val = extraction.avg_ear
                    mar_val = extraction.mar
                    yaw_deg = extraction.head_pose.yaw_deg
                    pitch_deg = extraction.head_pose.pitch_deg
                    roll_deg = extraction.head_pose.roll_deg

                    if model is not None:
                        lx1, ly1, lx2, ly2 = extraction.left_eye_box
                        rx1, ry1, rx2, ry2 = extraction.right_eye_box
                        p_l = _predict_eye_closed_prob(model, frame[ly1:ly2, lx1:lx2], rescale_input, adaptive_lighting, args.ir_camera)
                        p_r = _predict_eye_closed_prob(model, frame[ry1:ry2, rx1:rx2], rescale_input, adaptive_lighting, args.ir_camera)
                        probs_list = [p for p in (p_l, p_r) if p is not None]
                        if probs_list:
                            cnn_closed_prob = sum(probs_list) / len(probs_list)
                        cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (0, 220, 150), 1)
                        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 220, 150), 1)
            else:
                gray_proc, _ = adaptive_enhance_gray(gray, ir_mode=args.ir_camera) if adaptive_lighting else (gray, None)
                faces = face_cascade.detectMultiScale(gray_proc, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
                left_eyes = left_eye_cascade.detectMultiScale(gray_proc, scaleFactor=1.1, minNeighbors=5)
                right_eyes = right_eye_cascade.detectMultiScale(gray_proc, scaleFactor=1.1, minNeighbors=5)
                face_present = len(faces) > 0 or len(left_eyes) > 0 or len(right_eyes) > 0

                probs = []
                for (x, y, w, h) in right_eyes[:1]:
                    p_r = _predict_eye_closed_prob(model, frame[y : y + h, x : x + w], rescale_input, adaptive_lighting, args.ir_camera)
                    if p_r is not None:
                        probs.append(p_r)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 120), 1)
                for (x, y, w, h) in left_eyes[:1]:
                    p_l = _predict_eye_closed_prob(model, frame[y : y + h, x : x + w], rescale_input, adaptive_lighting, args.ir_camera)
                    if p_l is not None:
                        probs.append(p_l)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 120), 1)
                if probs:
                    cnn_closed_prob = sum(probs) / len(probs)

            assessment = fusion.step(
                ObservationFrame(
                    timestamp_sec=now_sec,
                    ear=ear_val,
                    mar=mar_val,
                    cnn_closed_prob=cnn_closed_prob,
                    yaw_deg=yaw_deg,
                    pitch_deg=pitch_deg,
                    roll_deg=roll_deg,
                    ambient_luma=ambient_luma,
                    high_clip_ratio=high_clip_ratio,
                    ir_mode=args.ir_camera,
                    face_present=face_present,
                )
            )
            plan = safety.evaluate(
                assessment,
                ambient_luma=ambient_luma,
                face_present=face_present,
                high_clip_ratio=high_clip_ratio,
                vehicle=vehicle,
            )

            if plan.fleet_alert_dispatch and plan.dispatch_payload:
                outbox_pending = alert_spool.enqueue(plan.dispatch_payload)

            loop_ms = (time.monotonic() - t_frame_start) * 1000.0
            edge_snapshot = resource_guard.record_frame_latency(loop_ms)
            frame_stride = edge_snapshot.recommended_stride

            if telemetry_writer is not None:
                telemetry_writer.write_record(
                    {
                        "assessment": assessment.to_dict(),
                        "safety": plan.to_dict(),
                        "edge": {
                            "stride": frame_stride,
                            "avg_loop_ms": edge_snapshot.avg_loop_ms,
                            "cpu_temp_c": edge_snapshot.cpu_temp_c,
                            "pending_outbox": outbox_pending,
                        },
                    }
                )

            hud_color = (60, 220, 120) if plan.level == "L0_NOMINAL" else (
                (0, 190, 255) if plan.level == "L1_ADVISORY" else (0, 0, 255)
            )
            cv2.rectangle(frame, (0, height - 80), (width, height), (10, 16, 30), thickness=cv2.FILLED)
            cv2.putText(
                frame,
                f"{plan.level} | {assessment.state} | Vigilance: {plan.behavior_profile.vigilance_index}/100 | PERCLOS: {assessment.perclos_p80*100:.1f}%",
                (14, height - 48),
                font,
                0.52,
                hud_color,
                2,
                cv2.LINE_AA,
            )
            ear_txt = f"{assessment.smoothed_ear:.3f}" if assessment.smoothed_ear is not None else "N/A"
            temp_txt = f" | Temp:{edge_snapshot.cpu_temp_c}C" if edge_snapshot.cpu_temp_c is not None else ""
            outbox_txt = f" | Outbox:{outbox_pending}" if outbox_pending > 0 else ""
            cv2.putText(
                frame,
                f"EAR:{ear_txt} | Yaw:{yaw_deg:.1f} Pitch:{pitch_deg:.1f} | {plan.sensor_health.lighting_regime} | Stride:{frame_stride}x{temp_txt}{outbox_txt}",
                (14, height - 18),
                font,
                0.44,
                (220, 230, 245),
                1,
                cv2.LINE_AA,
            )

            if plan.audible_alarm:
                if args.save_alert_frame and (now_sec - last_snapshot_ts) > 2.0:
                    cv2.imwrite(str(output_dir / "alert_frame.jpg"), frame)
                    last_snapshot_ts = now_sec
                if alarm_sound is not None and (now_sec - last_alarm_ts) > 2.0:
                    try:
                        alarm_sound.play()
                        last_alarm_ts = now_sec
                    except Exception:
                        pass
                cv2.rectangle(frame, (0, 0), (width - 1, height - 1), (0, 0, 255), 4)
                cv2.putText(frame, assessment.recommended_action[:62], (16, 36), font, 0.62, (0, 0, 255), 2, cv2.LINE_AA)

            cv2.imshow("AI Drowsiness & DMS Safety v3.1 (Edge Ready)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if mesh_backend is not None:
            mesh_backend.close()
        if telemetry_writer is not None:
            telemetry_writer.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
