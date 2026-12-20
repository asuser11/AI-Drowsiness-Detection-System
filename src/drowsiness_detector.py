"""Real-time Driver Drowsiness Detection (Desktop OpenCV + CNN/Keras).

Fixes all syntax, typo, and variable-name bugs present in the draft Chapter 5
code listing of the original B.Tech report:
  - Fixed `import cy2` -> `import cv2` and `import numgy` -> `import numpy`
  - Fixed `Cascadeclassifier` -> `CascadeClassifier` and `CV2` -> `cv2`
  - Properly unpacks `ret, frame = cap.read()`
  - Uses consistent variable names (`r_eye` / `l_eye`) for grayscale, resize,
    scaling, reshape, and prediction (avoids double-normalizing models trained
    by src/train_cnn.py, which embed layers.Rescaling(1.0 / 255.0))
  - Removes duplicate `VideoCapture(0)` re-opening bug
  - Handles missing Haar cascades, model file, or audio alarm gracefully
  - Uses `os.path.join` for cross-platform Windows/Linux paths
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional

from metrics import update_drowsiness_score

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time Driver Drowsiness Detection")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument(
        "--model",
        type=str,
        default="models/drowsiness_cnn.keras",
        help="Path to trained Keras CNN model (.keras or .h5)",
    )
    parser.add_argument(
        "--cascades",
        type=str,
        default=None,
        help="Optional directory containing Haar cascade XML files",
    )
    parser.add_argument(
        "--alarm",
        type=str,
        default="assets/alarm.wav",
        help="Optional path to WAV alert sound",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=10,
        help="Consecutive closed-eye score threshold to trigger alarm (default: 10)",
    )
    parser.add_argument(
        "--save-alert-frame",
        action="store_true",
        help="Save snapshot to alert_frame.jpg when alarm triggers",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        print(
            f"[ERROR] Trained model not found at '{model_path}'.\n"
            "Train one first with:\n"
            "  python src/train_cnn.py --data_dir data/eyes --output models/drowsiness_cnn.keras"
        )
        return 1

    # Lazy imports so `--help` and pure-Python unit tests run without heavy deps
    import cv2
    import numpy as np
    from tensorflow.keras.models import load_model

    face_cascade = _load_haar_cascade(args.cascades, "haarcascade_frontalface_alt.xml")
    left_eye_cascade = _load_haar_cascade(args.cascades, "haarcascade_lefteye_2splits.xml")
    right_eye_cascade = _load_haar_cascade(args.cascades, "haarcascade_righteye_2splits.xml")

    model = load_model(str(model_path))
    has_internal_rescaling = _model_has_rescaling_layer(model)
    rescale_input = not has_internal_rescaling
    if has_internal_rescaling:
        print("[INFO] Model embeds Rescaling layer; feeding raw [0, 255] float32 eye ROIs.")
    else:
        print("[INFO] No Rescaling layer detected; normalizing eye ROIs to [0, 1].")
    alarm_sound = _init_alarm(args.alarm)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open webcam index {args.camera}.")
        return 1

    font = cv2.FONT_HERSHEY_COMPLEX_SMALL
    score = 0
    thickness = 2
    last_alarm_ts = 0.0
    output_dir = Path.cwd()

    print("[INFO] Drowsiness detector running. Press 'q' to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[WARN] Failed to read frame from webcam; stopping.")
                break

            height, width = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60),
            )
            left_eyes = left_eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
            right_eyes = right_eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (100, 100, 100), 1)

            right_pred = None
            for (x, y, w, h) in right_eyes:
                r_eye = frame[y : y + h, x : x + w]
                if r_eye.size == 0:
                    continue
                probs = model.predict(_preprocess_eye_roi(r_eye, rescale=rescale_input), verbose=0)
                right_pred = int(np.argmax(probs[0]))
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 120), 1)
                break

            left_pred = None
            for (x, y, w, h) in left_eyes:
                l_eye = frame[y : y + h, x : x + w]
                if l_eye.size == 0:
                    continue
                probs = model.predict(_preprocess_eye_roi(l_eye, rescale=rescale_input), verbose=0)
                left_pred = int(np.argmax(probs[0]))
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 120), 1)
                break

            both_closed = right_pred == 0 and left_pred == 0
            score = update_drowsiness_score(score, both_closed)

            status_label = LABELS[0] if both_closed else LABELS[1]
            if right_pred is None and left_pred is None:
                status_label = "No Eyes"

            # Bottom HUD bar
            cv2.rectangle(frame, (0, height - 50), (260, height), (0, 0, 0), thickness=cv2.FILLED)
            cv2.putText(
                frame,
                f"{status_label}",
                (10, height - 18),
                font,
                1,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Score: {score}",
                (130, height - 18),
                font,
                1,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            if score > args.threshold:
                if args.save_alert_frame:
                    cv2.imwrite(str(output_dir / "alert_frame.jpg"), frame)

                now = time.monotonic()
                if alarm_sound is not None and (now - last_alarm_ts) > 2.0:
                    try:
                        alarm_sound.play()
                        last_alarm_ts = now
                    except Exception:
                        pass

                thickness = thickness + 2 if thickness < 16 else 2
                cv2.rectangle(frame, (0, 0), (width, height), (0, 0, 255), thickness)
                cv2.putText(
                    frame,
                    "DROWSINESS ALERT - TAKE A BREAK",
                    (12, 32),
                    font,
                    1,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("AI Drowsiness Detection System", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
