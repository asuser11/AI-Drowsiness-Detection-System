"""Pluggable Vision Backend: MediaPipe 468 Face Mesh + Bidirectional Day/Night Adaptive Exposure.

Handles BOTH dark cabin / nighttime driving (`LOW_LIGHT` gamma lift + CLAHE) AND
harsh sunlight / headlight washout (`BRIGHT_GLARE` gamma compression + soft CLAHE),
plus optional 850nm Infrared (`ir_mode=True`) sensor metadata cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

try:
    from .head_pose import HeadPose, estimate_head_pose_2d, estimate_head_pose_pnp
    from .metrics import eye_aspect_ratio, mouth_aspect_ratio
except ImportError:
    from head_pose import HeadPose, estimate_head_pose_2d, estimate_head_pose_pnp
    from metrics import eye_aspect_ratio, mouth_aspect_ratio

Point2D = Tuple[float, float]

# Standard MediaPipe 468 Face Mesh indices
MP_LEFT_EYE_6 = (33, 160, 158, 133, 153, 144)
MP_RIGHT_EYE_6 = (362, 385, 387, 263, 373, 380)
MP_MOUTH_6 = (78, 81, 311, 308, 402, 178)
# Pose order matches head_pose.CANONICAL_FACE_3D:
# Nose tip (1), Chin (152), Left eye outer (33), Right eye outer (263), Left mouth (61), Right mouth (291)
MP_POSE_6 = (1, 152, 33, 263, 61, 291)


@dataclass
class LightingCondition:
    """Classified cabin illumination profile driving exposure correction & fusion trust."""

    regime: str  # "PITCH_DARK", "LOW_LIGHT", "OPTIMAL", "BRIGHT_GLARE", "IR_NIGHT_ACTIVE"
    mean_luma: float
    clipped_ratio: float
    recommended_gamma: float
    apply_clahe: bool
    clahe_clip_limit: float


def classify_illumination(
    mean_luma: float,
    high_clip_ratio: float = 0.0,
    ir_mode: bool = False,
) -> LightingCondition:
    """Classify frame illumination across pitch-black, low-light, optimal, and harsh glare."""
    luma = float(mean_luma)
    clip = float(high_clip_ratio)

    if ir_mode:
        # 850nm active IR remains high-contrast even when visible light is near zero
        if luma < 8.0:
            return LightingCondition("PITCH_DARK", luma, clip, 0.50, True, 2.5)
        return LightingCondition("IR_NIGHT_ACTIVE", luma, clip, 1.0, True, 1.8)

    if luma < 12.0:
        return LightingCondition("PITCH_DARK", luma, clip, 0.45, True, 2.8)
    if luma < 60.0:
        return LightingCondition("LOW_LIGHT", luma, clip, 0.58, True, 2.5)
    if luma > 210.0 or clip > 0.35:
        return LightingCondition("BRIGHT_GLARE", luma, clip, 1.65, True, 1.5)
    return LightingCondition("OPTIMAL", luma, clip, 1.0, False, 1.2)


_GAMMA_LUTS: dict[float, Any] = {}
_CLAHE_CACHE: dict[Tuple[float, Tuple[int, int]], Any] = {}


def enhance_low_light_gray(gray_frame, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)):
    """Apply cached OpenCV CLAHE histogram equalization without per-frame object allocation."""
    import cv2

    key = (round(float(clip_limit), 2), tuple(tile_grid_size))
    clahe = _CLAHE_CACHE.get(key)
    if clahe is None:
        clahe = cv2.createCLAHE(clipLimit=key[0], tileGridSize=key[1])
        _CLAHE_CACHE[key] = clahe
    return clahe.apply(gray_frame)


def adaptive_enhance_gray(gray_frame, ir_mode: bool = False):
    """Automatically normalize exposure across dark night scenes and bright daylight glare."""
    import cv2
    import numpy as np

    mean_luma = float(np.mean(gray_frame))
    clipped_ratio = float(np.mean(gray_frame >= 245))
    cond = classify_illumination(mean_luma, high_clip_ratio=clipped_ratio, ir_mode=ir_mode)

    corrected = gray_frame
    gamma_key = round(cond.recommended_gamma, 2)
    if abs(gamma_key - 1.0) > 1e-3:
        inv_table = _GAMMA_LUTS.get(gamma_key)
        if inv_table is None:
            inv_table = np.array(
                [((i / 255.0) ** gamma_key) * 255.0 for i in range(256)],
                dtype=np.uint8,
            )
            _GAMMA_LUTS[gamma_key] = inv_table
        corrected = cv2.LUT(gray_frame, inv_table)

    if cond.apply_clahe:
        corrected = enhance_low_light_gray(corrected, clip_limit=cond.clahe_clip_limit)

    return corrected, cond


@dataclass
class FaceMeshExtraction:
    """Extracted geometric cues and optional eye bounding boxes from a 468-point mesh."""

    left_ear: float
    right_ear: float
    avg_ear: float
    mar: float
    head_pose: HeadPose
    left_eye_box: Tuple[int, int, int, int]
    right_eye_box: Tuple[int, int, int, int]


def _clamp_box(pts: Sequence[Point2D], width: int, height: int, pad: float = 0.28) -> Tuple[int, int, int, int]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    span = max(x_max - x_min, y_max - y_min, 12.0)
    margin = span * pad
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    half = 0.5 * span + margin
    x1 = max(0, int(round(cx - half)))
    y1 = max(0, int(round(cy - half)))
    x2 = min(width, int(round(cx + half)))
    y2 = min(height, int(round(cy + half)))
    return (x1, y1, max(x1 + 1, x2), max(y1 + 1, y2))


def extract_metrics_from_facemesh(
    landmarks_xy: Sequence[Point2D],
    frame_width: int = 640,
    frame_height: int = 480,
    normalized: bool = True,
    use_solvepnp: bool = False,
) -> FaceMeshExtraction:
    """Extract EAR, MAR, square eye ROI crops, and 3D head pose from >=468 Face Mesh points."""
    if len(landmarks_xy) < 468:
        raise ValueError(f"Expected >= 468 Face Mesh landmarks, got {len(landmarks_xy)}.")

    pts = [
        (float(x) * frame_width, float(y) * frame_height) if normalized else (float(x), float(y))
        for x, y in landmarks_xy
    ]

    left_eye_pts = [pts[i] for i in MP_LEFT_EYE_6]
    right_eye_pts = [pts[i] for i in MP_RIGHT_EYE_6]
    mouth_pts = [pts[i] for i in MP_MOUTH_6]
    pose_pts = [pts[i] for i in MP_POSE_6]

    left_ear = eye_aspect_ratio(left_eye_pts)
    right_ear = eye_aspect_ratio(right_eye_pts)
    avg_ear = 0.5 * (left_ear + right_ear)
    mar = mouth_aspect_ratio(mouth_pts)

    if use_solvepnp:
        pose = estimate_head_pose_pnp(pose_pts, frame_width=frame_width, frame_height=frame_height)
    else:
        mouth_center = (0.5 * (pose_pts[4][0] + pose_pts[5][0]), 0.5 * (pose_pts[4][1] + pose_pts[5][1]))
        pose = estimate_head_pose_2d(
            left_eye=pose_pts[2],
            right_eye=pose_pts[3],
            nose_tip=pose_pts[0],
            mouth_center=mouth_center,
        )

    return FaceMeshExtraction(
        left_ear=round(left_ear, 4),
        right_ear=round(right_ear, 4),
        avg_ear=round(avg_ear, 4),
        mar=round(mar, 4),
        head_pose=pose,
        left_eye_box=_clamp_box(left_eye_pts, frame_width, frame_height),
        right_eye_box=_clamp_box(right_eye_pts, frame_width, frame_height),
    )


class FaceMeshBackend:
    """Optional MediaPipe Face Mesh wrapper with graceful import handling."""

    def __init__(
        self,
        max_num_faces: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        import mediapipe as mp  # noqa: WPS433

        self._mp_face_mesh = mp.solutions.face_mesh
        self._mesh = self._mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_num_faces,
            refine_landmarks=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process_bgr(self, frame_bgr, use_solvepnp: bool = True, ir_mode: bool = False) -> Optional[FaceMeshExtraction]:
        import cv2

        height, width = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        enhanced, cond = adaptive_enhance_gray(gray, ir_mode=ir_mode)
        rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB) if cond.regime != "OPTIMAL" else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None
        coords = [(lm.x, lm.y) for lm in result.multi_face_landmarks[0].landmark]
        return extract_metrics_from_facemesh(
            coords,
            frame_width=width,
            frame_height=height,
            normalized=True,
            use_solvepnp=use_solvepnp,
        )

    def close(self) -> None:
        self._mesh.close()
