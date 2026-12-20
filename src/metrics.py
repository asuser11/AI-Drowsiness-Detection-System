"""Pure-Python/optional-NumPy metrics and scoring helpers for drowsiness detection.

These helpers align the desktop OpenCV/CNN pipeline and the web alertness
dashboard around a single, consistent set of formulas and thresholds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

# ITU-R BT.601 luma coefficients (replaces the rounded 0.29 / 0.59 / 0.11 in draft notes)
LUMA_R = 0.299
LUMA_G = 0.587
LUMA_B = 0.114


def rgb_to_grayscale_value(r: float, g: float, b: float) -> float:
    """Convert an RGB pixel triple (0-255) to grayscale luma using ITU-R BT.601."""
    value = LUMA_R * r + LUMA_G * g + LUMA_B * b
    return max(0.0, min(255.0, value))


def _euclidean(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def eye_aspect_ratio(eye_landmarks: Sequence[Tuple[float, float]]) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 ordered eye landmarks (p1..p6).

    Formula (Soukupova & Cech, 2016):
        EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    """
    if len(eye_landmarks) != 6:
        raise ValueError(f"Expected 6 eye landmarks, got {len(eye_landmarks)}")
    p1, p2, p3, p4, p5, p6 = eye_landmarks
    horizontal = _euclidean(p1, p4)
    if horizontal <= 1e-6:
        return 0.0
    vertical_sum = _euclidean(p2, p6) + _euclidean(p3, p5)
    return vertical_sum / (2.0 * horizontal)


def mouth_aspect_ratio(mouth_landmarks: Sequence[Tuple[float, float]]) -> float:
    """Compute Mouth Aspect Ratio (MAR) from 6 ordered lip landmarks (p1..p6).

    p1/p4 are the left/right corners; (p2, p6) and (p3, p5) are inner vertical pairs.
    """
    if len(mouth_landmarks) != 6:
        raise ValueError(f"Expected 6 mouth landmarks, got {len(mouth_landmarks)}")
    p1, p2, p3, p4, p5, p6 = mouth_landmarks
    horizontal = _euclidean(p1, p4)
    if horizontal <= 1e-6:
        return 0.0
    vertical_sum = _euclidean(p2, p6) + _euclidean(p3, p5)
    return vertical_sum / (2.0 * horizontal)


@dataclass
class AlertnessResult:
    score: float  # 0.0 (critical) to 10.0 (fully awake)
    state: str  # "Awake", "Drowsy", or "Distracted"
    message: str


def evaluate_alertness(
    eye_openness: float,
    mouth_activity: float,
    head_yaw_abs: float = 0.0,
    head_pitch_abs: float = 0.0,
    consecutive_closed_frames: int = 0,
    alarm_frame_threshold: int = 10,
) -> AlertnessResult:
    """Map facial metrics to a human-readable alertness score (0-10) and status.

    Args:
        eye_openness: Average EAR (typically ~0.28-0.38 open, <0.21 closed).
        mouth_activity: MAR / yawn indicator (typically <0.35 neutral, >0.60 yawn).
        head_yaw_abs: Absolute horizontal head turn angle/proxy (0.0 centered).
        head_pitch_abs: Absolute vertical head nod angle/proxy (0.0 centered).
        consecutive_closed_frames: Count of back-to-back closed-eye frames.
        alarm_frame_threshold: Frame count threshold for critical drowsiness alert.
    """
    score = 10.0

    # Eye closure penalty
    if eye_openness < 0.21:
        score -= 4.5
    elif eye_openness < 0.26:
        score -= 2.0

    # Consecutive closed-frame penalty
    if alarm_frame_threshold > 0 and consecutive_closed_frames > 0:
        ratio = min(1.0, consecutive_closed_frames / float(alarm_frame_threshold))
        score -= 4.0 * ratio

    # Yawn / mouth activity penalty
    if mouth_activity > 0.60:
        score -= 2.5
    elif mouth_activity > 0.45:
        score -= 1.0

    # Head posture distraction penalty
    head_dev = max(head_yaw_abs, head_pitch_abs)
    if head_dev > 0.70:
        score -= 5.0
    elif head_dev > 0.40:
        score -= 2.0

    score = round(max(0.0, min(10.0, score)), 1)

    if consecutive_closed_frames >= alarm_frame_threshold or (eye_openness < 0.21 and mouth_activity > 0.60):
        return AlertnessResult(
            score=score,
            state="Drowsy",
            message="You appear really tired. Please stop safely and take a short break.",
        )
    if head_dev > 0.70:
        return AlertnessResult(
            score=score,
            state="Distracted",
            message="Eyes off the road detected. Please refocus ahead.",
        )
    if score < 6.0:
        return AlertnessResult(
            score=score,
            state="Drowsy",
            message="Early fatigue signs detected. Consider refreshing yourself soon.",
        )
    return AlertnessResult(
        score=score,
        state="Awake",
        message="Alert and focused. Have a safe drive.",
    )


def update_drowsiness_score(current_score: int, both_eyes_closed: bool, max_score: int = 30) -> int:
    """Update frame-based drowsiness counter safely without going negative."""
    updated = current_score + 1 if both_eyes_closed else current_score - 1
    return max(0, min(max_score, updated))
