"""3D Head Pose Estimation (OpenCV solvePnP + pure-Python geometric estimator).

Tracks yaw (side distraction), pitch (nodding off / chin drop), and roll (head tilt)
across both headless unit-test / MediaPipe coordinate workflows and full OpenCV runtime.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

Point2D = Tuple[float, float]


@dataclass
class HeadPose:
    """Euler orientation angles in degrees plus sustained-distraction norm."""

    yaw_deg: float  # + right turn, - left turn
    pitch_deg: float  # + upward chin tilt, - downward nod
    roll_deg: float  # in-plane head roll
    yaw_norm: float  # normalized [0.0, 1.5] proxy matching src/metrics.py thresholds
    pitch_norm: float
    method: str  # "geometry_2d" or "opencv_solvepnp"


# Canonical 3D generic facial anchors (mm): Nose tip, Chin, Left eye outer, Right eye outer, Left mouth, Right mouth
CANONICAL_FACE_3D = (
    (0.0, 0.0, 0.0),
    (0.0, -63.6, -12.5),
    (-43.3, 32.7, -26.0),
    (43.3, 32.7, -26.0),
    (-28.9, -28.9, -24.1),
    (28.9, -28.9, -24.1),
)


def estimate_head_pose_2d(
    left_eye: Point2D,
    right_eye: Point2D,
    nose_tip: Point2D,
    mouth_center: Optional[Point2D] = None,
) -> HeadPose:
    """Estimate yaw, pitch, and roll in pure Python from core facial anchors.

    Works on either pixel coordinates or normalized [0, 1] MediaPipe image coordinates.
    """
    lx, ly = left_eye
    rx, ry = right_eye
    nx, ny = nose_tip

    eye_dx = rx - lx
    eye_dy = ry - ly
    inter_ocular = math.hypot(eye_dx, eye_dy)
    if inter_ocular <= 1e-6:
        return HeadPose(0.0, 0.0, 0.0, 0.0, 0.0, method="geometry_2d")

    roll_deg = math.degrees(math.atan2(eye_dy, eye_dx))
    eye_mid_x = 0.5 * (lx + rx)
    eye_mid_y = 0.5 * (ly + ry)

    # Horizontal nose displacement normalized by half inter-ocular span -> yaw proxy
    yaw_ratio = (nx - eye_mid_x) / (0.5 * inter_ocular)
    yaw_deg = max(-75.0, min(75.0, yaw_ratio * 42.0))

    # Vertical nose ratio relative to expected neutral (~0.38 inter-ocular downward in image coords)
    if mouth_center is not None:
        mouth_dy = mouth_center[1] - eye_mid_y
        # Smaller vertical drop relative to inter_ocular than resting ~0.68 suggests pitching up/down compression
        nose_drop = (ny - eye_mid_y) / inter_ocular
        neutral_drop = 0.36
        # Note image Y points downward: larger nose_drop => chin tipping down => negative pitch (head nod)
        pitch_deg = max(-60.0, min(60.0, (neutral_drop - nose_drop) * 85.0))
        if mouth_dy <= 1e-6:
            pitch_deg = 25.0
    else:
        nose_drop = (ny - eye_mid_y) / inter_ocular
        pitch_deg = max(-60.0, min(60.0, (0.36 - nose_drop) * 85.0))

    yaw_norm = round(abs(yaw_deg) / 40.0, 3)
    pitch_norm = round(abs(pitch_deg) / 30.0, 3)

    return HeadPose(
        yaw_deg=round(yaw_deg, 2),
        pitch_deg=round(pitch_deg, 2),
        roll_deg=round(roll_deg, 2),
        yaw_norm=yaw_norm,
        pitch_norm=pitch_norm,
        method="geometry_2d",
    )


def estimate_head_pose_pnp(
    landmarks_2d_6pt: Sequence[Point2D],
    frame_width: int,
    frame_height: int,
) -> HeadPose:
    """Solve exact 6-DOF camera-frame face rotation via cv2.solvePnP when OpenCV is available."""
    if len(landmarks_2d_6pt) != 6:
        raise ValueError(f"Expected 6 pose landmarks, got {len(landmarks_2d_6pt)}.")

    import cv2
    import numpy as np

    image_points = np.array(landmarks_2d_6pt, dtype=np.float64)
    model_points = np.array(CANONICAL_FACE_3D, dtype=np.float64)

    focal_length = float(max(frame_width, 1))
    center = (frame_width / 2.0, frame_height / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rotation_vec, _translation_vec = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return estimate_head_pose_2d(
            left_eye=landmarks_2d_6pt[2],
            right_eye=landmarks_2d_6pt[3],
            nose_tip=landmarks_2d_6pt[0],
            mouth_center=(
                0.5 * (landmarks_2d_6pt[4][0] + landmarks_2d_6pt[5][0]),
                0.5 * (landmarks_2d_6pt[4][1] + landmarks_2d_6pt[5][1]),
            ),
        )

    rmat, _ = cv2.Rodrigues(rotation_vec)
    angles, *_ = cv2.RQDecomp3x3(rmat)
    pitch_deg = float(angles[0])
    yaw_deg = float(angles[1])
    roll_deg = float(angles[2])

    return HeadPose(
        yaw_deg=round(yaw_deg, 2),
        pitch_deg=round(pitch_deg, 2),
        roll_deg=round(roll_deg, 2),
        yaw_norm=round(abs(yaw_deg) / 40.0, 3),
        pitch_norm=round(abs(pitch_deg) / 30.0, 3),
        method="opencv_solvepnp",
    )
