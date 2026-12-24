"""Multi-Modal Confidence-Weighted Signal Fusion Engine for Driver Monitoring (DMS v3).

Combines:
  1. Appearance CNN eye-closure probability (`cnn_closed_prob`)
  2. Personalized adaptive geometric EAR & MAR ratios (`ear`, `mar`)
  3. Temporal kinematics: NHTSA PERCLOS (P80), blink duration & microsleep flags
  4. 3D Head Pose orientation (`yaw_deg`, `pitch_deg`, `roll_deg`) & sustained distraction

Adapts channel trust weights dynamically across nighttime darkness (`LOW_LIGHT`), harsh
sunlight washout (`BRIGHT_GLARE`), 850nm active Infrared (`ir_mode=True`), or face loss.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

try:
    from .perclos import BaselineCalibrator, DriverBaseline, EMASmoother, TemporalFatigueTracker
    from .vision_backend import classify_illumination
except ImportError:
    from perclos import BaselineCalibrator, DriverBaseline, EMASmoother, TemporalFatigueTracker
    from vision_backend import classify_illumination


@dataclass
class ObservationFrame:
    """Single-frame multi-sensor inputs passed into the fusion engine."""

    timestamp_sec: float
    ear: Optional[float] = None
    mar: float = 0.0
    cnn_closed_prob: Optional[float] = None  # P(Closed) in [0.0, 1.0]
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    ambient_luma: float = 128.0  # Mean grayscale luma [0, 255]
    high_clip_ratio: float = 0.0  # Fraction of glare-saturated pixels >= 245
    ir_mode: bool = False  # True if active 850nm IR camera is supplying feed
    face_present: bool = True


@dataclass
class FatigueAssessment:
    """Unified multi-modal DMS output state with full explainability."""

    timestamp_sec: float
    state: str  # "Awake", "Early Fatigue", "Drowsy", "Critical Microsleep", "Distracted", "No Face"
    alertness_score: float  # 0.0 (critical) to 10.0 (fully alert)
    fatigue_probability: float  # [0.0, 1.0] fused confidence-weighted risk
    confidence: float  # Sensor observation reliability [0.0, 1.0]
    adaptive_ear_threshold: float
    smoothed_ear: Optional[float]
    smoothed_mar: float
    perclos_p80: float
    current_closure_ms: float
    blinks_per_min: float
    yawn_count_window: int
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    lighting_regime: str  # "OPTIMAL", "LOW_LIGHT", "BRIGHT_GLARE", "PITCH_DARK", "IR_NIGHT_ACTIVE"
    low_light_warning: bool
    bright_glare_warning: bool
    calibrated: bool
    modality_weights: dict[str, float] = field(default_factory=dict)
    primary_triggers: list[str] = field(default_factory=list)
    recommended_action: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MultimodalFusionEngine:
    """Stateful confidence-weighted DMS fusion pipeline."""

    def __init__(
        self,
        calibration_samples: int = 30,
        perclos_window_sec: float = 60.0,
        microsleep_ms: float = 500.0,
        distraction_yaw_deg: float = 26.0,
        distraction_hold_sec: float = 1.5,
        nod_pitch_drop_deg: float = 18.0,
    ):
        self.calibrator = BaselineCalibrator(target_samples=calibration_samples)
        self.tracker = TemporalFatigueTracker(
            window_seconds=perclos_window_sec,
            microsleep_ms=microsleep_ms,
        )
        self.distraction_yaw_deg = float(distraction_yaw_deg)
        self.distraction_hold_sec = float(distraction_hold_sec)
        self.nod_pitch_drop_deg = float(nod_pitch_drop_deg)

        self._ear_ema = EMASmoother(alpha=0.40)
        self._mar_ema = EMASmoother(alpha=0.35)
        self._yaw_ema = EMASmoother(alpha=0.35)
        self._pitch_ema = EMASmoother(alpha=0.35)

        self._distracted_since_ts: Optional[float] = None
        self._consecutive_missing: int = 0

    @property
    def baseline(self) -> DriverBaseline:
        return self.calibrator.baseline

    def step(self, obs: ObservationFrame) -> FatigueAssessment:
        """Process one timestamped multi-sensor frame and emit fused FatigueAssessment."""
        now = float(obs.timestamp_sec)
        lighting = classify_illumination(
            obs.ambient_luma,
            high_clip_ratio=obs.high_clip_ratio,
            ir_mode=obs.ir_mode,
        )
        low_light = lighting.regime in ("PITCH_DARK", "LOW_LIGHT")
        bright_glare = lighting.regime == "BRIGHT_GLARE"
        degraded_vis = low_light or bright_glare

        if not obs.face_present:
            self._consecutive_missing += 1
            self._distracted_since_ts = None
            t_metrics = self.tracker.update(now, eyes_closed_p80=False, mar=0.0, face_present=False)
            decay = max(0.05, 1.0 - 0.12 * self._consecutive_missing)
            triggers = ["face_not_detected"]
            if low_light:
                triggers.append("low_illumination")
            if bright_glare:
                triggers.append("harsh_glare")
            return FatigueAssessment(
                timestamp_sec=round(now, 3),
                state="No Face",
                alertness_score=round(5.0 * decay, 1),
                fatigue_probability=0.0,
                confidence=round(decay, 3),
                adaptive_ear_threshold=self.baseline.adaptive_ear_threshold,
                smoothed_ear=self._ear_ema.value,
                smoothed_mar=round(self._mar_ema.value or 0.0, 3),
                perclos_p80=t_metrics.perclos_p80,
                current_closure_ms=0.0,
                blinks_per_min=t_metrics.blinks_per_min,
                yawn_count_window=t_metrics.yawn_count_window,
                yaw_deg=round(self._yaw_ema.value or 0.0, 2),
                pitch_deg=round(self._pitch_ema.value or 0.0, 2),
                roll_deg=round(obs.roll_deg, 2),
                lighting_regime=lighting.regime,
                low_light_warning=low_light,
                bright_glare_warning=bright_glare,
                calibrated=self.baseline.calibrated,
                modality_weights={"cnn": 0.0, "geometry": 0.0, "temporal": 0.0, "pose": 0.0},
                primary_triggers=triggers,
                recommended_action="Adjust camera framing or lighting compensation; driver face not visible.",
            )

        self._consecutive_missing = 0
        s_mar = self._mar_ema.update(obs.mar)
        s_yaw = self._yaw_ema.update(obs.yaw_deg)
        s_pitch = self._pitch_ema.update(obs.pitch_deg)
        s_ear = self._ear_ema.update(obs.ear) if obs.ear is not None else None

        # Neutral-frame online calibration (front-facing, non-yawning, eyes open)
        is_neutral = (
            obs.ear is not None
            and abs(s_yaw) < 18.0
            and abs(s_pitch) < 18.0
            and s_mar < 0.42
        )
        if s_ear is not None and not self.baseline.calibrated:
            self.calibrator.update(s_ear, s_mar, s_pitch, s_yaw, is_valid_neutral=is_neutral)

        thresh = self.baseline.adaptive_ear_threshold
        ear_closed = (s_ear is not None) and (s_ear < thresh)
        cnn_closed = (obs.cnn_closed_prob is not None) and (obs.cnn_closed_prob >= 0.60)

        if s_ear is not None and obs.cnn_closed_prob is not None:
            eyes_closed_p80 = ear_closed if degraded_vis else (ear_closed or obs.cnn_closed_prob >= 0.65)
        elif s_ear is not None:
            eyes_closed_p80 = ear_closed
        else:
            eyes_closed_p80 = cnn_closed

        t_metrics = self.tracker.update(now, eyes_closed_p80=eyes_closed_p80, mar=s_mar, face_present=True)

        if s_ear is not None:
            ear_deficit = max(0.0, (thresh - s_ear) / max(0.06, thresh))
            yawn_boost = 0.35 if s_mar > 0.60 else (0.12 if s_mar > 0.45 else 0.0)
            geom_risk = min(1.0, ear_deficit * 1.15 + yawn_boost)
        else:
            geom_risk = 0.35 if s_mar > 0.60 else 0.0

        cnn_risk = max(0.0, min(1.0, float(obs.cnn_closed_prob))) if obs.cnn_closed_prob is not None else 0.0

        perclos_risk = min(1.0, t_metrics.perclos_p80 / 0.25)
        if t_metrics.is_microsleep:
            temporal_risk = 1.0
        elif t_metrics.yawn_count_window >= 2:
            temporal_risk = min(1.0, max(perclos_risk, 0.55))
        else:
            temporal_risk = perclos_risk

        rel_yaw = abs(s_yaw - self.baseline.baseline_yaw_deg)
        rel_pitch_drop = self.baseline.baseline_pitch_deg - s_pitch
        yaw_excess = rel_yaw >= self.distraction_yaw_deg
        if yaw_excess:
            if self._distracted_since_ts is None:
                self._distracted_since_ts = now
            distraction_hold = (now - self._distracted_since_ts) >= self.distraction_hold_sec
        else:
            self._distracted_since_ts = None
            distraction_hold = False

        nod_alert = rel_pitch_drop >= self.nod_pitch_drop_deg
        pose_risk = min(
            1.0,
            max(
                rel_yaw / max(1.0, self.distraction_yaw_deg * 1.35),
                (rel_pitch_drop / max(1.0, self.nod_pitch_drop_deg * 1.2)) if rel_pitch_drop > 0 else 0.0,
            ),
        )

        # Dynamic modality weighting across day, night IR, darkness, and bright glare
        w_cnn = (0.15 if degraded_vis else 0.30) if obs.cnn_closed_prob is not None else 0.0
        w_geom = 0.35 if s_ear is not None else 0.10
        w_temp = 0.35
        w_pose = 0.20
        w_sum = w_cnn + w_geom + w_temp + w_pose

        weights = {
            "cnn": round(w_cnn / w_sum, 3),
            "geometry": round(w_geom / w_sum, 3),
            "temporal": round(w_temp / w_sum, 3),
            "pose": round(w_pose / w_sum, 3),
        }

        fused_risk = round(
            max(
                0.0,
                min(
                    1.0,
                    weights["cnn"] * cnn_risk
                    + weights["geometry"] * geom_risk
                    + weights["temporal"] * temporal_risk
                    + weights["pose"] * pose_risk,
                ),
            ),
            4,
        )

        triggers: list[str] = []
        if t_metrics.is_microsleep:
            triggers.append(f"microsleep_{int(t_metrics.current_closure_ms)}ms")
        if t_metrics.perclos_p80 >= 0.20:
            triggers.append(f"high_perclos_{int(t_metrics.perclos_p80 * 100)}pct")
        elif t_metrics.perclos_p80 >= 0.12:
            triggers.append(f"elevated_perclos_{int(t_metrics.perclos_p80 * 100)}pct")
        if ear_closed:
            triggers.append("eye_closure_ear")
        if cnn_closed:
            triggers.append("eye_closure_cnn")
        if t_metrics.is_yawning or t_metrics.yawn_count_window >= 2:
            triggers.append("yawning_activity")
        if nod_alert:
            triggers.append("head_nod_pitch")
        if distraction_hold or rel_yaw >= self.distraction_yaw_deg * 1.25:
            triggers.append("sustained_gaze_distraction")
        if low_light:
            triggers.append("low_illumination")
        if bright_glare:
            triggers.append("harsh_glare")

        if t_metrics.is_microsleep or (t_metrics.perclos_p80 >= 0.28 and (ear_closed or cnn_closed or nod_alert)):
            state = "Critical Microsleep"
            action = "URGENT: Sustained microsleep detected. Pull over safely immediately."
        elif t_metrics.perclos_p80 >= 0.20 or (nod_alert and (ear_closed or cnn_closed)) or fused_risk >= 0.65:
            state = "Drowsy"
            action = "Fatigue signs strong. Stop safely and take a rest break."
        elif (distraction_hold or rel_yaw >= self.distraction_yaw_deg * 1.25) and not ear_closed and t_metrics.perclos_p80 < 0.15:
            state = "Distracted"
            action = "Eyes off the forward road path. Refocus ahead immediately."
        elif t_metrics.perclos_p80 >= 0.12 or t_metrics.yawn_count_window >= 2 or fused_risk >= 0.40:
            state = "Early Fatigue"
            action = "Early drowsiness cues rising. Stay alert or plan a stop."
        else:
            state = "Awake"
            action = "Alert and focused."

        score = 10.0 * (1.0 - min(1.0, fused_risk * 1.15))
        if state == "Critical Microsleep":
            score = min(score, 1.5)
        elif state == "Drowsy":
            score = min(score, 3.8)
        elif state == "Distracted":
            score = min(score, 4.9)
        score = round(max(0.0, min(10.0, score)), 1)

        conf = 0.72
        if self.baseline.calibrated:
            conf += 0.12
        if obs.cnn_closed_prob is not None and obs.ear is not None:
            conf += 0.10
        if low_light:
            conf -= 0.20
        elif bright_glare:
            conf -= 0.12
        conf = round(max(0.25, min(0.99, conf)), 3)

        return FatigueAssessment(
            timestamp_sec=round(now, 3),
            state=state,
            alertness_score=score,
            fatigue_probability=fused_risk,
            confidence=conf,
            adaptive_ear_threshold=thresh,
            smoothed_ear=round(s_ear, 4) if s_ear is not None else None,
            smoothed_mar=round(s_mar, 3),
            perclos_p80=t_metrics.perclos_p80,
            current_closure_ms=t_metrics.current_closure_ms,
            blinks_per_min=t_metrics.blinks_per_min,
            yawn_count_window=t_metrics.yawn_count_window,
            yaw_deg=round(s_yaw, 2),
            pitch_deg=round(s_pitch, 2),
            roll_deg=round(obs.roll_deg, 2),
            lighting_regime=lighting.regime,
            low_light_warning=low_light,
            bright_glare_warning=bright_glare,
            calibrated=self.baseline.calibrated,
            modality_weights=weights,
            primary_triggers=triggers,
            recommended_action=action,
        )
