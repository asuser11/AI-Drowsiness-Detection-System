"""Automotive Safety Rules, Behavioral Profiler, Human-Baseline Normalization & Sensor Watchdog.

Implements relentless driver-centric monitoring before & after neural scoring:
  1. SensorWatchdog: detects camera occlusion, pitch darkness, blinding glare washout, or
     sustained face disappearance so the system never fails silently into a false "Awake" state.
  2. DriverBehaviorProfiler: tracks longitudinal behavioral patterns across driving trips
     (blink flutter/trance, repeated yawns, distraction bursts, microsleep history) to emit
     a continuous 0-100 Behavioral Vigilance Index.
  3. SafetyRuleEngine: applies driving context (speed km/h, continuous trip minutes, 850nm IR)
     to assign graduated L0-L3 intervention plans and critical dispatch payloads.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

try:
    from .fusion import FatigueAssessment
    from .vision_backend import classify_illumination
except ImportError:
    from fusion import FatigueAssessment
    from vision_backend import classify_illumination


@dataclass
class VehicleContext:
    """Optional telemetry context representing active driving risk factors."""

    speed_kmh: float = 0.0
    continuous_driving_min: float = 0.0
    ir_camera_active: bool = False


@dataclass
class SensorHealth:
    """Diagnostics verifying camera feed visibility and neural pipeline trustworthiness."""

    sensor_ok: bool
    occluded: bool
    low_light: bool
    bright_glare: bool
    lighting_regime: str
    face_missing_duration_sec: float
    diagnostic_code: str
    message: str


@dataclass
class BehaviorProfile:
    """Longitudinal behavioral profile summarizing the driver's real-time habit state."""

    vigilance_index: float  # 0.0 (critical hazard) to 100.0 (peak disciplined focus)
    pattern: str  # "NOMINAL_FOCUSED", "FATIGUE_TRENDING", "DISTRACTION_HABIT", "MICROSLEEP_HAZARD", "SENSOR_BLIND"
    distraction_events: int
    drowsy_events: int
    microsleep_events: int
    frames_observed: int


@dataclass
class SafetyActionPlan:
    """Graduated ADAS DMS safety level and dispatch actions."""

    level: str  # "L0_NOMINAL", "L1_ADVISORY", "L2_ACTIVE_WARNING", "L3_CRITICAL_INTERVENTION"
    human_state: str
    sensor_health: SensorHealth
    behavior_profile: BehaviorProfile
    blink_anomaly: Optional[str]
    audible_alarm: bool
    haptic_seat_cue: bool
    fleet_alert_dispatch: bool
    reasons: list[str] = field(default_factory=list)
    dispatch_payload: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SensorWatchdog:
    """Fail-safe monitor detecting camera blockage, blinding glare, or face disappearance."""

    def __init__(self, missing_face_timeout_sec: float = 2.0):
        self.missing_face_timeout_sec = float(missing_face_timeout_sec)
        self._missing_since_sec: Optional[float] = None

    def inspect(
        self,
        timestamp_sec: float,
        ambient_luma: float,
        face_present: bool,
        high_clip_ratio: float = 0.0,
        ir_mode: bool = False,
    ) -> SensorHealth:
        now = float(timestamp_sec)
        lighting = classify_illumination(ambient_luma, high_clip_ratio=high_clip_ratio, ir_mode=ir_mode)
        occluded = lighting.regime == "PITCH_DARK"
        low_light = lighting.regime in ("PITCH_DARK", "LOW_LIGHT")
        bright_glare = lighting.regime == "BRIGHT_GLARE"

        if face_present:
            self._missing_since_sec = None
            missing_dur = 0.0
        else:
            if self._missing_since_sec is None:
                self._missing_since_sec = now
            missing_dur = max(0.0, now - self._missing_since_sec)

        if occluded:
            return SensorHealth(
                sensor_ok=False,
                occluded=True,
                low_light=True,
                bright_glare=False,
                lighting_regime=lighting.regime,
                face_missing_duration_sec=round(missing_dur, 2),
                diagnostic_code="CAMERA_OCCLUDED",
                message="Camera lens blocked or pitch black; sensor fail-safe alert active.",
            )
        if not face_present and missing_dur >= self.missing_face_timeout_sec:
            return SensorHealth(
                sensor_ok=False,
                occluded=False,
                low_light=low_light,
                bright_glare=bright_glare,
                lighting_regime=lighting.regime,
                face_missing_duration_sec=round(missing_dur, 2),
                diagnostic_code="NO_FACE_TIMEOUT",
                message=f"Driver face absent for {missing_dur:.1f}s; check posture or camera angle.",
            )
        if bright_glare:
            return SensorHealth(
                sensor_ok=True,
                occluded=False,
                low_light=False,
                bright_glare=True,
                lighting_regime=lighting.regime,
                face_missing_duration_sec=round(missing_dur, 2),
                diagnostic_code="BRIGHT_GLARE_DEGRADED",
                message="Harsh daylight/glare detected; gamma compression + geometric landmarks prioritized.",
            )
        if low_light:
            return SensorHealth(
                sensor_ok=True,
                occluded=False,
                low_light=True,
                bright_glare=False,
                lighting_regime=lighting.regime,
                face_missing_duration_sec=round(missing_dur, 2),
                diagnostic_code="LOW_LIGHT_DEGRADED",
                message="Low cabin illumination; gamma lift + CLAHE + geometric landmarks prioritized.",
            )
        code = "IR_NIGHT_ACTIVE" if lighting.regime == "IR_NIGHT_ACTIVE" else "OK"
        return SensorHealth(
            sensor_ok=True,
            occluded=False,
            low_light=False,
            bright_glare=False,
            lighting_regime=lighting.regime,
            face_missing_duration_sec=round(missing_dur, 2),
            diagnostic_code=code,
            message="Active 850nm IR night mode nominal." if code == "IR_NIGHT_ACTIVE" else "Optical sensor nominal.",
        )


class DriverBehaviorProfiler:
    """Maintains continuous behavioral risk tracking and Vigilance Index (0-100)."""

    def __init__(self):
        self._frames = 0
        self._distraction_events = 0
        self._drowsy_events = 0
        self._microsleep_events = 0
        self._prev_state = "Awake"
        self._vigilance = 98.0

    def update(self, assessment: FatigueAssessment, sensor_health: SensorHealth) -> BehaviorProfile:
        self._frames += 1
        state = assessment.state

        if state == "Distracted" and self._prev_state != "Distracted":
            self._distraction_events += 1
        elif state == "Drowsy" and self._prev_state not in ("Drowsy", "Critical Microsleep"):
            self._drowsy_events += 1
        elif state == "Critical Microsleep" and self._prev_state != "Critical Microsleep":
            self._microsleep_events += 1

        if not sensor_health.sensor_ok:
            self._vigilance = max(15.0, self._vigilance - 4.5)
            pattern = "SENSOR_BLIND"
        elif state == "Critical Microsleep":
            self._vigilance = max(0.0, self._vigilance - 14.0)
            pattern = "MICROSLEEP_HAZARD"
        elif state == "Drowsy":
            self._vigilance = max(10.0, self._vigilance - 5.0)
            pattern = "FATIGUE_TRENDING"
        elif state == "Distracted":
            self._vigilance = max(25.0, self._vigilance - 3.5)
            pattern = "DISTRACTION_HABIT"
        elif state == "Early Fatigue":
            self._vigilance = max(45.0, self._vigilance - 1.2)
            pattern = "FATIGUE_TRENDING"
        else:
            # Slow, cautious recovery only during clean sustained focus
            self._vigilance = min(100.0, self._vigilance + 0.6)
            pattern = (
                "MICROSLEEP_HAZARD"
                if self._microsleep_events > 0 and self._vigilance < 75.0
                else ("DISTRACTION_HABIT" if self._distraction_events >= 3 and self._vigilance < 85.0 else "NOMINAL_FOCUSED")
            )

        self._prev_state = state
        return BehaviorProfile(
            vigilance_index=round(self._vigilance, 1),
            pattern=pattern,
            distraction_events=self._distraction_events,
            drowsy_events=self._drowsy_events,
            microsleep_events=self._microsleep_events,
            frames_observed=self._frames,
        )


class SafetyRuleEngine:
    """Evaluates fused neural/geometric output under human-nature & automotive safety rules."""

    def __init__(self, highway_speed_kmh: float = 60.0, max_continuous_min: float = 120.0):
        self.highway_speed_kmh = float(highway_speed_kmh)
        self.max_continuous_min = float(max_continuous_min)
        self.watchdog = SensorWatchdog()
        self.profiler = DriverBehaviorProfiler()

    def evaluate(
        self,
        assessment: FatigueAssessment,
        ambient_luma: float = 128.0,
        face_present: bool = True,
        high_clip_ratio: float = 0.0,
        vehicle: Optional[VehicleContext] = None,
    ) -> SafetyActionPlan:
        ctx = vehicle or VehicleContext()
        health = self.watchdog.inspect(
            timestamp_sec=assessment.timestamp_sec,
            ambient_luma=ambient_luma,
            face_present=face_present,
            high_clip_ratio=high_clip_ratio,
            ir_mode=ctx.ir_camera_active,
        )
        behavior = self.profiler.update(assessment, health)
        reasons = list(assessment.primary_triggers)

        blink_anomaly = "normal"
        if assessment.perclos_p80 > 0 or assessment.blinks_per_min > 0:
            if assessment.blinks_per_min >= 28.0:
                blink_anomaly = "rapid_fatigue_flutter"
                reasons.append("rapid_blink_flutter")
            elif assessment.calibrated and assessment.blinks_per_min < 4.0 and assessment.state in {"Early Fatigue", "Drowsy"}:
                blink_anomaly = "staring_trance"
                reasons.append("cognitive_staring_trance")

        high_speed = ctx.speed_kmh >= self.highway_speed_kmh
        long_drive = ctx.continuous_driving_min >= self.max_continuous_min
        if long_drive:
            reasons.append("continuous_drive_over_2h")
        if high_speed and assessment.state != "Awake":
            reasons.append("highway_speed_multiplier")

        if assessment.state == "Critical Microsleep" or (
            assessment.state == "Drowsy" and high_speed and assessment.perclos_p80 >= 0.22
        ):
            level = "L3_CRITICAL_INTERVENTION"
            audible, haptic, dispatch = True, True, True
        elif not health.sensor_ok or assessment.state in {"Drowsy", "Distracted"}:
            level = "L2_ACTIVE_WARNING"
            audible, haptic, dispatch = True, True, False
            if not health.sensor_ok and health.diagnostic_code not in reasons:
                reasons.append(health.diagnostic_code.lower())
        elif assessment.state == "Early Fatigue" or health.low_light or health.bright_glare or long_drive or blink_anomaly != "normal":
            level = "L1_ADVISORY"
            audible, haptic, dispatch = False, False, False
        else:
            level = "L0_NOMINAL"
            audible, haptic, dispatch = False, False, False

        payload = None
        if dispatch:
            payload = {
                "event_type": "DMS_CRITICAL_INTERVENTION",
                "timestamp_sec": assessment.timestamp_sec,
                "driver_state": assessment.state,
                "alertness_score": assessment.alertness_score,
                "vigilance_index": behavior.vigilance_index,
                "behavior_pattern": behavior.pattern,
                "perclos_p80": assessment.perclos_p80,
                "lighting_regime": health.lighting_regime,
                "speed_kmh": ctx.speed_kmh,
                "continuous_driving_min": ctx.continuous_driving_min,
                "reasons": sorted(set(reasons)),
            }

        return SafetyActionPlan(
            level=level,
            human_state=assessment.state,
            sensor_health=health,
            behavior_profile=behavior,
            blink_anomaly=blink_anomaly,
            audible_alarm=audible,
            haptic_seat_cue=haptic,
            fleet_alert_dispatch=dispatch,
            reasons=sorted(set(reasons)),
            dispatch_payload=payload,
        )
