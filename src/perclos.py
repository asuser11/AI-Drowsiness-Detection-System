"""Temporal fatigue dynamics: Adaptive Baseline Calibration, NHTSA PERCLOS (P80), Blink Kinematics, and EMA Smoothing.

All classes in this module use strictly Python's standard library so they can execute
deterministically in unit tests, headless simulations, and embedded edge environments
without requiring TensorFlow or OpenCV at import time.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional


class EMASmoother:
    """Exponential Moving Average filter for stabilizing noisy per-frame metrics."""

    def __init__(self, alpha: float = 0.35):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must lie in (0.0, 1.0].")
        self.alpha = float(alpha)
        self._value: Optional[float] = None

    @property
    def value(self) -> Optional[float]:
        return self._value

    def update(self, sample: float) -> float:
        x = float(sample)
        if not math.isfinite(x):
            return self._value if self._value is not None else 0.0
        if self._value is None:
            self._value = x
        else:
            self._value = self.alpha * x + (1.0 - self.alpha) * self._value
        return self._value

    def reset(self) -> None:
        self._value = None


@dataclass
class DriverBaseline:
    """Driver-specific resting facial geometry calibrated over neutral initial frames."""

    baseline_ear: float = 0.32
    ear_std: float = 0.02
    baseline_mar: float = 0.12
    baseline_pitch_deg: float = 0.0
    baseline_yaw_deg: float = 0.0
    adaptive_ear_threshold: float = 0.21
    calibrated: bool = False
    sample_count: int = 0


class BaselineCalibrator:
    """Learns individualized eye-opening and resting pose baselines before thresholding."""

    def __init__(
        self,
        target_samples: int = 45,
        default_ear_threshold: float = 0.21,
        closure_ratio: float = 0.72,
    ):
        if target_samples <= 0:
            raise ValueError("target_samples must be positive.")
        self.target_samples = int(target_samples)
        self.default_ear_threshold = float(default_ear_threshold)
        self.closure_ratio = float(closure_ratio)

        self._ears: list[float] = []
        self._mars: list[float] = []
        self._pitches: list[float] = []
        self._yaws: list[float] = []
        self._baseline = DriverBaseline(adaptive_ear_threshold=self.default_ear_threshold)

    @property
    def baseline(self) -> DriverBaseline:
        return self._baseline

    def update(
        self,
        ear: float,
        mar: float = 0.0,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
        is_valid_neutral: bool = True,
    ) -> DriverBaseline:
        """Record a neutral resting frame until target_samples are collected."""
        if self._baseline.calibrated or not is_valid_neutral:
            return self._baseline

        # Ignore obvious mid-blink spikes during baseline acquisition
        if ear >= 0.18:
            self._ears.append(float(ear))
            self._mars.append(float(mar))
            self._pitches.append(float(pitch_deg))
            self._yaws.append(float(yaw_deg))

        n = len(self._ears)
        self._baseline.sample_count = n
        if n > 0:
            mean_ear = sum(self._ears) / n
            var_ear = sum((x - mean_ear) ** 2 for x in self._ears) / n
            std_ear = var_ear ** 0.5
            raw_thresh = min(self.closure_ratio * mean_ear, mean_ear - 2.0 * std_ear) if n >= 10 else self.closure_ratio * mean_ear
            clamped_thresh = max(0.16, min(0.25, raw_thresh))

            self._baseline.baseline_ear = round(mean_ear, 4)
            self._baseline.ear_std = round(std_ear, 4)
            self._baseline.baseline_mar = round(sum(self._mars) / n, 4)
            self._baseline.baseline_pitch_deg = round(sum(self._pitches) / n, 2)
            self._baseline.baseline_yaw_deg = round(sum(self._yaws) / n, 2)
            self._baseline.adaptive_ear_threshold = round(clamped_thresh, 4)

        if n >= self.target_samples:
            self._baseline.calibrated = True
        return self._baseline


@dataclass
class TemporalMetrics:
    """Snapshot of time-windowed fatigue kinematics at timestamp_sec."""

    perclos_p80: float  # Fraction [0.0, 1.0] of rolling window with eyes >= 80% closed
    window_sample_count: int
    total_blinks: int
    blinks_per_min: float
    current_closure_ms: float
    last_blink_duration_ms: float
    is_microsleep: bool
    yawn_count_window: int
    is_yawning: bool


class TemporalFatigueTracker:
    """Tracks sliding-window NHTSA PERCLOS (P80), blink kinematics, microsleeps, and yawns."""

    def __init__(
        self,
        window_seconds: float = 60.0,
        microsleep_ms: float = 500.0,
        min_blink_ms: float = 60.0,
        yawn_mar_threshold: float = 0.60,
        yawn_min_ms: float = 800.0,
    ):
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")
        self.window_seconds = float(window_seconds)
        self.microsleep_ms = float(microsleep_ms)
        self.min_blink_ms = float(min_blink_ms)
        self.yawn_mar_threshold = float(yawn_mar_threshold)
        self.yawn_min_ms = float(yawn_min_ms)

        # Deque items: (timestamp_sec, is_closed_p80)
        self._eye_window: Deque[tuple[float, bool]] = deque()
        # Timestamps of completed blinks & yawns within window
        self._blink_timestamps: Deque[float] = deque()
        self._yawn_timestamps: Deque[float] = deque()

        self._total_blinks: int = 0
        self._closure_start_ts: Optional[float] = None
        self._last_blink_duration_ms: float = 0.0

        self._yawn_start_ts: Optional[float] = None
        self._yawn_counted_current: bool = False

    def _evict_expired(self, now_sec: float) -> None:
        cutoff = now_sec - self.window_seconds
        while self._eye_window and self._eye_window[0][0] < cutoff:
            self._eye_window.popleft()
        while self._blink_timestamps and self._blink_timestamps[0] < cutoff:
            self._blink_timestamps.popleft()
        while self._yawn_timestamps and self._yawn_timestamps[0] < cutoff:
            self._yawn_timestamps.popleft()

    def update(
        self,
        timestamp_sec: float,
        eyes_closed_p80: bool,
        mar: float = 0.0,
        face_present: bool = True,
    ) -> TemporalMetrics:
        """Update temporal accumulators for the current video/telemetry frame."""
        now = float(timestamp_sec)
        self._evict_expired(now)

        if not face_present:
            # Break active closure streaks cleanly if face leaves frame
            self._closure_start_ts = None
            self._yawn_start_ts = None
            self._yawn_counted_current = False
            perclos = self._compute_perclos()
            return self._snapshot(now, perclos, current_closure_ms=0.0, is_yawning=False)

        self._eye_window.append((now, bool(eyes_closed_p80)))

        # Eye closure / blink / microsleep state machine
        current_closure_ms = 0.0
        if eyes_closed_p80:
            if self._closure_start_ts is None:
                self._closure_start_ts = now
            current_closure_ms = max(0.0, (now - self._closure_start_ts) * 1000.0)
        else:
            if self._closure_start_ts is not None:
                dur_ms = max(0.0, (now - self._closure_start_ts) * 1000.0)
                if dur_ms >= self.min_blink_ms:
                    self._total_blinks += 1
                    self._last_blink_duration_ms = round(dur_ms, 1)
                    self._blink_timestamps.append(now)
                self._closure_start_ts = None

        # Sustained yawn episode tracking (prevents double-counting consecutive frames)
        is_yawning = mar > self.yawn_mar_threshold
        if is_yawning:
            if self._yawn_start_ts is None:
                self._yawn_start_ts = now
                self._yawn_counted_current = False
            yawn_dur_ms = (now - self._yawn_start_ts) * 1000.0
            if yawn_dur_ms >= self.yawn_min_ms and not self._yawn_counted_current:
                self._yawn_timestamps.append(now)
                self._yawn_counted_current = True
        else:
            self._yawn_start_ts = None
            self._yawn_counted_current = False

        perclos = self._compute_perclos()
        return self._snapshot(now, perclos, current_closure_ms, is_yawning)

    def _compute_perclos(self) -> float:
        if not self._eye_window:
            return 0.0
        closed_count = sum(1 for _, closed in self._eye_window if closed)
        return closed_count / float(len(self._eye_window))

    def _snapshot(
        self,
        now_sec: float,
        perclos: float,
        current_closure_ms: float,
        is_yawning: bool,
    ) -> TemporalMetrics:
        if len(self._eye_window) >= 2:
            span = max(1.0, min(self.window_seconds, now_sec - self._eye_window[0][0]))
        else:
            span = self.window_seconds
        bpm = (len(self._blink_timestamps) / span) * 60.0 if self._blink_timestamps else 0.0

        return TemporalMetrics(
            perclos_p80=round(perclos, 4),
            window_sample_count=len(self._eye_window),
            total_blinks=self._total_blinks,
            blinks_per_min=round(bpm, 1),
            current_closure_ms=round(current_closure_ms, 1),
            last_blink_duration_ms=self._last_blink_duration_ms,
            is_microsleep=current_closure_ms >= self.microsleep_ms,
            yawn_count_window=len(self._yawn_timestamps),
            is_yawning=is_yawning,
        )
