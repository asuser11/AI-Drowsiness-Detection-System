"""Structured JSONL Session Telemetry & Deterministic Headless Scenario Simulator."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterator

try:
    from .fusion import FatigueAssessment, MultimodalFusionEngine, ObservationFrame
    from .safety_rules import SafetyActionPlan, SafetyRuleEngine, VehicleContext
except ImportError:
    from fusion import FatigueAssessment, MultimodalFusionEngine, ObservationFrame
    from safety_rules import SafetyActionPlan, SafetyRuleEngine, VehicleContext

SCENARIOS = (
    "alert_highway",
    "gradual_fatigue",
    "microsleep_episode",
    "distracted_phone_glance",
    "low_light_degradation",
    "bright_glare_sunlight",
)


def generate_scenario_stream(scenario: str, fps: float = 10.0) -> Iterator[ObservationFrame]:
    """Yield realistic timestamped multi-sensor frames for deterministic headless testing."""
    name = (scenario or "").strip().lower()
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Choose from: {', '.join(SCENARIOS)}")

    dt = 1.0 / max(1.0, float(fps))
    total_steps = int(12.0 / dt)

    for step in range(total_steps):
        t = round(step * dt, 3)

        if name == "alert_highway":
            is_blink = (4.0 <= t <= 4.2) or (8.5 <= t <= 8.7)
            ear = 0.16 if is_blink else 0.34 + 0.01 * math.sin(t)
            yield ObservationFrame(
                timestamp_sec=t,
                ear=round(ear, 3),
                mar=0.14,
                cnn_closed_prob=0.82 if is_blink else 0.08,
                yaw_deg=round(4.0 * math.sin(0.6 * t), 2),
                pitch_deg=1.0,
                ambient_luma=135.0,
            )

        elif name == "gradual_fatigue":
            if t < 3.0:
                ear, mar, cnn_p, pitch = 0.34, 0.15, 0.08, 0.0
            elif t < 6.0:
                ear, mar, cnn_p, pitch = 0.23, 0.66 if t > 4.0 else 0.20, 0.45, -6.0
            else:
                ear, mar, cnn_p, pitch = 0.15, 0.68 if t < 9.5 else 0.25, 0.91, -19.5
            yield ObservationFrame(
                timestamp_sec=t,
                ear=ear,
                mar=mar,
                cnn_closed_prob=cnn_p,
                yaw_deg=2.0,
                pitch_deg=pitch,
                ambient_luma=120.0,
            )

        elif name == "microsleep_episode":
            if t < 4.0:
                ear, cnn_p, pitch = 0.34, 0.07, 0.0
            elif t < 5.6:
                ear, cnn_p, pitch = 0.13, 0.95, -22.0
            else:
                ear, cnn_p, pitch = 0.31, 0.15, -2.0
            yield ObservationFrame(
                timestamp_sec=t,
                ear=ear,
                mar=0.16,
                cnn_closed_prob=cnn_p,
                yaw_deg=1.5,
                pitch_deg=pitch,
                ambient_luma=128.0,
            )

        elif name == "distracted_phone_glance":
            looking_away = 4.0 <= t <= 7.0
            yield ObservationFrame(
                timestamp_sec=t,
                ear=0.33,
                mar=0.15,
                cnn_closed_prob=0.10,
                yaw_deg=35.0 if looking_away else 2.0,
                pitch_deg=-5.0 if looking_away else 0.0,
                ambient_luma=130.0,
            )

        elif name == "low_light_degradation":
            is_low_light = t >= 4.0
            is_drowsy = t >= 7.0
            yield ObservationFrame(
                timestamp_sec=t,
                ear=0.17 if is_drowsy else 0.33,
                mar=0.18,
                cnn_closed_prob=0.68 if is_drowsy else 0.35,
                yaw_deg=2.0,
                pitch_deg=-10.0 if is_drowsy else 0.0,
                ambient_luma=34.0 if is_low_light else 125.0,
            )

        elif name == "bright_glare_sunlight":
            is_glare = t >= 3.5
            is_drowsy = t >= 7.5
            yield ObservationFrame(
                timestamp_sec=t,
                ear=0.17 if is_drowsy else 0.32,
                mar=0.15,
                cnn_closed_prob=0.62 if is_drowsy else 0.30,
                yaw_deg=3.0,
                pitch_deg=-8.0 if is_drowsy else 0.0,
                ambient_luma=228.0 if is_glare else 135.0,
                high_clip_ratio=0.45 if is_glare else 0.02,
            )


def summarize_assessments(
    assessments: list[FatigueAssessment],
    safety_plans: list[SafetyActionPlan] | None = None,
    scenario: str = "live",
) -> dict[str, Any]:
    """Compute compact session analytics summary across FatigueAssessment + SafetyActionPlan frames."""
    if not assessments:
        return {"scenario": scenario, "total_frames": 0}

    histogram: dict[str, int] = {}
    for item in assessments:
        histogram[item.state] = histogram.get(item.state, 0) + 1

    safety_hist: dict[str, int] = {}
    if safety_plans:
        for plan in safety_plans:
            safety_hist[plan.level] = safety_hist.get(plan.level, 0) + 1

    scores = [a.alertness_score for a in assessments]
    return {
        "scenario": scenario,
        "total_frames": len(assessments),
        "avg_alertness": round(sum(scores) / len(scores), 2),
        "min_alertness": min(scores),
        "max_perclos_p80": max(a.perclos_p80 for a in assessments),
        "low_light_frames": sum(1 for a in assessments if a.low_light_warning),
        "bright_glare_frames": sum(1 for a in assessments if a.bright_glare_warning),
        "critical_microsleep_frames": histogram.get("Critical Microsleep", 0),
        "drowsy_frames": histogram.get("Drowsy", 0),
        "distracted_frames": histogram.get("Distracted", 0),
        "final_state": assessments[-1].state,
        "final_safety_level": safety_plans[-1].level if safety_plans else "N/A",
        "state_histogram": histogram,
        "safety_level_histogram": safety_hist,
    }


def run_simulation(
    scenario: str = "gradual_fatigue",
    fps: float = 10.0,
    jsonl_out: str | None = None,
    speed_kmh: float = 70.0,
) -> dict[str, Any]:
    """Execute a complete multi-modal + safety simulation and optionally write JSONL logs."""
    engine = MultimodalFusionEngine(calibration_samples=25, perclos_window_sec=10.0)
    rules = SafetyRuleEngine()
    vehicle = VehicleContext(speed_kmh=speed_kmh)

    frames = list(generate_scenario_stream(scenario, fps=fps))
    assessments: list[FatigueAssessment] = []
    plans: list[SafetyActionPlan] = []
    for obs in frames:
        res = engine.step(obs)
        plan = rules.evaluate(
            res,
            ambient_luma=obs.ambient_luma,
            face_present=obs.face_present,
            high_clip_ratio=obs.high_clip_ratio,
            vehicle=vehicle,
        )
        assessments.append(res)
        plans.append(plan)

    if jsonl_out:
        out_path = Path(jsonl_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for a, p in zip(assessments, plans):
                fh.write(json.dumps({"assessment": a.to_dict(), "safety": p.to_dict()}, ensure_ascii=False) + "\n")

    summary = summarize_assessments(assessments, safety_plans=plans, scenario=scenario)
    summary["baseline_ear"] = engine.baseline.baseline_ear
    summary["adaptive_ear_threshold"] = engine.baseline.adaptive_ear_threshold
    return summary


class AsyncTelemetryWriter:
    """Non-blocking daemon JSONL logger preventing disk I/O latency inside hot capture loops."""

    def __init__(self, out_path: str, max_queue: int = 256):
        import queue
        import threading

        self.path = Path(out_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[Optional[str]] = queue.Queue(maxsize=max_queue)
        self.dropped_count: int = 0
        self._fh = self.path.open("w", encoding="utf-8")
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            self._fh.write(item + "\n")
            self._queue.task_done()
        self._fh.flush()

    def write_record(self, record: dict[str, Any]) -> bool:
        import queue

        payload = json.dumps(record, ensure_ascii=False)
        try:
            self._queue.put_nowait(payload)
            return True
        except queue.Full:
            self.dropped_count += 1
            return False

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=2.0)
        self._fh.close()

