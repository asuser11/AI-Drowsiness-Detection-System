"""Optional FastAPI / REST Telemetry & Evaluation API for the DMS Cockpit UI.

Pure-Python handler functions (`evaluate_payload`, `simulate_payload`) work independently
for direct unit testing, while `create_app()` mounts FastAPI routes when `fastapi` is installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from .fusion import MultimodalFusionEngine, ObservationFrame
    from .safety_rules import SafetyRuleEngine, VehicleContext
    from .telemetry import SCENARIOS, run_simulation
except ImportError:
    from fusion import MultimodalFusionEngine, ObservationFrame
    from safety_rules import SafetyRuleEngine, VehicleContext
    from telemetry import SCENARIOS, run_simulation

_ENGINE = MultimodalFusionEngine(calibration_samples=25)
_SAFETY = SafetyRuleEngine()


def evaluate_payload(
    payload: dict[str, Any],
    engine: MultimodalFusionEngine | None = None,
    safety_engine: SafetyRuleEngine | None = None,
) -> tuple[int, dict[str, Any]]:
    """Validate incoming sensor JSON and evaluate fused fatigue + safety action plan."""
    if not isinstance(payload, dict):
        return 400, {"status": "error", "message": "Request body must be a JSON object."}

    try:
        timestamp_sec = float(payload.get("timestamp_sec", 0.0))
        ear_raw = payload.get("ear")
        ear = float(ear_raw) if ear_raw is not None else None
        mar = float(payload.get("mar", 0.0))
        cnn_raw = payload.get("cnn_closed_prob")
        cnn_prob = float(cnn_raw) if cnn_raw is not None else None
        yaw_deg = float(payload.get("yaw_deg", 0.0))
        pitch_deg = float(payload.get("pitch_deg", 0.0))
        roll_deg = float(payload.get("roll_deg", 0.0))
        ambient_luma = float(payload.get("ambient_luma", 128.0))
        high_clip_ratio = float(payload.get("high_clip_ratio", 0.0))
        ir_mode = bool(payload.get("ir_mode", False))
        face_present = bool(payload.get("face_present", True))
        speed_kmh = float(payload.get("speed_kmh", 65.0))
        continuous_driving_min = float(payload.get("continuous_driving_min", 0.0))
    except (TypeError, ValueError) as exc:
        return 400, {"status": "error", "message": f"Invalid numeric field: {exc}"}

    if cnn_prob is not None and not (0.0 <= cnn_prob <= 1.0):
        return 400, {"status": "error", "message": "cnn_closed_prob must be between 0.0 and 1.0."}

    active_engine = engine if engine is not None else _ENGINE
    active_safety = safety_engine if safety_engine is not None else _SAFETY

    assessment = active_engine.step(
        ObservationFrame(
            timestamp_sec=timestamp_sec,
            ear=ear,
            mar=mar,
            cnn_closed_prob=cnn_prob,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            ambient_luma=ambient_luma,
            high_clip_ratio=high_clip_ratio,
            ir_mode=ir_mode,
            face_present=face_present,
        )
    )
    plan = active_safety.evaluate(
        assessment,
        ambient_luma=ambient_luma,
        face_present=face_present,
        high_clip_ratio=high_clip_ratio,
        vehicle=VehicleContext(
            speed_kmh=speed_kmh,
            continuous_driving_min=continuous_driving_min,
            ir_camera_active=ir_mode,
        ),
    )
    return 200, {"status": "ok", "assessment": assessment.to_dict(), "safety": plan.to_dict()}


def simulate_payload(scenario: str, fps: float = 10.0) -> tuple[int, dict[str, Any]]:
    """Run headless scenario simulation endpoint handler."""
    try:
        return 200, {"status": "ok", "summary": run_simulation(scenario=scenario, fps=fps)}
    except ValueError as exc:
        return 400, {"status": "error", "message": str(exc)}


def create_app():
    """Create FastAPI ASGI app exposing DMS evaluation, scenarios, and static dashboard."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, JSONResponse

    app = FastAPI(title="AI Drowsiness Detection DMS v3.0", version="3.0.0")
    local_engine = MultimodalFusionEngine(calibration_samples=25)
    local_safety = SafetyRuleEngine()
    web_index = Path(__file__).resolve().parent.parent / "web" / "index.html"

    @app.get("/api/v1/health")
    def health():
        return {"status": "ok", "version": "3.0.0", "calibrated": local_engine.baseline.calibrated}

    @app.get("/api/v1/scenarios")
    def list_scenarios():
        return {"scenarios": list(SCENARIOS)}

    @app.post("/api/v1/evaluate")
    def evaluate(body: dict[str, Any]):
        code, resp = evaluate_payload(body, engine=local_engine, safety_engine=local_safety)
        if code != 200:
            raise HTTPException(status_code=code, detail=resp["message"])
        return JSONResponse(content=resp, status_code=200)

    @app.post("/api/v1/reset")
    def reset_session():
        nonlocal local_engine, local_safety
        local_engine = MultimodalFusionEngine(calibration_samples=25)
        local_safety = SafetyRuleEngine()
        return {"status": "ok", "message": "Session baseline, behavior profile, and temporal trackers reset."}

    @app.get("/api/v1/simulate/{scenario}")
    def simulate(scenario: str, fps: float = 10.0):
        code, resp = simulate_payload(scenario, fps=fps)
        if code != 200:
            raise HTTPException(status_code=code, detail=resp["message"])
        return resp

    @app.get("/")
    def dashboard():
        if web_index.is_file():
            return FileResponse(str(web_index))
        return {"message": "web/index.html not found; API endpoints ready at /docs"}

    return app
