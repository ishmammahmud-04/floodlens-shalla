"""
FLOODLENS v2 -- Cloud AI & IoT Decision Server (FastAPI)

Unifies the FLOODLENS software stack behind a clean REST API (Option B Cloud AI):
  - GET  /status     : Server health, ML model status, latest Shalla risk tier
  - GET  /predict    : Live +24h/+48h/+72h ML experimental water-extent & uncertainty outlook
  - GET  /priority   : Explainable Union Priority & What-If simulation endpoint
  - POST /alert      : Backward-compatible receiver for risk_engine.py & Page 5
  - POST /telemetry  : Cloud AI endpoint for ESP32 + MPU-6050 sensor fusion
                       (evaluates tilt/shock stability + fuses with Shalla flood tier
                        and returns LED/buzzer/mission-mode JSON commands)

Usage:
    python -m uvicorn cloud_ai_server:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import math
import os
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

import ml_outlook
import multi_source_fetcher
import priority_engine
import risk_engine

app = FastAPI(
    title="FLOODLENS v2 Cloud AI Server",
    version="2.0.0",
    description="Multi-source experimental water-extent outlook, explainable union priority, and ESP32 Cloud AI decision backend.",
)

STATE: dict[str, Any] = {
    "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "last_alert": None,
    "last_telemetry": None,
    "telemetry_count": 0,
}


class AlertPayload(BaseModel):
    obs_date: str
    risk_level: str
    action: str
    water_area_km2: float
    water_pct_of_shalla: float
    valid_coverage_pct: float | None = None
    reason: str | None = None


class TelemetryPayload(BaseModel):
    device_id: str = Field(default="esp32-shalla-01", max_length=64)
    pitch_deg: float = Field(..., description="MPU-6050 pitch angle in degrees")
    roll_deg: float = Field(..., description="MPU-6050 roll angle in degrees")
    accel_g: float = Field(default=1.0, description="Total acceleration magnitude in g (~1.0 at rest)")
    gyro_dps: float = Field(default=0.0, description="Angular rate magnitude in deg/s")
    battery_v: float | None = Field(default=None, description="Optional node battery voltage")


def _latest_shalla_risk() -> dict[str, Any]:
    if STATE["last_alert"] is not None:
        return dict(STATE["last_alert"])
    try:
        df = risk_engine.load_historical_data(ml_outlook.HIST_CSV_DEFAULT)
        latest = df.iloc[-1]
        prev = risk_engine.find_previous_same_pass(df, latest)
        return risk_engine.evaluate_observation(latest, prev)
    except Exception as err:
        return {
            "obs_date": None,
            "risk_level": "UNKNOWN",
            "action": "HOLD_NO_SIGNAL",
            "reason": f"Could not load local Sentinel-1 CSV: {err}",
        }


def evaluate_esp32_stability(t: TelemetryPayload, flood_risk_level: str) -> dict[str, Any]:
    """
    Cloud AI physical stability + satellite flood-mode fusion for ESP32 DevKit V1 + MPU-6050.
    Tightens tilt limits automatically during HIGH flood conditions.
    """
    tilt_mag = round(math.hypot(t.pitch_deg, t.roll_deg), 2)
    shock_dev = round(abs(t.accel_g - 1.0), 3)

    capsize_deg = 28.0 if flood_risk_level == "HIGH" else 35.0
    caution_deg = 14.0 if flood_risk_level == "HIGH" else 18.0

    if tilt_mag >= capsize_deg or shock_dev >= 0.85 or t.gyro_dps >= 120.0:
        stability = "CAPSIZE_RISK"
    elif tilt_mag >= caution_deg or shock_dev >= 0.35 or t.gyro_dps >= 50.0:
        stability = "CAUTION"
    else:
        stability = "STABLE"

    led_map = {
        "LOW": "GREEN",
        "MODERATE": "YELLOW",
        "HIGH": "RED",
        "UNKNOWN": "SAFE_HOLD",
    }
    led = led_map.get(flood_risk_level, "SAFE_HOLD")
    buzzer = (flood_risk_level == "HIGH") or (stability == "CAPSIZE_RISK")

    if stability == "CAPSIZE_RISK":
        mission_mode = "EMERGENCY_HALT"
        led = "RED"
    elif flood_risk_level == "UNKNOWN":
        mission_mode = "SAFE_HOLD_VERIFY"
    elif flood_risk_level == "HIGH":
        mission_mode = "HIGH_FLOOD_WATCH"
    elif flood_risk_level == "MODERATE":
        mission_mode = "ELEVATED_MONITORING"
    else:
        mission_mode = "NORMAL_MONITORING"

    return {
        "device_id": t.device_id,
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "satellite_risk_level": flood_risk_level,
        "stability_state": stability,
        "tilt_magnitude_deg": tilt_mag,
        "shock_deviation_g": shock_dev,
        "command": {
            "mission_mode": mission_mode,
            "led": led,
            "buzzer": buzzer,
            "failsafe_timeout_sec": 30,
        },
        "reason": (
            f"Satellite={flood_risk_level}, tilt={tilt_mag} deg (limit {capsize_deg} deg), "
            f"shock={shock_dev}g -> {mission_mode}"
        ),
    }


@app.get("/status")
def get_status() -> dict[str, Any]:
    latest = _latest_shalla_risk()
    model_ready = os.path.exists(ml_outlook.MODEL_PATH_DEFAULT)
    return {
        "status": "online",
        "service": "FLOODLENS v2 Cloud AI Server",
        "started_utc": STATE["started_utc"],
        "ml_model_ready": model_ready,
        "latest_risk_level": latest.get("risk_level"),
        "latest_obs_date": latest.get("obs_date"),
        "telemetry_received": STATE["telemetry_count"],
    }


@app.get("/predict")
def get_prediction(refresh_live: bool = Query(default=False)) -> dict[str, Any]:
    try:
        snap = multi_source_fetcher.fetch_snapshot() if refresh_live else None
        return ml_outlook.predict_horizons(override_snapshot=snap)
    except FileNotFoundError as err:
        raise HTTPException(status_code=503, detail=str(err))
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@app.get("/priority")
def get_priority(
    mode: str = Query(default="newly_mapped", pattern="^(newly_mapped|t2_peak|snapshot)$"),
    water_surge_pct: float = Query(default=0.0, ge=-50.0, le=50.0),
    extra_rain_3d_mm: float = Query(default=0.0, ge=0.0, le=500.0),
    boats: int = Query(default=10, ge=1, le=100),
) -> dict[str, Any]:
    try:
        base_df, context = priority_engine.load_core_union_table(mode=mode)
        res = priority_engine.score_unions(
            base_df,
            water_surge_pct=water_surge_pct,
            extra_rain_3d_mm=extra_rain_3d_mm,
            total_boats=boats,
            context_label=context,
        )
        return {
            "summary": res["summary"],
            "rankings": res["rankings"].to_dict(orient="records"),
        }
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))

@app.post("/api/risk")
@app.post("/alert")
def receive_alert(payload: AlertPayload) -> dict[str, Any]:
    STATE["last_alert"] = payload.model_dump()
    return {
        "accepted": True,
        "received_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "risk_level": payload.risk_level,
        "action": payload.action,
    }
@app.post("/alert")
def receive_alert(payload: AlertPayload) -> dict[str, Any]:
    STATE["last_alert"] = payload.model_dump()
    return {
        "accepted": True,
        "received_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "risk_level": payload.risk_level,
        "action": payload.action,
    }


@app.post("/telemetry")
def receive_telemetry(payload: TelemetryPayload) -> dict[str, Any]:
    latest = _latest_shalla_risk()
    flood_tier = str(latest.get("risk_level", "UNKNOWN"))
    decision = evaluate_esp32_stability(payload, flood_tier)
    STATE["last_telemetry"] = decision
    STATE["telemetry_count"] += 1
    return decision