import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

# ============================================================================
# FLOODLENS — Layer 2: Risk Classification & IoT JSON Dispatch Engine
# Note: Demonstration thresholds calibrated to historical Shalla observations
# (2024–2026). NOT a validated flood prediction or real-time warning model.
# ============================================================================

SHALLA_AREA_KM2 = 258.676932
SCHEMA_VERSION = "1.0"

# Documented demonstration rule thresholds
MIN_VALID_COVERAGE_PCT = 80.0
MODERATE_THRESHOLD_PCT = 25.0   # ~64.67 km²
HIGH_THRESHOLD_PCT = 60.0       # ~155.21 km²
MONSOON_MONTHS = {6, 7, 8, 9, 10}

REQUIRED_PAYLOAD_KEYS = {"system", "location", "risk_level", "water_area_km2", "action"}
VALID_RISK_LEVELS = {"LOW", "MODERATE", "HIGH", "UNKNOWN"}


def classify_pass(acq_time: str) -> str:
    if pd.isna(acq_time):
        return "Unknown"
    hhmm = int(acq_time)
    if 1150 <= hhmm <= 1159:
        return "~11:57 UTC (Variable)"
    if 1200 <= hhmm <= 1210:
        return "~12:05 UTC (Consistent)"
    if 2340 <= hhmm <= 2351:
        return "~23:48 UTC (Consistent)"
    if 2352 <= hhmm <= 2359:
        return "~23:56 UTC (Variable)"
    return f"Other ({acq_time})"


def load_historical_data(source) -> pd.DataFrame:
    df = pd.read_csv(source)
    df["obs_date"] = df["obs_date"].astype(str)
    df["obs_date_dt"] = pd.to_datetime(df["obs_date"])
    df = df.sort_values("obs_date_dt").reset_index(drop=True)
    df["acq_time"] = df["first_granule_id"].str.extract(r"T(\d{4})\d{2}Z")[0]
    df["sensor"] = df["first_granule_id"].str.extract(r"_(S1[A-Z])$")[0].fillna("Unknown")
    df["pass_slot"] = df["acq_time"].apply(classify_pass)
    df["is_consistent_pass"] = df["pass_slot"].str.contains("Consistent", na=False)
    return df


def find_previous_same_pass(df: pd.DataFrame, row: pd.Series) -> Optional[pd.Series]:
    prev_pool = df[
        (df["obs_date_dt"] < row["obs_date_dt"])
        & (df["pass_slot"] == row["pass_slot"])
        & (df["is_usable"] == 1)
    ]
    return prev_pool.iloc[-1] if not prev_pool.empty else None


def evaluate_observation(
    row: pd.Series,
    prev_same_pass_row: Optional[pd.Series] = None,
    mode: str = "HISTORICAL_REPLAY",
    location: str = "Shalla",
) -> Dict:
    """Convert one CSV row into a standardized, versioned FLOODLENS JSON message."""
    coverage = float(row["valid_coverage_pct"])
    is_usable = int(row["is_usable"])
    water_km2 = float(row["total_water_km2"])
    water_pct = float(row["water_pct_of_shalla"])
    month = int(row["obs_date_dt"].month)
    consistent = bool(row["is_consistent_pass"])

    # Guard 1: Never treat partial/masked observations as dry land
    if is_usable != 1 or coverage < MIN_VALID_COVERAGE_PCT:
        risk_level = "UNKNOWN"
        action = "HOLD_NO_SIGNAL"
        reason = (
            f"Insufficient valid coverage ({coverage:.2f}% < {MIN_VALID_COVERAGE_PCT:.0f}%). "
            "Missing pixels are never treated as dry land."
        )
    # Guard 2: Catch monsoon variable-pass radar under-detection (e.g., 2025-08-18)
    elif (not consistent) and (month in MONSOON_MONTHS) and (water_pct < MODERATE_THRESHOLD_PCT):
        risk_level = "UNKNOWN"
        action = "VERIFY_PASS_QUALITY"
        reason = (
            f"Variable pass ({row['pass_slot']}) during monsoon shows low mapped water "
            f"({water_pct:.1f}%); flagged for potential radar viewing-angle under-detection."
        )
    elif water_pct >= HIGH_THRESHOLD_PCT:
        risk_level = "HIGH"
        action = "ISSUE_WARNING"
        reason = (
            f"Historical mapped water reached {water_pct:.1f}% of Shalla "
            f"(>= {HIGH_THRESHOLD_PCT:.0f}% demo threshold)."
        )
    elif water_pct >= MODERATE_THRESHOLD_PCT:
        risk_level = "MODERATE"
        action = "INCREASE_MONITORING"
        reason = (
            f"Historical mapped water reached {water_pct:.1f}% of Shalla "
            f"({MODERATE_THRESHOLD_PCT:.0f}%–<{HIGH_THRESHOLD_PCT:.0f}% demo threshold)."
        )
    else:
        risk_level = "LOW"
        action = "NORMAL_MONITORING"
        reason = (
            f"Historical mapped water is {water_pct:.1f}% of Shalla "
            f"(< {MODERATE_THRESHOLD_PCT:.0f}% demo threshold)."
        )

    delta_km2 = None
    delta_ref_date = None
    if prev_same_pass_row is not None:
        delta_km2 = round(water_km2 - float(prev_same_pass_row["total_water_km2"]), 2)
        delta_ref_date = str(prev_same_pass_row["obs_date"])

    return {
        "schema_version": SCHEMA_VERSION,
        "message_id": str(uuid.uuid4())[:8],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "system": "FLOODLENS",
        "location": location,
        "obs_date": str(row["obs_date"]),
        "risk_level": risk_level,
        "water_area_km2": round(water_km2, 2),
        "water_pct_of_shalla": round(water_pct, 2),
        "valid_coverage_pct": round(coverage, 2),
        "delta_same_pass_km2": delta_km2,
        "delta_ref_date": delta_ref_date,
        "sensor": str(row["sensor"]),
        "pass_slot": str(row["pass_slot"]),
        "consistent_pass": consistent,
        "action": action,
        "mode": mode,
        "reason": reason,
    }


def validate_payload(payload: Dict) -> Tuple[bool, List[str]]:
    errors = []
    if not isinstance(payload, dict):
        return False, ["Payload must be a JSON object."]
    missing = REQUIRED_PAYLOAD_KEYS - set(payload.keys())
    if missing:
        errors.append(f"Missing required keys: {sorted(missing)}")
    if payload.get("risk_level") not in VALID_RISK_LEVELS:
        errors.append(f"Invalid risk_level: {payload.get('risk_level')}")
    try:
        area = float(payload.get("water_area_km2", -1))
        if area < 0:
            errors.append("water_area_km2 cannot be negative.")
    except (TypeError, ValueError):
        errors.append("water_area_km2 must be numeric.")
    return len(errors) == 0, errors


def check_receiver_status(base_url: str, timeout: int = 3) -> Tuple[bool, str]:
    url = base_url.rstrip("/") + "/status"
    try:
        resp = requests.get(url, timeout=timeout)
        return resp.ok, f"HTTP {resp.status_code}: {resp.text}"
    except requests.exceptions.RequestException as err:
        return False, str(err)


def send_payload(
    payload: Dict,
    base_url: str = "http://127.0.0.1:8000",
    dry_run: bool = True,
    timeout: int = 5,
) -> Dict:
    is_valid, errors = validate_payload(payload)
    if not is_valid:
        return {
            "ok": False,
            "mode": "VALIDATION_ERROR",
            "status_code": None,
            "response": "; ".join(errors),
            "target_url": None,
        }

    target_url = base_url.rstrip("/") + "/api/risk"
    if dry_run:
        return {
            "ok": True,
            "mode": "DRY_RUN",
            "status_code": None,
            "response": "Validated locally — no network packet sent (dry-run mode).",
            "target_url": target_url,
        }

    try:
        resp = requests.post(target_url, json=payload, timeout=timeout)
        return {
            "ok": resp.ok,
            "mode": "HTTP_POST",
            "status_code": resp.status_code,
            "response": resp.text,
            "target_url": target_url,
        }
    except requests.exceptions.RequestException as err:
        return {
            "ok": False,
            "mode": "HTTP_ERROR",
            "status_code": None,
            "response": str(err),
            "target_url": target_url,
        }


if __name__ == "__main__":
    import json

    data = load_historical_data("FLOODLENS_Shalla_Historical_Water_Extent_2024_2026.csv")
    anchor_dates = ["2025-04-06", "2024-11-13", "2025-06-17", "2025-08-18", "2026-12-16"]
    print("=== FLOODLENS Risk Engine Check (Dry-Run) ===")
    for d in anchor_dates:
        row = data[data["obs_date"] == d].iloc[0]
        msg = evaluate_observation(row, find_previous_same_pass(data, row))
        res = send_payload(msg, dry_run=True)
        print(
            f"[{d}] -> {msg['risk_level']:8s} | {msg['action']:20s} | "
            f"{msg['water_area_km2']:6.2f} km² | ok={res['ok']}"
        )
    print("\nSample JSON (2025-06-17):")
    sample_row = data[data["obs_date"] == "2025-06-17"].iloc[0]
    print(json.dumps(evaluate_observation(sample_row, find_previous_same_pass(data, sample_row)), indent=2))