import json
import math
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

# ============================================================================
# FLOODLENS — Layer 2: Monitoring Tier Classification & IoT JSON Dispatch Engine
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

# Message freshness window for generated_at_utc (obs_date is historical, never checked for staleness)
MAX_MESSAGE_AGE_SECONDS = 3600
MAX_FUTURE_SKEW_SECONDS = 300

REQUIRED_PAYLOAD_KEYS = {
    "system",
    "location",
    "obs_date",
    "risk_level",
    "water_area_km2",
    "valid_coverage_pct",
    "action",
}
VALID_RISK_LEVELS = {"LOW", "MODERATE", "HIGH", "UNKNOWN"}
VALID_ACTIONS_BY_RISK = {
    "LOW": {"NORMAL_MONITORING"},
    "MODERATE": {"INCREASE_MONITORING"},
    "HIGH": {"PRIORITIZE_FIELD_ASSESSMENT"},
    "UNKNOWN": {"HOLD_NO_SIGNAL", "VERIFY_PASS_QUALITY"},
}
VALID_ACTIONS = set().union(*VALID_ACTIONS_BY_RISK.values())


def _parse_finite_float(value) -> Tuple[Optional[float], bool]:
    if isinstance(value, bool) or value is None:
        return None, False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None, False
    if not math.isfinite(num):
        return None, False
    return num, True


def _is_valid_obs_date(value) -> bool:
    if not isinstance(value, str) or len(value) != 10:
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def _parse_iso_utc(value) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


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
    coverage, cov_ok = _parse_finite_float(row.get("valid_coverage_pct"))
    water_km2, area_ok = _parse_finite_float(row.get("total_water_km2"))
    water_pct, pct_ok = _parse_finite_float(row.get("water_pct_of_shalla"))
    try:
        is_usable = int(row["is_usable"])
    except (KeyError, TypeError, ValueError):
        is_usable = 0

    month = int(row["obs_date_dt"].month)
    consistent = bool(row["is_consistent_pass"])

    # Guard 0: Reject non-finite or out-of-range measurements instead of letting NaN bypass checks
    if (
        not cov_ok
        or not area_ok
        or not pct_ok
        or coverage < 0.0
        or coverage > 100.0
        or water_km2 < 0.0
        or water_pct < 0.0
        or water_pct > 100.0
    ):
        risk_level = "UNKNOWN"
        action = "HOLD_NO_SIGNAL"
        reason = "Invalid, out-of-range, or non-finite satellite measurement; held safely as UNKNOWN."
    # Guard 1: Never treat partial/masked observations as dry land
    elif is_usable != 1 or coverage < MIN_VALID_COVERAGE_PCT:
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
        action = "PRIORITIZE_FIELD_ASSESSMENT"
        reason = (
            f"Historical mapped water reached {water_pct:.1f}% of Shalla "
            f"(>= {HIGH_THRESHOLD_PCT:.0f}% demo threshold); prioritize field assessment."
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
    if prev_same_pass_row is not None and area_ok and water_km2 >= 0.0:
        prev_km2, prev_ok = _parse_finite_float(prev_same_pass_row.get("total_water_km2"))
        if prev_ok and prev_km2 >= 0.0:
            delta_km2 = round(water_km2 - prev_km2, 2)
            delta_ref_date = str(prev_same_pass_row["obs_date"])

    return {
        "schema_version": SCHEMA_VERSION,
        "message_id": str(uuid.uuid4())[:8],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "system": "FLOODLENS",
        "location": location,
        "obs_date": str(row["obs_date"]),
        "risk_level": risk_level,
        "water_area_km2": round(water_km2, 2) if (area_ok and water_km2 >= 0.0) else None,
        "water_pct_of_shalla": round(water_pct, 2) if (pct_ok and 0.0 <= water_pct <= 100.0) else None,
        "valid_coverage_pct": round(coverage, 2) if (cov_ok and 0.0 <= coverage <= 100.0) else None,
        "delta_same_pass_km2": delta_km2,
        "delta_ref_date": delta_ref_date,
        "sensor": str(row["sensor"]),
        "pass_slot": str(row["pass_slot"]),
        "consistent_pass": consistent,
        "action": action,
        "mode": mode,
        "reason": reason,
    }


def validate_payload(
    payload: Dict,
    max_age_seconds: Optional[int] = MAX_MESSAGE_AGE_SECONDS,
    now_utc: Optional[datetime] = None,
) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not isinstance(payload, dict):
        return False, ["Payload must be a JSON object."]

    missing = REQUIRED_PAYLOAD_KEYS - set(payload.keys())
    if missing:
        errors.append(f"Missing required keys: {sorted(missing)}")

    if "system" in payload and payload.get("system") != "FLOODLENS":
        errors.append(f"Invalid system identifier: {payload.get('system')!r} (expected 'FLOODLENS').")

    if "location" in payload:
        loc = payload.get("location")
        if not isinstance(loc, str) or not loc.strip():
            errors.append("location must be a non-empty string.")

    if "obs_date" in payload and not _is_valid_obs_date(payload.get("obs_date")):
        errors.append(f"Invalid obs_date: {payload.get('obs_date')!r} (expected YYYY-MM-DD).")

    risk = payload.get("risk_level")
    risk_valid = isinstance(risk, str) and risk in VALID_RISK_LEVELS
    if "risk_level" in payload and not risk_valid:
        errors.append(f"Invalid risk_level: {risk!r}")

    action = payload.get("action")
    if "action" in payload:
        if not isinstance(action, str) or action not in VALID_ACTIONS:
            errors.append(f"Invalid action: {action!r}")
        elif risk_valid and action not in VALID_ACTIONS_BY_RISK[risk]:
            errors.append(f"Action {action!r} does not match risk_level {risk!r}.")

    if "water_area_km2" in payload:
        area, ok = _parse_finite_float(payload.get("water_area_km2"))
        if not ok:
            errors.append("water_area_km2 must be a finite number.")
        elif area < 0.0:
            errors.append("water_area_km2 cannot be negative.")

    if "valid_coverage_pct" in payload:
        cov, ok = _parse_finite_float(payload.get("valid_coverage_pct"))
        if not ok:
            errors.append("valid_coverage_pct must be a finite number.")
        elif cov < 0.0 or cov > 100.0:
            errors.append("valid_coverage_pct must be between 0 and 100.")

    if "water_pct_of_shalla" in payload and payload.get("water_pct_of_shalla") is not None:
        wpct, ok = _parse_finite_float(payload.get("water_pct_of_shalla"))
        if not ok:
            errors.append("water_pct_of_shalla must be a finite number.")
        elif wpct < 0.0 or wpct > 100.0:
            errors.append("water_pct_of_shalla must be between 0 and 100.")

    if "generated_at_utc" in payload:
        gen_dt = _parse_iso_utc(payload.get("generated_at_utc"))
        if gen_dt is None:
            errors.append(f"Invalid generated_at_utc timestamp: {payload.get('generated_at_utc')!r}")
        elif max_age_seconds is not None:
            ref_now = now_utc or datetime.now(timezone.utc)
            age_s = (ref_now - gen_dt).total_seconds()
            if age_s > max_age_seconds:
                errors.append(
                    f"Message timestamp is stale ({int(age_s)}s old > {max_age_seconds}s max)."
                )
            elif age_s < -MAX_FUTURE_SKEW_SECONDS:
                errors.append(
                    f"Message timestamp is too far in the future ({int(-age_s)}s ahead)."
                )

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

    try:
        body = json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as err:
        return {
            "ok": False,
            "mode": "VALIDATION_ERROR",
            "status_code": None,
            "response": f"Payload serialization failed: {err}",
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
        resp = requests.post(
            target_url,
            data=body.encode("utf-8"),
            headers={"Content-Type": "application/json"},
            timeout=timeout,
        )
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
    data = load_historical_data("FLOODLENS_Shalla_Historical_Water_Extent_2024_2026.csv")
    anchor_dates = ["2025-04-06", "2024-11-13", "2025-06-17", "2025-08-18", "2026-12-16"]
    print("=== FLOODLENS Risk Engine Check (Dry-Run) ===")
    for d in anchor_dates:
        row = data[data["obs_date"] == d].iloc[0]
        msg = evaluate_observation(row, find_previous_same_pass(data, row))
        res = send_payload(msg, dry_run=True)
        print(
            f"[{d}] -> {msg['risk_level']:8s} | {msg['action']:27s} | "
            f"{msg['water_area_km2']:6.2f} km² | ok={res['ok']}"
        )
    print("\nSample JSON (2025-06-17):")
    sample_row = data[data["obs_date"] == "2025-06-17"].iloc[0]
    print(json.dumps(evaluate_observation(sample_row, find_previous_same_pass(data, sample_row)), indent=2))