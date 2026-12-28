"""
FLOODLENS — Software Freeze Verification Suite

Checks:
1. Required CSV files exist and pass schema + area reconciliation checks.
2. risk_engine.py edge cases (LOW, MODERATE, HIGH, UNKNOWN safety guards).
3. Offline payload validation (missing fields, bad tier, negative area,
   NaN/Inf, out-of-range coverage, invalid/stale timestamps).
4. Optional live HTTP checks directly against POST /api/risk (all 12 blueprint cases
   including malformed JSON, raw NaN/Infinity bodies, and wrong endpoint 404).
5. Secret hygiene (.secrets/ in .gitignore, optional git ls-files check).

Usage:
    python verify_software.py
    python verify_software.py --receiver-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Tuple

import pandas as pd

import risk_engine

HIST_CSV = "FLOODLENS_Shalla_Historical_Water_Extent_2024_2026.csv"
UPAZILA_CHANGE_CSV = "FLOODLENS_Shalla_Change_2025-04-06_to_2025-06-17.csv"
UNION_CHANGE_PATTERN = "FLOODLENS_Shalla_Unions_Change_*.csv"
UNION_SNAPSHOT_CSV = "FLOODLENS_Shalla_Unions_Snapshots.csv"
CORE_UNIONS = {"Shalla", "Atgaon", "Bahara", "Habibpur"}
VERIFIED_SHALLA_KM2 = 258.676932

EXPECTED_RESULTS = {
    "2025-04-06": ("LOW", {"NORMAL_MONITORING"}),
    "2024-11-13": ("MODERATE", {"INCREASE_MONITORING"}),
    "2025-06-17": ("HIGH", {"PRIORITIZE_FIELD_ASSESSMENT"}),
    "2025-08-18": ("UNKNOWN", {"VERIFY_PASS_QUALITY", "HOLD_NO_SIGNAL"}),
    "2026-12-16": ("UNKNOWN", {"HOLD_NO_SIGNAL"}),
}


class Checker:
    def __init__(self) -> None:
        self.passed = 0
        self.warned = 0
        self.failed = 0

    def ok(self, label: str, detail: str = "") -> None:
        self.passed += 1
        suffix = f" — {detail}" if detail else ""
        print(f"[PASS] {label}{suffix}")

    def warn(self, label: str, detail: str = "") -> None:
        self.warned += 1
        suffix = f" — {detail}" if detail else ""
        print(f"[WARN] {label}{suffix}")

    def fail(self, label: str, detail: str = "") -> None:
        self.failed += 1
        suffix = f" — {detail}" if detail else ""
        print(f"[FAIL] {label}{suffix}")


def _make_base_payload(
    risk_level: str = "HIGH",
    action: str = "PRIORITIZE_FIELD_ASSESSMENT",
    water_area_km2: float = 196.89,
    valid_coverage_pct: float = 99.5,
    obs_date: str = "2025-06-17",
    generated_at_utc: str | None = None,
) -> dict:
    ts = generated_at_utc if generated_at_utc is not None else datetime.now(timezone.utc).isoformat(timespec="seconds")
    return {
        "schema_version": risk_engine.SCHEMA_VERSION,
        "message_id": "verify01",
        "generated_at_utc": ts,
        "system": "FLOODLENS",
        "location": "Shalla",
        "obs_date": obs_date,
        "risk_level": risk_level,
        "water_area_km2": water_area_km2,
        "valid_coverage_pct": valid_coverage_pct,
        "action": action,
        "mode": "VERIFICATION_TEST",
    }


def check_csvs(chk: Checker) -> pd.DataFrame | None:
    print("\n=== 1. Data & Reconciliation Checks ===")
    if not os.path.exists(HIST_CSV):
        chk.fail("Historical CSV missing", HIST_CSV)
        return None
    df = risk_engine.load_historical_data(HIST_CSV)
    usable = int((df["is_usable"] == 1).sum())
    chk.ok("Historical CSV loaded", f"{len(df)} dates ({usable} usable)")

    if os.path.exists(UPAZILA_CHANGE_CSV):
        cdf = pd.read_csv(UPAZILA_CHANGE_CSV)
        chk.ok("Upazila change CSV present", f"{len(cdf)} row(s)")
    else:
        chk.warn(
            "Upazila change CSV not found (Page 3 uses fallback verified constants)",
            UPAZILA_CHANGE_CSV,
        )

    union_files = sorted(glob.glob(UNION_CHANGE_PATTERN), reverse=True)
    if not union_files:
        chk.fail("Union change CSV missing", UNION_CHANGE_PATTERN)
    else:
        udf = pd.read_csv(union_files[0])
        udf["union_name"] = udf["union_name"].astype(str).str.strip()
        present = set(udf["union_name"]).intersection(CORE_UNIONS)
        if present == CORE_UNIONS:
            core = udf[udf["union_name"].isin(CORE_UNIONS)]
            total_area = float(udf["union_area_km2"].sum())
            core_area = float(core["union_area_km2"].sum())
            diff = abs(total_area - VERIFIED_SHALLA_KM2)
            if diff <= 1.0:
                chk.ok(
                    "Union change CSV verified",
                    f"{len(udf)} polygons ({total_area:.2f} km² total; "
                    f"4 core unions = {core_area:.2f} km², diff vs ADM3 = {diff:.4f} km²)",
                )
            else:
                chk.warn(
                    "Union total area differs from ADM3 by >1 km²",
                    f"total={total_area:.2f} vs ADM3={VERIFIED_SHALLA_KM2:.2f}",
                )
        else:
            missing = sorted(CORE_UNIONS - present)
            chk.fail("Union change CSV missing core union(s)", ", ".join(missing))

    if not os.path.exists(UNION_SNAPSHOT_CSV):
        chk.warn("Union snapshot CSV missing", UNION_SNAPSHOT_CSV)
    else:
        sdf = pd.read_csv(UNION_SNAPSHOT_CSV)
        sdf["union_name"] = sdf["union_name"].astype(str).str.strip()
        n_dates = sdf["obs_date"].nunique()
        present_s = set(sdf["union_name"]).intersection(CORE_UNIONS)
        if present_s == CORE_UNIONS:
            chk.ok(
                "Union snapshot CSV verified",
                f"{len(sdf)} rows across {n_dates} date(s); latest={sdf['obs_date'].max()}",
            )
        else:
            chk.fail(
                "Union snapshot CSV missing core union(s)",
                ", ".join(sorted(CORE_UNIONS - present_s)),
            )

    return df


def check_risk_engine(chk: Checker, df: pd.DataFrame) -> dict[str, dict]:
    print("\n=== 2. Risk Engine Edge-Case Checks ===")
    tier_payloads: dict[str, dict] = {}
    for obs_date, (expected_tier, expected_actions) in EXPECTED_RESULTS.items():
        matches = df[df["obs_date"] == obs_date]
        if matches.empty:
            chk.warn(f"Test date {obs_date} not in CSV", f"expected {expected_tier}")
            continue
        row = matches.iloc[0]
        prev = risk_engine.find_previous_same_pass(df, row)
        payload = risk_engine.evaluate_observation(row, prev)
        actual_tier = payload.get("risk_level")
        actual_action = payload.get("action")
        if actual_tier == expected_tier and actual_action in expected_actions:
            chk.ok(
                f"{obs_date} -> {actual_tier}",
                f"action={actual_action}, water={payload.get('water_pct_of_shalla')}%",
            )
        else:
            chk.fail(
                f"{obs_date} mismatch",
                f"expected=({expected_tier}, {sorted(expected_actions)}), "
                f"got=({actual_tier}, {actual_action}), reason={payload.get('reason')}",
            )
        tier_payloads.setdefault(expected_tier, payload)

    sample = tier_payloads.get("HIGH")
    if sample is not None:
        res = risk_engine.send_payload(
            sample, base_url="http://127.0.0.1:8000", dry_run=True
        )
        if res.get("ok") and res.get("mode") == "DRY_RUN":
            chk.ok("Dry-run send_payload()", f"mode={res['mode']}, response={res['response']}")
        else:
            chk.fail("Dry-run send_payload() failed", str(res))

    return tier_payloads


def check_payload_validation_offline(chk: Checker) -> None:
    print("\n=== 3. Offline Payload Validation Checks ===")
    missing_payload = _make_base_payload()
    missing_payload.pop("valid_coverage_pct")

    bad_cases = [
        ("Missing required field", missing_payload),
        ("Invalid risk_level", _make_base_payload(risk_level="EXTREME")),
        ("Mismatched action for HIGH", _make_base_payload(risk_level="HIGH", action="NORMAL_MONITORING")),
        ("Negative water_area_km2", _make_base_payload(water_area_km2=-5.0)),
        ("NaN water_area_km2", _make_base_payload(water_area_km2=float("nan"))),
        ("Infinity water_area_km2", _make_base_payload(water_area_km2=float("inf"))),
        ("-Infinity water_area_km2", _make_base_payload(water_area_km2=float("-inf"))),
        ("Coverage > 100%", _make_base_payload(valid_coverage_pct=105.0)),
        ("Coverage < 0%", _make_base_payload(valid_coverage_pct=-1.0)),
        ("Invalid obs_date", _make_base_payload(obs_date="2025-13-45")),
        ("Invalid generated_at_utc", _make_base_payload(generated_at_utc="not-a-timestamp")),
        ("Stale generated_at_utc", _make_base_payload(generated_at_utc="2020-01-01T00:00:00+00:00")),
    ]

    for label, bad in bad_cases:
        ok, errs = risk_engine.validate_payload(bad)
        if not ok:
            chk.ok(f"Rejected offline: {label}", errs[0])
        else:
            chk.fail(f"Should have rejected offline: {label}")


def _post_raw_json(url: str, raw_body: bytes) -> Tuple[int, str]:
    req = urllib.request.Request(
        url,
        data=raw_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")[:240]
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8", errors="replace")[:240]


def check_live_receiver(chk: Checker, base_url: str, tier_payloads: dict[str, dict]) -> None:
    print(f"\n=== 4. Live Receiver Checks ({base_url}/api/risk) ===")
    ok, msg = risk_engine.check_receiver_status(base_url)
    if not ok:
        chk.fail("Receiver GET /status unreachable", msg)
        return
    chk.ok("Receiver GET /status online", str(msg))

    clean_base = base_url.rstrip("/")
    risk_url = f"{clean_base}/api/risk"

    # Cases 1-4: Valid LOW, MODERATE, HIGH, UNKNOWN payloads
    for tier in ("LOW", "MODERATE", "HIGH", "UNKNOWN"):
        payload = tier_payloads.get(tier)
        if payload is None:
            chk.warn(f"Live valid {tier} skipped", "no CSV anchor payload found")
            continue
        res = risk_engine.send_payload(payload, base_url=base_url, dry_run=False)
        if res.get("ok") and res.get("status_code") == 200:
            chk.ok(f"Live valid {tier} accepted", str(res.get("response")))
        else:
            chk.fail(f"Live valid {tier} rejected", str(res))

    # Cases 5-11: Invalid payloads sent directly to POST /api/risk
    missing = _make_base_payload()
    missing.pop("valid_coverage_pct")

    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    raw_reject_cases = [
        ("Missing required field", json.dumps(missing).encode("utf-8")),
        ("Malformed JSON", b"{not valid json"),
        ("Invalid risk tier", json.dumps(_make_base_payload(risk_level="EXTREME")).encode("utf-8")),
        ("Negative water_area_km2", json.dumps(_make_base_payload(water_area_km2=-3.5)).encode("utf-8")),
        (
            "Raw JSON NaN",
            (
                f'{{"system":"FLOODLENS","location":"Shalla","obs_date":"2025-06-17",'
                f'"risk_level":"HIGH","water_area_km2":NaN,"valid_coverage_pct":99.0,'
                f'"action":"PRIORITIZE_FIELD_ASSESSMENT","generated_at_utc":"{ts}"}}'
            ).encode("utf-8"),
        ),
        (
            "Raw JSON Infinity",
            (
                f'{{"system":"FLOODLENS","location":"Shalla","obs_date":"2025-06-17",'
                f'"risk_level":"HIGH","water_area_km2":Infinity,"valid_coverage_pct":99.0,'
                f'"action":"PRIORITIZE_FIELD_ASSESSMENT","generated_at_utc":"{ts}"}}'
            ).encode("utf-8"),
        ),
        ("Coverage > 100%", json.dumps(_make_base_payload(valid_coverage_pct=105.0)).encode("utf-8")),
        ("Coverage < 0%", json.dumps(_make_base_payload(valid_coverage_pct=-2.0)).encode("utf-8")),
        ("Invalid obs_date", json.dumps(_make_base_payload(obs_date="2025-13-45")).encode("utf-8")),
        ("Invalid timestamp", json.dumps(_make_base_payload(generated_at_utc="not-a-timestamp")).encode("utf-8")),
        ("Stale timestamp", json.dumps(_make_base_payload(generated_at_utc="2020-01-01T00:00:00+00:00")).encode("utf-8")),
    ]

    for label, raw in raw_reject_cases:
        code, body = _post_raw_json(risk_url, raw)
        if code in (400, 422):
            chk.ok(f"Live /api/risk rejected: {label}", f"HTTP {code}")
        else:
            chk.fail(f"Live /api/risk failed to reject: {label}", f"HTTP {code}: {body}")

    # Case 12: Wrong endpoint must return 404
    bad_url = f"{clean_base}/wrong-endpoint"
    code, body = _post_raw_json(bad_url, json.dumps(_make_base_payload()).encode("utf-8"))
    if code == 404:
        chk.ok("Incorrect endpoint returned HTTP 404", bad_url)
    else:
        chk.fail("Incorrect endpoint did not return HTTP 404", f"HTTP {code}: {body}")


def check_secret_hygiene(chk: Checker) -> None:
    print("\n=== 5. Secret & Git Hygiene Checks ===")
    if os.path.exists(".gitignore"):
        with open(".gitignore", "r", encoding="utf-8") as fh:
            content = fh.read()
        if ".secrets" in content:
            chk.ok(".gitignore excludes .secrets/")
        else:
            chk.fail(".gitignore missing '.secrets/' rule")
        if "gee-key.json" in content or "*.json" in content:
            chk.ok(".gitignore excludes service-account JSON key pattern")
        else:
            chk.warn(".gitignore should explicitly list 'gee-key.json' as extra safeguard")
    else:
        chk.fail(".gitignore missing", "Create .gitignore before pushing to GitHub!")

    if os.path.isdir(".git"):
        try:
            tracked = subprocess.check_output(
                ["git", "ls-files"], text=True, stderr=subprocess.DEVNULL
            ).splitlines()
            risky = [
                f for f in tracked if ".secrets" in f or "gee-key" in f.lower()
            ]
            if risky:
                chk.fail("CRITICAL: Secret file tracked in git!", ", ".join(risky))
            else:
                chk.ok("No .secrets/ or gee-key files tracked in git")
        except Exception as err:
            chk.warn("Could not run git ls-files", str(err))
    else:
        chk.warn("Git repo not initialized yet", "Run checks again after `git init`.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify FLOODLENS software stack.")
    parser.add_argument(
        "--receiver-url",
        default=None,
        help="Optional live receiver URL (e.g. http://127.0.0.1:8000)",
    )
    args = parser.parse_args()

    chk = Checker()
    df = check_csvs(chk)
    tier_payloads = check_risk_engine(chk, df) if df is not None else {}
    check_payload_validation_offline(chk)
    if args.receiver_url:
        check_live_receiver(chk, args.receiver_url, tier_payloads)
    check_secret_hygiene(chk)

    print(
        f"\nSummary: {chk.passed} passed | {chk.warned} warned | {chk.failed} failed"
    )
    sys.exit(1 if chk.failed > 0 else 0)


if __name__ == "__main__":
    main()