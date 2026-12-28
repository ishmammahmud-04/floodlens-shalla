"""
FLOODLENS — Software Freeze Verification Suite

Checks:
  1. Required CSV files exist and pass schema + area reconciliation checks.
  2. risk_engine.py edge cases (LOW, MODERATE, HIGH, UNKNOWN safety guards).
  3. Dry-run send_payload() contract.
  4. Optional live HTTP checks against the virtual receiver (GET /status,
     valid POST, and malformed-JSON POST expecting 400/422).
  5. Secret hygiene (.secrets/ in .gitignore, optional git ls-files check).

Usage:
    python verify_software.py
    python verify_software.py --receiver-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Tuple

import pandas as pd

import risk_engine

HIST_CSV = "FLOODLENS_Shalla_Historical_Water_Extent_2024_2026.csv"
UPAZILA_CHANGE_CSV = "FLOODLENS_Shalla_Change_2025-04-06_to_2025-06-17.csv"
UNION_CHANGE_PATTERN = "FLOODLENS_Shalla_Unions_Change_*.csv"
UNION_SNAPSHOT_CSV = "FLOODLENS_Shalla_Unions_Snapshots.csv"
CORE_UNIONS = {"Shalla", "Atgaon", "Bahara", "Habibpur"}
VERIFIED_SHALLA_KM2 = 258.676932

EXPECTED_TIERS = {
    "2025-04-06": "LOW",
    "2024-11-13": "MODERATE",
    "2025-06-17": "HIGH",
    "2025-08-18": "UNKNOWN",
    "2026-12-16": "UNKNOWN",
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


def check_risk_engine(chk: Checker, df: pd.DataFrame) -> dict | None:
    print("\n=== 2. Risk Engine Edge-Case Checks ===")
    sample_payload = None
    for obs_date, expected in EXPECTED_TIERS.items():
        matches = df[df["obs_date"] == obs_date]
        if matches.empty:
            chk.warn(f"Test date {obs_date} not in CSV", f"expected {expected}")
            continue
        row = matches.iloc[0]
        prev = risk_engine.find_previous_same_pass(df, row)
        payload = risk_engine.evaluate_observation(row, prev)
        actual = payload.get("risk_level")
        if actual == expected:
            chk.ok(
                f"{obs_date} -> {actual}",
                f"action={payload.get('action')}, water={payload.get('water_pct_of_shalla')}%",
            )
        else:
            chk.fail(
                f"{obs_date} tier mismatch",
                f"expected={expected}, got={actual}, reason={payload.get('reason')}",
            )
        if obs_date == "2025-06-17":
            sample_payload = payload

    if sample_payload is not None:
        res = risk_engine.send_payload(
            sample_payload, base_url="http://127.0.0.1:8000", dry_run=True
        )
        if res.get("ok") and res.get("mode"):
            chk.ok("Dry-run send_payload()", f"mode={res['mode']}, response={res['response']}")
        else:
            chk.fail("Dry-run send_payload() failed", str(res))

    return sample_payload


def _post_raw_json(url: str, raw_body: bytes) -> Tuple[int, str]:
    req = urllib.request.Request(
        url,
        data=raw_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")[:200]
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8", errors="replace")[:200]


def check_live_receiver(chk: Checker, base_url: str, payload: dict | None) -> None:
    print(f"\n=== 3. Live Virtual Receiver Checks ({base_url}) ===")
    ok, msg = risk_engine.check_receiver_status(base_url)
    if not ok:
        chk.fail("Receiver GET /status unreachable", msg)
        return
    chk.ok("Receiver GET /status online", str(msg))

    if payload is not None:
        res = risk_engine.send_payload(payload, base_url=base_url, dry_run=False)
        if res.get("ok"):
            chk.ok("Valid POST payload accepted", str(res.get("response")))
        else:
            chk.fail("Valid POST payload rejected", str(res))

    # Send malformed JSON to common receiver endpoints and verify 400/422 rejection
    clean_base = base_url.rstrip("/")
    bad_endpoints = [f"{clean_base}/alert", f"{clean_base}/update"]
    bad_checked = False
    for ep in bad_endpoints:
        try:
            code, body = _post_raw_json(ep, b"{not valid json")
            if code == 404:
                continue
            bad_checked = True
            if code in (400, 422):
                chk.ok(f"Malformed JSON rejected at {ep}", f"HTTP {code}")
            else:
                chk.fail(
                    f"Unexpected status for malformed JSON at {ep}",
                    f"HTTP {code}: {body}",
                )
            break
        except Exception as err:
            chk.warn(f"Could not test malformed JSON at {ep}", str(err))
    if not bad_checked:
        chk.warn(
            "Malformed JSON check skipped",
            "Neither /alert nor /update responded with non-404 status; check endpoint path in receiver file.",
        )


def check_secret_hygiene(chk: Checker) -> None:
    print("\n=== 4. Secret & Git Hygiene Checks ===")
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
    sample_payload = check_risk_engine(chk, df) if df is not None else None
    if args.receiver_url:
        check_live_receiver(chk, args.receiver_url, sample_payload)
    check_secret_hygiene(chk)

    print(
        f"\nSummary: {chk.passed} passed | {chk.warned} warned | {chk.failed} failed"
    )
    sys.exit(1 if chk.failed > 0 else 0)


if __name__ == "__main__":
    main()