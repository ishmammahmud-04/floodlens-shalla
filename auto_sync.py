"""
FLOODLENS — Automated Sync & Dispatch Runner

Chains the entire software pipeline in one command (safe for Windows Task
Scheduler or cron):
  1. Checks Earth Engine for new Shalla Sentinel-1 passes (data_fetcher.py).
  2. Updates union-level snapshot CSV (union_fetcher.py) when new data arrives
     (or when --force-union is passed).
  3. Evaluates the latest observation with risk_engine.py.
  4. Validates (dry-run by default) or POSTs the standardized JSON payload to
     the configured receiver URL (--send --receiver-url http://...).

Usage:
    python auto_sync.py                              # dry-run check
    python auto_sync.py --force-union                # refresh union snapshot too
    python auto_sync.py --send --receiver-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

import data_fetcher
import risk_engine

DEFAULT_CSV = "FLOODLENS_Shalla_Historical_Water_Extent_2024_2026.csv"
DEFAULT_UNION_SCRIPT = "union_fetcher.py"
LOG_FILE = "auto_sync_log.jsonl"


def append_log(entry: dict, log_path: str = LOG_FILE) -> None:
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run end-to-end FLOODLENS sync, evaluate, and dispatch."
    )
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--receiver-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--send",
        action="store_true",
        help="Actually POST payload over HTTP (default is dry-run).",
    )
    parser.add_argument(
        "--force-union",
        action="store_true",
        help="Refresh union snapshot even if no new upazila pass was added.",
    )
    parser.add_argument(
        "--always-dispatch",
        action="store_true",
        help="Evaluate & dispatch latest observation even when no new pass arrived.",
    )
    args = parser.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{ts}] FLOODLENS auto_sync started")

    # Step 1: Check Earth Engine for new upazila-level Sentinel-1 passes
    res = data_fetcher.fetch_new_passes(csv_path=args.csv)
    updated = bool(res.get("updated"))
    new_dates = res.get("dates", [])
    print(
        f"  Upazila fetch: updated={updated} | new_rows={res.get('new_rows', 0)} "
        f"| dates={new_dates}"
    )

    # Step 2: Update union-level snapshot if new data arrived (or forced)
    union_refreshed = False
    if (updated or args.force_union) and os.path.exists(DEFAULT_UNION_SCRIPT):
        target_date = str(new_dates[-1]) if new_dates else "latest"
        print(f"  Refreshing union snapshot for date={target_date}...")
        proc = subprocess.run(
            [sys.executable, DEFAULT_UNION_SCRIPT, "--snapshot-date", target_date],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            union_refreshed = True
            print("  Union snapshot updated.")
        else:
            print(f"  WARNING: union_fetcher failed (exit {proc.returncode})")
            if proc.stderr:
                print(proc.stderr[-600:])

    # Step 3 & 4: Evaluate latest observation and optionally dispatch
    dispatch_result = None
    payload = None
    if updated or args.always_dispatch:
        df = risk_engine.load_historical_data(args.csv)
        latest_row = df.iloc[-1]
        prev_row = risk_engine.find_previous_same_pass(df, latest_row)
        payload = risk_engine.evaluate_observation(latest_row, prev_row)
        print(
            f"  Evaluated {payload['obs_date']}: risk_level={payload['risk_level']} "
            f"| action={payload['action']} | water={payload['water_area_km2']:.2f} km²"
        )
        dispatch_result = risk_engine.send_payload(
            payload, base_url=args.receiver_url, dry_run=(not args.send)
        )
        print(
            f"  Dispatch [{dispatch_result['mode']}]: ok={dispatch_result['ok']} "
            f"| {dispatch_result['response']}"
        )
    else:
        print("  No new pass — dispatch skipped (use --always-dispatch to send anyway).")

    append_log(
        {
            "timestamp_utc": ts,
            "updated": updated,
            "new_dates": new_dates,
            "union_refreshed": union_refreshed,
            "obs_date": payload.get("obs_date") if payload else None,
            "risk_level": payload.get("risk_level") if payload else None,
            "dispatch": dispatch_result,
        }
    )
    print(f"  Logged run to {LOG_FILE}")


if __name__ == "__main__":
    main()