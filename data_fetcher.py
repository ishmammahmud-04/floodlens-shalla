"""FLOODLENS — Automated NASA OPERA DSWx-S1 Fetcher (Google Earth Engine).

Queries OPERA/DSWX/L3_V1/S1 via earthengine-api for UTC dates newer than the
latest obs_date already in your Shalla CSV, computes the exact 21-column water
extent breakdown, and safely appends new rows without corrupting existing data.
"""

import argparse
import json
import os
import satellite_processing as sp
import tempfile
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import ee
import pandas as pd

# ============================================================================
# CONFIGURATION — update DEFAULT_ASSET_ID to match your GEE Assets tab
# ============================================================================
DEFAULT_CSV = "FLOODLENS_Shalla_Historical_Water_Extent_2024_2026.csv"
DEFAULT_KEY_FILE = os.path.join(".secrets", "gee-key.json")
DEFAULT_ASSET_ID = "projects/modern-heading-519010-k1/assets/Shalla_Boundary_Source"
DEFAULT_PROJECT_ID = None  # Falls back to project_id inside gee-key.json
DISTRICT_NAME = "Sunamganj"
UPAZILA_NAME = "Shalla"
MAX_EXPECTED_AREA_KM2 = 500.0  # Safety guard so we never scan all of Bangladesh
COLLECTION_ID = "OPERA/DSWX/L3_V1/S1"
WTR_BAND = "WTR_Water_classification"
MIN_USABLE_COVERAGE_PCT = 80.0
REDUCE_SCALE_M = 30

CSV_COLUMNS = [
    "obs_date",
    "granule_count",
    "first_granule_id",
    "shalla_geom_area_km2",
    "shalla_source_area_km2",
    "not_water_km2",
    "open_water_km2",
    "inundated_veg_km2",
    "total_water_km2",
    "valid_obs_km2",
    "hand_masked_km2",
    "layover_shadow_masked_km2",
    "other_masked_ge252_km2",
    "other_class_lt250_km2",
    "footprint_km2",
    "missing_tile_km2",
    "footprint_coverage_pct",
    "valid_coverage_pct",
    "water_pct_of_valid",
    "water_pct_of_shalla",
    "is_usable",
]


def init_earth_engine(
    key_file: Optional[str] = None,
    project_id: Optional[str] = None,
    interactive: bool = False,
) -> str:
    """Authenticate and initialize Earth Engine.

    Priority order:
      1. --interactive flag (personal browser OAuth)
      2. EE_SERVICE_ACCOUNT_JSON env var (raw JSON string for CI / cloud hosting)
      3. Service account JSON key file (--key-file / EE_KEY_FILE / .secrets/gee-key.json)
    """
    if interactive:
        if not project_id:
            raise ValueError("Pass --project YOUR_PROJECT_ID when using --interactive.")
        ee.Authenticate()
        ee.Initialize(project=project_id)
        return project_id

    raw_json = os.environ.get("EE_SERVICE_ACCOUNT_JSON")
    if raw_json:
        key_info = json.loads(raw_json)
        service_account = key_info.get("client_email")
        if not service_account:
            raise ValueError("Missing 'client_email' in EE_SERVICE_ACCOUNT_JSON.")
        resolved_project = (
            project_id or os.environ.get("EE_PROJECT") or key_info.get("project_id")
        )
        if not resolved_project:
            raise ValueError(
                "Could not determine GCP project_id. Pass --project or set EE_PROJECT."
            )
        tmp_key_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False, encoding="utf-8"
            ) as tmp:
                tmp.write(raw_json)
                tmp_key_path = tmp.name
            credentials = ee.ServiceAccountCredentials(service_account, tmp_key_path)
            ee.Initialize(credentials, project=resolved_project)
        finally:
            if tmp_key_path and os.path.exists(tmp_key_path):
                os.remove(tmp_key_path)
        return resolved_project

    resolved_key = key_file or os.environ.get("EE_KEY_FILE") or DEFAULT_KEY_FILE
    if not os.path.exists(resolved_key):
        raise FileNotFoundError(
            f"Service account key not found at '{resolved_key}'. "
            "Place your downloaded JSON key there, pass --key-file PATH, "
            "or run with --interactive --project YOUR_PROJECT_ID."
        )

    with open(resolved_key, "r", encoding="utf-8") as fh:
        key_info = json.load(fh)

    service_account = key_info.get("client_email")
    if not service_account:
        raise ValueError(f"Missing 'client_email' in key file '{resolved_key}'.")

    resolved_project = (
        project_id or os.environ.get("EE_PROJECT") or key_info.get("project_id")
    )
    if not resolved_project:
        raise ValueError(
            "Could not determine GCP project_id. Pass --project or set EE_PROJECT."
        )

    credentials = ee.ServiceAccountCredentials(service_account, resolved_key)
    ee.Initialize(credentials, project=resolved_project)
    return resolved_project


def load_existing_csv(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Historical CSV not found at '{csv_path}'. "
            "Place it in this folder or pass --csv PATH."
        )
    df = pd.read_csv(csv_path)
    missing = [col for col in CSV_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing expected columns: {missing}")
    df["obs_date"] = df["obs_date"].astype(str)
    return df


def list_available_utc_dates(collection: "ee.ImageCollection") -> List[str]:
    timestamps = collection.aggregate_array("system:time_start").getInfo() or []
    utc_dates = {
        datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        for ts in timestamps
    }
    return sorted(utc_dates)


def compute_daily_row(
    obs_date: str,
    filtered_col: "ee.ImageCollection",
    shalla_geom: "ee.Geometry",
    shalla_geom_area_km2: float,
    shalla_source_area_km2: float,
    pass_filter: Optional[str] = None,
) -> Optional[Dict]:
    """Compute one FLOODLENS row for a single UTC date using the shared mosaic policy."""
    mosaic, meta = sp.build_daily_mosaic(
        obs_date=obs_date,
        region=shalla_geom,
        pass_filter=pass_filter,
        collection=filtered_col,
        allow_empty=True,
    )
    if mosaic is None:
        return None

    if not meta["pass_compatible"]:
        print(
            f"  [WARN] {obs_date}: mixed acquisition passes detected "
            f"({meta['orbit_passes']}); consider setting pass_filter."
        )

    granule_count = meta["granule_count"]
    first_granule_id = meta["first_granule_id"]
    wtr = mosaic.select(WTR_BAND)
    area_km2 = ee.Image.pixelArea().divide(1e6)

    valid_mask = wtr.eq(0).Or(wtr.eq(1)).Or(wtr.eq(3))
    stacked = ee.Image.cat(
        [
            wtr.eq(0).multiply(area_km2).rename("not_water_km2"),
            wtr.eq(1).multiply(area_km2).rename("open_water_km2"),
            wtr.eq(3).multiply(area_km2).rename("inundated_veg_km2"),
            wtr.eq(250).multiply(area_km2).rename("hand_masked_km2"),
            wtr.eq(251).multiply(area_km2).rename("layover_shadow_masked_km2"),
            wtr.gte(252).multiply(area_km2).rename("other_masked_ge252_km2"),
            wtr.lt(250)
            .And(valid_mask.Not())
            .multiply(area_km2)
            .rename("other_class_lt250_km2"),
        ]
    )

    stats = (
        stacked.reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=shalla_geom,
            scale=REDUCE_SCALE_M,
            maxPixels=1e9,
            bestEffort=False,
            tileScale=4,
        ).getInfo()
        or {}
    )

    not_water = float(stats.get("not_water_km2") or 0.0)
    open_water = float(stats.get("open_water_km2") or 0.0)
    inundated_veg = float(stats.get("inundated_veg_km2") or 0.0)
    hand_masked = float(stats.get("hand_masked_km2") or 0.0)
    layover_shadow = float(stats.get("layover_shadow_masked_km2") or 0.0)
    other_masked = float(stats.get("other_masked_ge252_km2") or 0.0)
    other_lt250 = float(stats.get("other_class_lt250_km2") or 0.0)

    total_water = open_water + inundated_veg
    valid_obs = not_water + open_water + inundated_veg
    footprint = valid_obs + hand_masked + layover_shadow + other_masked + other_lt250

    if footprint <= 0.0:
        return None

    missing_tile = max(0.0, shalla_geom_area_km2 - footprint)
    footprint_cov_pct = (footprint / shalla_geom_area_km2) * 100.0
    valid_cov_pct = (valid_obs / shalla_geom_area_km2) * 100.0
    water_pct_of_valid = (total_water / valid_obs * 100.0) if valid_obs > 0.0 else 0.0
    water_pct_of_shalla = (total_water / shalla_geom_area_km2) * 100.0
    is_usable = 1 if valid_cov_pct >= MIN_USABLE_COVERAGE_PCT else 0

    return {
        "obs_date": obs_date,
        "granule_count": granule_count,
        "first_granule_id": first_granule_id,
        "shalla_geom_area_km2": shalla_geom_area_km2,
        "shalla_source_area_km2": shalla_source_area_km2,
        "not_water_km2": not_water,
        "open_water_km2": open_water,
        "inundated_veg_km2": inundated_veg,
        "total_water_km2": total_water,
        "valid_obs_km2": valid_obs,
        "hand_masked_km2": hand_masked,
        "layover_shadow_masked_km2": layover_shadow,
        "other_masked_ge252_km2": other_masked,
        "other_class_lt250_km2": other_lt250,
        "footprint_km2": footprint,
        "missing_tile_km2": missing_tile,
        "footprint_coverage_pct": footprint_cov_pct,
        "valid_coverage_pct": valid_cov_pct,
        "water_pct_of_valid": water_pct_of_valid,
        "water_pct_of_shalla": water_pct_of_shalla,
        "is_usable": is_usable,
    }

def save_csv_atomic(df: pd.DataFrame, csv_path: str) -> None:
    """Write via a temp file and replace atomically so interrupted runs cannot corrupt the CSV."""
    ordered = (
        df[CSV_COLUMNS]
        .drop_duplicates(subset=["obs_date"], keep="last")
        .sort_values("obs_date")
        .reset_index(drop=True)
    )
    tmp_path = csv_path + ".tmp"
    ordered.to_csv(tmp_path, index=False)
    os.replace(tmp_path, csv_path)


def fetch_new_passes(
    csv_path: str = DEFAULT_CSV,
    asset_id: str = DEFAULT_ASSET_ID,
    key_file: Optional[str] = None,
    project_id: Optional[str] = None,
    start_date: Optional[str] = None,
    recheck_incomplete: bool = False,
    dry_run: bool = False,
    interactive: bool = False,
) -> Dict:
    df = load_existing_csv(csv_path)
    existing_dates = set(df["obs_date"].tolist())
    latest_date = df["obs_date"].max()
    shalla_source_area_km2 = float(df["shalla_source_area_km2"].iloc[0])

    resolved_project = init_earth_engine(
        key_file=key_file,
        project_id=project_id,
        interactive=interactive,
    )

    if "YOUR_PROJECT_ID" in asset_id:
        asset_id = asset_id.replace("YOUR_PROJECT_ID", resolved_project)

    print(f"Authenticated to Earth Engine project: {resolved_project}")
    print(f"Boundary asset: {asset_id}")

    shalla_fc = (
        ee.FeatureCollection(asset_id)
        .filter(ee.Filter.eq("adm2_name", DISTRICT_NAME))
        .filter(ee.Filter.eq("adm3_name", UPAZILA_NAME))
    )
    feature_count = int(shalla_fc.size().getInfo())
    if feature_count == 0:
        raise ValueError(
            f"No features matched adm2_name='{DISTRICT_NAME}', "
            f"adm3_name='{UPAZILA_NAME}' in '{asset_id}'."
        )
    shalla_geom = shalla_fc.geometry()
    shalla_geom_area_km2 = float(shalla_geom.area(maxError=1).divide(1e6).getInfo())
    print(
        f"Filtered boundary: {UPAZILA_NAME}, {DISTRICT_NAME} "
        f"({feature_count} feature(s), {shalla_geom_area_km2:.2f} km²)"
    )
    if shalla_geom_area_km2 > MAX_EXPECTED_AREA_KM2:
        raise ValueError(
            f"Filtered area ({shalla_geom_area_km2:.2f} km²) exceeds safety limit "
            f"({MAX_EXPECTED_AREA_KM2:.0f} km²). Check your boundary filter."
        )

    if start_date:
        query_start = start_date
    elif recheck_incomplete and (df["is_usable"] == 0).any():
        query_start = df.loc[df["is_usable"] == 0, "obs_date"].min()
    else:
        query_start = (
            datetime.strptime(latest_date, "%Y-%m-%d") + timedelta(days=1)
        ).strftime("%Y-%m-%d")

    query_end = (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%d")
    print(f"Latest date in CSV: {latest_date} | Querying [{query_start}, {query_end}) UTC")

    col = (
        ee.ImageCollection(COLLECTION_ID)
        .filterBounds(shalla_geom)
        .filterDate(query_start, query_end)
    )

    available_dates = list_available_utc_dates(col)
    if recheck_incomplete:
        incomplete_dates = set(df.loc[df["is_usable"] == 0, "obs_date"].tolist())
        target_dates = [
            d for d in available_dates if (d not in existing_dates) or (d in incomplete_dates)
        ]
    else:
        target_dates = [d for d in available_dates if d not in existing_dates]

    if not target_dates:
        print(f"Up to date — no new {COLLECTION_ID} passes found after {latest_date}.")
        return {"project": resolved_project, "new_rows": 0, "dates": [], "updated": False}

    print(f"Found {len(target_dates)} date(s) to fetch: {target_dates}")
    new_rows: List[Dict] = []

    for d in target_dates:
        row = compute_daily_row(
            obs_date=d,
            filtered_col=col,
            shalla_geom=shalla_geom,
            shalla_geom_area_km2=shalla_geom_area_km2,
            shalla_source_area_km2=shalla_source_area_km2,
        )
        if row is None:
            print(f"  [{d}] skipped (no pixels overlapped Shalla polygon)")
            continue
        status = "USABLE" if row["is_usable"] == 1 else "PARTIAL"
        print(
            f"  [{d}] {row['total_water_km2']:6.2f} km2 "
            f"({row['water_pct_of_shalla']:5.1f}% of Shalla) | "
            f"cov={row['valid_coverage_pct']:5.2f}% | "
            f"granules={row['granule_count']} | {status}"
        )
        new_rows.append(row)

    if not new_rows:
        print("No usable or partial pixel rows to add.")
        return {"project": resolved_project, "new_rows": 0, "dates": [], "updated": False}

    if dry_run:
        print(f"[DRY RUN] Computed {len(new_rows)} row(s); CSV left unchanged.")
        return {
            "project": resolved_project,
            "new_rows": len(new_rows),
            "dates": [r["obs_date"] for r in new_rows],
            "updated": False,
        }

    merged = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    save_csv_atomic(merged, csv_path)
    print(f"Updated '{csv_path}' — added/refreshed {len(new_rows)} row(s).")
    return {
        "project": resolved_project,
        "new_rows": len(new_rows),
        "dates": [r["obs_date"] for r in new_rows],
        "updated": True,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch new OPERA/DSWX/L3_V1/S1 passes for Shalla Upazila into the FLOODLENS CSV."
    )
    parser.add_argument("--csv", default=DEFAULT_CSV, help="Path to historical CSV")
    parser.add_argument(
        "--asset",
        default=os.environ.get("EE_ASSET_ID", DEFAULT_ASSET_ID),
        help="Earth Engine FeatureCollection asset ID for Shalla boundary",
    )
    parser.add_argument(
        "--key-file",
        default=None,
        help=f"Path to service account JSON key (default: {DEFAULT_KEY_FILE} or EE_KEY_FILE)",
    )
    parser.add_argument(
        "--project",
        default=DEFAULT_PROJECT_ID,
        help="Google Cloud project ID (defaults to project_id inside JSON key)",
    )
    parser.add_argument(
        "--start-date",
        default=None,
        help="Optional override YYYY-MM-DD UTC start date for backfills",
    )
    parser.add_argument(
        "--recheck-incomplete",
        action="store_true",
        help="Also re-check any existing rows where is_usable == 0",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Query Earth Engine and print results without modifying the CSV",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Use personal browser OAuth instead of a service account key",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    fetch_new_passes(
        csv_path=args.csv,
        asset_id=args.asset,
        key_file=args.key_file,
        project_id=args.project,
        start_date=args.start_date,
        recheck_incomplete=args.recheck_incomplete,
        dry_run=args.dry_run,
        interactive=args.interactive,
    )