"""
FLOODLENS Module D: Union-Level Flood Exposure & Change Fetcher (ADM4)

Fetches pixel-level change detection (T1 dry baseline -> T2 monsoon peak) and
single-date surface water snapshots for Shalla's 4 unions from NASA OPERA
DSWx-S1 via Google Earth Engine.

Source note:
    Union polygons come from geoBoundaries BGD ADM4 (unclipped, filtered by
    exact shapeID to Habibpur, Atgaon, Bahara, and Sulla -> normalized to
    "Shalla"). Each union's percentage inundated uses its own geodesic area
    computed in Earth Engine, independent of the HDX ADM3 upazila polygon.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import ee
import pandas as pd

OPERA_COLLECTION = "OPERA/DSWX/L3_V1/S1"
DEFAULT_KEY_PATH = os.path.join(".secrets", "gee-key.json")
DEFAULT_PROJECT_ID = "modern-heading-519010-k1"
DEFAULT_ASSET_NAME = "Shalla_Unions_Source"
DEFAULT_HISTORICAL_CSV = "FLOODLENS_Shalla_Historical_Water_Extent_2024_2026.csv"
DEFAULT_T1_DATE = "2025-04-06"
DEFAULT_T2_DATE = "2025-06-17"
DEFAULT_CHANGE_CSV = (
    f"FLOODLENS_Shalla_Unions_Change_{DEFAULT_T1_DATE}_to_{DEFAULT_T2_DATE}.csv"
)
DEFAULT_SNAPSHOT_CSV = "FLOODLENS_Shalla_Unions_Snapshots.csv"

EXPECTED_UNION_COUNT = 4
NAME_NORMALIZATION = {"Sulla": "Shalla"}
USABLE_COVERAGE_THRESHOLD_PCT = 80.0


def init_earth_engine(key_path: str = DEFAULT_KEY_PATH) -> str:
    """Authenticate headlessly with the GCP service account JSON key."""
    if not os.path.exists(key_path):
        raise FileNotFoundError(
            f"Service account key not found at '{key_path}'. "
            "Place your GCP key JSON at .secrets/gee-key.json."
        )
    with open(key_path, "r", encoding="utf-8") as fh:
        key_data = json.load(fh)

    project_id = key_data.get("project_id") or DEFAULT_PROJECT_ID
    client_email = key_data["client_email"]
    credentials = ee.ServiceAccountCredentials(client_email, key_path)
    ee.Initialize(credentials=credentials, project=project_id)
    print(f"Authenticated to Earth Engine project: {project_id}")
    return project_id


def load_unions_fc(asset_id: str) -> Tuple[ee.FeatureCollection, int, float]:
    """Load Shalla's 4 union polygons and attach geodesic area_km2."""
    raw_fc = ee.FeatureCollection(asset_id)
    count = int(raw_fc.size().getInfo())
    if count == 0:
        raise ValueError(f"Asset '{asset_id}' contains 0 features.")
    if count != EXPECTED_UNION_COUNT:
        print(
            f"WARNING: Expected {EXPECTED_UNION_COUNT} union features in "
            f"'{asset_id}', found {count}."
        )

    def _add_geodesic_area(feat: ee.Feature) -> ee.Feature:
        geom_area_km2 = feat.geometry().area(maxError=1).divide(1e6)
        return feat.set("ee_area_km2", geom_area_km2)

    unions_fc = raw_fc.map(_add_geodesic_area)
    total_area_km2 = float(
        unions_fc.aggregate_sum("ee_area_km2").getInfo() or 0.0
    )
    print(
        f"Loaded union asset: {asset_id} "
        f"({count} feature(s), {total_area_km2:.2f} km² total geodesic area)"
    )
    return unions_fc, count, total_area_km2


def _extract_union_meta(props: Dict) -> Tuple[str, str, str]:
    """Safely extract (union_name, shape_name, shape_id) despite DBF casing."""
    shape_name = str(
        props.get("shapeName") or props.get("shapename") or props.get("name") or ""
    ).strip()
    raw_union = str(
        props.get("union_name") or props.get("UNION_NAME") or shape_name
    ).strip()
    union_name = NAME_NORMALIZATION.get(raw_union, raw_union) or NAME_NORMALIZATION.get(
        shape_name, shape_name
    )
    shape_id = str(props.get("shapeID") or props.get("shapeid") or "").strip()
    if not union_name:
        union_name = shape_id or "Unknown"
    return union_name, (shape_name or union_name), shape_id


def _build_daily_mosaic(
    obs_date: str, region: ee.Geometry
) -> Tuple[ee.Image, int, str]:
    """
    Build a deterministic same-day mosaic over the union geometry.
    Priority: open water (1) > inundated veg (3) > not water (0) > masked (250/251).
    Using qualityMosaic ensures CONF_Confidence comes from the exact winning pixel.
    """
    dt_start = datetime.strptime(obs_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    dt_end = dt_start + timedelta(days=1)

    day_col = (
        ee.ImageCollection(OPERA_COLLECTION)
        .filterBounds(region)
        .filterDate(dt_start.strftime("%Y-%m-%d"), dt_end.strftime("%Y-%m-%d"))
    )
    granule_count = int(day_col.size().getInfo())
    if granule_count == 0:
        raise ValueError(
            f"No {OPERA_COLLECTION} granules found over Shalla unions on {obs_date} UTC."
        )

    first_granule = str(
        day_col.sort("system:time_start").first().get("system:index").getInfo() or ""
    )

    def _add_priority(img: ee.Image) -> ee.Image:
        wtr = img.select("WTR_Water_classification")
        conf = img.select("CONF_Confidence")
        valid = wtr.lt(250)
        prio = (
            ee.Image(1)
            .where(valid, 2)
            .where(wtr.eq(3), 3)
            .where(wtr.eq(1), 4)
            .rename("prio")
        )
        return wtr.addBands(conf).addBands(prio)

    mosaic = day_col.map(_add_priority).qualityMosaic("prio")
    return mosaic, granule_count, first_granule


def _area_band(mask_img: ee.Image, name: str, px_area_km2: ee.Image) -> ee.Image:
    return px_area_km2.updateMask(mask_img).rename(name)


def compute_union_change(
    unions_fc: ee.FeatureCollection,
    t1_date: str,
    t2_date: str,
) -> pd.DataFrame:
    """Compute pixel-level T1 -> T2 change and confidence breakdown per union."""
    region = unions_fc.geometry()
    mosaic_t1, g_t1, gid_t1 = _build_daily_mosaic(t1_date, region)
    mosaic_t2, g_t2, gid_t2 = _build_daily_mosaic(t2_date, region)
    print(f"  T1 {t1_date}: {g_t1} granule(s) | first={gid_t1}")
    print(f"  T2 {t2_date}: {g_t2} granule(s) | first={gid_t2}")

    # Unmask missing swath pixels as 999 so they count inside uncomparable_masked_km2
    w1 = mosaic_t1.select("WTR_Water_classification").unmask(999)
    w2 = mosaic_t2.select("WTR_Water_classification").unmask(999)
    c2 = mosaic_t2.select("CONF_Confidence").unmask(999)

    valid1 = w1.lt(250)
    valid2 = w2.lt(250)
    both_valid = valid1.And(valid2)

    water1 = w1.eq(1).Or(w1.eq(3))
    water2 = w2.eq(1).Or(w2.eq(3))
    dry1 = w1.eq(0)
    dry2 = w2.eq(0)

    newly_mapped = both_valid.And(dry1).And(water2)
    persistent_non_water = both_valid.And(dry1).And(dry2)
    persistent_water = both_valid.And(water1).And(water2)
    receding = both_valid.And(water1).And(dry2)
    uncomparable = both_valid.Not()

    nw_high_open = newly_mapped.And(c2.eq(1).Or(c2.eq(31)))
    nw_conf_veg = newly_mapped.And(c2.eq(35))
    nw_mod_open = newly_mapped.And(c2.eq(2).Or(c2.eq(32)))
    pot_veg_t2 = valid2.And(c2.eq(5))  # Kept separate — NOT counted as water

    px_area_km2 = ee.Image.pixelArea().divide(1e6)

    stack = ee.Image.cat(
        [
            _area_band(water1, "t1_water_km2", px_area_km2),
            _area_band(valid1, "t1_valid_km2", px_area_km2),
            _area_band(water2, "t2_water_km2", px_area_km2),
            _area_band(valid2, "t2_valid_km2", px_area_km2),
            _area_band(newly_mapped, "newly_mapped_water_km2", px_area_km2),
            _area_band(persistent_non_water, "persistent_non_water_km2", px_area_km2),
            _area_band(persistent_water, "persistent_water_km2", px_area_km2),
            _area_band(receding, "receding_water_km2", px_area_km2),
            _area_band(uncomparable, "uncomparable_masked_km2", px_area_km2),
            _area_band(both_valid, "both_valid_km2", px_area_km2),
            _area_band(nw_high_open, "new_water_high_conf_open_km2", px_area_km2),
            _area_band(nw_conf_veg, "new_water_confirmed_inund_veg_km2", px_area_km2),
            _area_band(nw_mod_open, "new_water_mod_conf_open_km2", px_area_km2),
            _area_band(pot_veg_t2, "potential_inund_veg_t2_km2", px_area_km2),
        ]
    )

    reduced = stack.reduceRegions(
        collection=unions_fc,
        reducer=ee.Reducer.sum(),
        scale=30,
        tileScale=2,
    ).getInfo()

    rows: List[Dict] = []
    for feat in reduced.get("features", []):
        props = feat.get("properties", {})
        union_name, shape_name, shape_id = _extract_union_meta(props)
        area_km2 = float(props.get("ee_area_km2") or 0.0)

        t1_w = float(props.get("t1_water_km2") or 0.0)
        t1_v = float(props.get("t1_valid_km2") or 0.0)
        t2_w = float(props.get("t2_water_km2") or 0.0)
        t2_v = float(props.get("t2_valid_km2") or 0.0)
        nm = float(props.get("newly_mapped_water_km2") or 0.0)
        p_dry = float(props.get("persistent_non_water_km2") or 0.0)
        p_w = float(props.get("persistent_water_km2") or 0.0)
        rec = float(props.get("receding_water_km2") or 0.0)
        uncomp = float(props.get("uncomparable_masked_km2") or 0.0)
        b_valid = float(props.get("both_valid_km2") or 0.0)
        nw_hi = float(props.get("new_water_high_conf_open_km2") or 0.0)
        nw_v = float(props.get("new_water_confirmed_inund_veg_km2") or 0.0)
        nw_m = float(props.get("new_water_mod_conf_open_km2") or 0.0)
        nw_edge = max(0.0, nm - (nw_hi + nw_v + nw_m))
        pot_v2 = float(props.get("potential_inund_veg_t2_km2") or 0.0)

        net_chg = nm - rec
        denom = area_km2 if area_km2 > 0 else 1.0

        rows.append(
            {
                "union_name": union_name,
                "shape_name": shape_name,
                "shape_id": shape_id,
                "boundary_source": "geoBoundaries_BGD_ADM4_unclipped",
                "t1_date": t1_date,
                "t2_date": t2_date,
                "t1_first_granule_id": gid_t1,
                "t2_first_granule_id": gid_t2,
                "union_area_km2": round(area_km2, 6),
                "t1_water_km2": round(t1_w, 6),
                "t1_water_pct": round((t1_w / denom) * 100.0, 2),
                "t1_valid_cov_pct": round((t1_v / denom) * 100.0, 2),
                "t2_water_km2": round(t2_w, 6),
                "t2_water_pct": round((t2_w / denom) * 100.0, 2),
                "t2_valid_cov_pct": round((t2_v / denom) * 100.0, 2),
                "newly_mapped_water_km2": round(nm, 6),
                "newly_mapped_pct_of_union": round((nm / denom) * 100.0, 2),
                "persistent_non_water_km2": round(p_dry, 6),
                "persistent_water_km2": round(p_w, 6),
                "receding_water_km2": round(rec, 6),
                "uncomparable_masked_km2": round(uncomp, 6),
                "valid_overlap_pct": round((b_valid / denom) * 100.0, 2),
                "net_water_change_km2": round(net_chg, 6),
                "new_water_high_conf_open_km2": round(nw_hi, 6),
                "new_water_confirmed_inund_veg_km2": round(nw_v, 6),
                "new_water_mod_conf_open_km2": round(nw_m, 6),
                "new_water_other_conf_edge_km2": round(nw_edge, 6),
                "potential_inund_veg_t2_km2": round(pot_v2, 6),
            }
        )

    df = pd.DataFrame(rows)
    total_new_water = float(df["newly_mapped_water_km2"].sum())
    if total_new_water > 0:
        df["share_of_total_new_water_pct"] = (
            (df["newly_mapped_water_km2"] / total_new_water) * 100.0
        ).round(2)
    else:
        df["share_of_total_new_water_pct"] = 0.0

    df = df.sort_values("newly_mapped_pct_of_union", ascending=False).reset_index(
        drop=True
    )
    return df


def compute_union_snapshot(
    unions_fc: ee.FeatureCollection,
    obs_date: str,
) -> pd.DataFrame:
    """Compute single-date water extent and coverage per union."""
    region = unions_fc.geometry()
    mosaic, granule_count, first_granule = _build_daily_mosaic(obs_date, region)
    print(f"  Snapshot {obs_date}: {granule_count} granule(s) | first={first_granule}")

    wtr = mosaic.select("WTR_Water_classification").unmask(999)
    conf = mosaic.select("CONF_Confidence").unmask(999)

    not_water = wtr.eq(0)
    open_water = wtr.eq(1)
    inund_veg = wtr.eq(3)
    hand_masked = wtr.eq(250)
    layover_masked = wtr.eq(251)
    valid = wtr.lt(250)
    pot_veg = valid.And(conf.eq(5))

    px_area_km2 = ee.Image.pixelArea().divide(1e6)

    stack = ee.Image.cat(
        [
            _area_band(not_water, "not_water_km2", px_area_km2),
            _area_band(open_water, "open_water_km2", px_area_km2),
            _area_band(inund_veg, "inundated_veg_km2", px_area_km2),
            _area_band(hand_masked, "hand_masked_km2", px_area_km2),
            _area_band(layover_masked, "layover_shadow_masked_km2", px_area_km2),
            _area_band(valid, "valid_km2", px_area_km2),
            _area_band(pot_veg, "potential_inund_veg_km2", px_area_km2),
        ]
    )

    reduced = stack.reduceRegions(
        collection=unions_fc,
        reducer=ee.Reducer.sum(),
        scale=30,
        tileScale=2,
    ).getInfo()

    rows: List[Dict] = []
    for feat in reduced.get("features", []):
        props = feat.get("properties", {})
        union_name, shape_name, shape_id = _extract_union_meta(props)
        area_km2 = float(props.get("ee_area_km2") or 0.0)
        denom = area_km2 if area_km2 > 0 else 1.0

        nw = float(props.get("not_water_km2") or 0.0)
        ow = float(props.get("open_water_km2") or 0.0)
        iv = float(props.get("inundated_veg_km2") or 0.0)
        hm = float(props.get("hand_masked_km2") or 0.0)
        lm = float(props.get("layover_shadow_masked_km2") or 0.0)
        val = float(props.get("valid_km2") or 0.0)
        pv = float(props.get("potential_inund_veg_km2") or 0.0)
        tw = ow + iv
        val_pct = (val / denom) * 100.0

        rows.append(
            {
                "obs_date": obs_date,
                "union_name": union_name,
                "shape_name": shape_name,
                "shape_id": shape_id,
                "granule_count": granule_count,
                "first_granule_id": first_granule,
                "union_area_km2": round(area_km2, 6),
                "not_water_km2": round(nw, 6),
                "open_water_km2": round(ow, 6),
                "inundated_veg_km2": round(iv, 6),
                "total_water_km2": round(tw, 6),
                "water_pct_of_union": round((tw / denom) * 100.0, 2),
                "hand_masked_km2": round(hm, 6),
                "layover_shadow_masked_km2": round(lm, 6),
                "potential_inund_veg_km2": round(pv, 6),
                "valid_coverage_pct": round(val_pct, 2),
                "is_usable": 1 if val_pct >= USABLE_COVERAGE_THRESHOLD_PCT else 0,
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("water_pct_of_union", ascending=False)
        .reset_index(drop=True)
    )


def resolve_latest_usable_date(historical_csv: str) -> Optional[str]:
    """Read the latest usable obs_date from the main upazila CSV if present."""
    if not os.path.exists(historical_csv):
        return None
    hist = pd.read_csv(historical_csv)
    usable = hist[hist["is_usable"] == 1]
    if usable.empty:
        return None
    return str(usable["obs_date"].max())


def upsert_snapshot_csv(new_df: pd.DataFrame, csv_path: str) -> pd.DataFrame:
    """Append or replace matching (obs_date, shape_id) rows in snapshot CSV."""
    if os.path.exists(csv_path):
        existing = pd.read_csv(csv_path)
        combined = pd.concat([existing, new_df], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["obs_date", "shape_id"], keep="last"
        )
    else:
        combined = new_df.copy()
    combined = combined.sort_values(
        ["obs_date", "water_pct_of_union"], ascending=[True, False]
    ).reset_index(drop=True)
    combined.to_csv(csv_path, index=False)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch union-level flood change & snapshots from Earth Engine."
    )
    parser.add_argument("--key", default=DEFAULT_KEY_PATH)
    parser.add_argument("--asset", default=None, help="Full GEE asset ID override")
    parser.add_argument("--t1", default=DEFAULT_T1_DATE, help="Baseline UTC date")
    parser.add_argument("--t2", default=DEFAULT_T2_DATE, help="Comparison UTC date")
    parser.add_argument("--change-csv", default=None)
    parser.add_argument(
        "--snapshot-date",
        default="latest",
        help="Single UTC date to snapshot, or 'latest' from main CSV",
    )
    parser.add_argument("--snapshot-csv", default=DEFAULT_SNAPSHOT_CSV)
    parser.add_argument("--historical-csv", default=DEFAULT_HISTORICAL_CSV)
    parser.add_argument("--skip-snapshot", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    project_id = init_earth_engine(args.key)
    asset_id = args.asset or f"projects/{project_id}/assets/{DEFAULT_ASSET_NAME}"
    change_csv = (
        args.change_csv
        or f"FLOODLENS_Shalla_Unions_Change_{args.t1}_to_{args.t2}.csv"
    )

    unions_fc, _, _ = load_unions_fc(asset_id)

    print(f"\nComputing union-level change: {args.t1} -> {args.t2}")
    change_df = compute_union_change(unions_fc, args.t1, args.t2)

    print("\n--- Union Change Results (ranked by % newly mapped water) ---")
    cols = [
        "union_name",
        "union_area_km2",
        "t1_water_km2",
        "t2_water_km2",
        "newly_mapped_water_km2",
        "newly_mapped_pct_of_union",
        "valid_overlap_pct",
    ]
    print(change_df[cols].to_string(index=False))

    tot_area = change_df["union_area_km2"].sum()
    tot_new = change_df["newly_mapped_water_km2"].sum()
    tot_net = change_df["net_water_change_km2"].sum()
    print(
        f"\n4-Union Total Area: {tot_area:.2f} km² | "
        f"Newly Mapped: {tot_new:.2f} km² | Net Change: {tot_net:+.2f} km²"
    )

    if args.dry_run:
        print(f"\n[DRY RUN] Would save change CSV to '{change_csv}'.")
    else:
        change_df.to_csv(change_csv, index=False)
        print(f"\nSaved change CSV: {change_csv}")

    if not args.skip_snapshot:
        snap_date = (
            resolve_latest_usable_date(args.historical_csv)
            if args.snapshot_date == "latest"
            else args.snapshot_date
        )
        if snap_date:
            print(f"\nComputing union snapshot for: {snap_date}")
            snap_df = compute_union_snapshot(unions_fc, snap_date)
            s_cols = [
                "obs_date",
                "union_name",
                "union_area_km2",
                "total_water_km2",
                "water_pct_of_union",
                "valid_coverage_pct",
                "is_usable",
            ]
            print(snap_df[s_cols].to_string(index=False))
            if args.dry_run:
                print(f"[DRY RUN] Would update snapshot CSV '{args.snapshot_csv}'.")
            else:
                upsert_snapshot_csv(snap_df, args.snapshot_csv)
                print(f"Saved snapshot CSV: {args.snapshot_csv}")
        else:
            print("Skipping snapshot — no usable date found in main CSV.")


if __name__ == "__main__":
    main()