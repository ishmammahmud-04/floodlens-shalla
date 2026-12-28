"""
FLOODLENS — Export Offline Satellite Map Layers, Boundaries & Upazila Change CSV

Uses sampleRectangle() + Pillow/NumPy instead of getThumbURL(), so it only needs
standard Earth Engine compute permission (no earthengine.thumbnails.create required).

Generates:
1. FLOODLENS_Shalla_Change_<T1>_to_<T2>.csv  (reproducible upazila change + metadata)
2. cache/maps/s1_dry_<T1>.png                (transparent dry, blue/cyan water, grey masked)
3. cache/maps/s1_peak_<T2>.png
4. cache/maps/s1_latest_<LATEST>.png
5. cache/maps/s1_change_<T1>_to_<T2>.png     (persistent=blue, new=vermilion, receding=sky, masked=grey)
6. cache/maps/dem_lt5m.png                   (Copernicus GLO-30 <5 m low-lying terrain)
7. cache/maps/shalla_adm3.geojson            (Shalla Upazila outline)
8. cache/maps/shalla_unions.geojson          (ADM4 union polygons, Sulla -> Shalla normalized)
9. cache/maps/bounds.json                    (exact EPSG:3857 image bounds + real union centroids)
10. cache/maps/mosaic_audit.json             (granule IDs, UTC times, platform, pass check)
"""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import ee
import numpy as np
import pandas as pd
from PIL import Image

import data_fetcher as df_mod
import satellite_processing as sp
import union_fetcher as uf_mod

OUT_DIR = os.path.join("cache", "maps")
CORE_UNIONS = {"Shalla", "Atgaon", "Bahara", "Habibpur"}
DEM_COLLECTION = "COPERNICUS/DEM/GLO30"
BBOX_PAD_DEG = 0.012
MAX_GRID_DIM = 380  # 380x380 = 144,400 px (safely under EE's 262,144 sampleRectangle limit)
EARTH_RADIUS_M = 6378137.0

WATER_PALETTE: Dict[int, Tuple[int, int, int, int]] = {
    1: (3, 105, 161, 255),     # #0369a1 open water
    2: (6, 182, 212, 255),     # #06b6d4 inundated vegetation
    3: (107, 114, 128, 255),   # #6b7280 masked / unavailable
}

CHANGE_PALETTE: Dict[int, Tuple[int, int, int, int]] = {
    1: (37, 99, 235, 255),     # #2563eb persistent water
    2: (234, 88, 12, 255),     # #ea580c newly mapped water (colour-blind-friendly vermilion)
    3: (103, 232, 249, 255),   # #67e8f9 receding water
    4: (107, 114, 128, 255),   # #6b7280 uncomparable / masked in T1 or T2
}

DEM_PALETTE: Dict[int, Tuple[int, int, int, int]] = {
    1: (245, 158, 11, 255),    # #f59e0b low-lying terrain (<5 m)
}


def _lonlat_to_3857(lon: float, lat: float) -> Tuple[float, float]:
    x = EARTH_RADIUS_M * math.radians(lon)
    y = EARTH_RADIUS_M * math.log(math.tan(math.pi / 4.0 + math.radians(lat) / 2.0))
    return x, y


def _3857_to_lonlat(x: float, y: float) -> Tuple[float, float]:
    lon = math.degrees(x / EARTH_RADIUS_M)
    lat = math.degrees(2.0 * math.atan(math.exp(y / EARTH_RADIUS_M)) - math.pi / 2.0)
    return lon, lat


def _build_export_grid(
    west: float, south: float, east: float, north: float, max_dim: int = MAX_GRID_DIM
) -> Dict[str, Any]:
    x_min, y_min = _lonlat_to_3857(west, south)
    x_max, y_max = _lonlat_to_3857(east, north)
    width_m = x_max - x_min
    height_m = y_max - y_min

    scale_m = float(max(60, math.ceil(max(width_m, height_m) / max_dim)))
    cols = math.ceil(width_m / scale_m)
    rows = math.ceil(height_m / scale_m)

    # Snap outer edge to exact integer pixels so bounds.json aligns with the raster grid
    x_max_snapped = x_min + cols * scale_m
    y_min_snapped = y_max - rows * scale_m
    east_snapped, south_snapped = _3857_to_lonlat(x_max_snapped, y_min_snapped)

    # Slight 0.1 m inset prevents floating-point edge rounding from pulling an extra row/col
    sample_box = ee.Geometry.Rectangle(
        [x_min + 0.1, y_min_snapped + 0.1, x_max_snapped - 0.1, y_max - 0.1],
        proj="EPSG:3857",
        geodesic=False,
    )
    return {
        "crs_transform": [scale_m, 0.0, x_min, 0.0, -scale_m, y_max],
        "sample_box": sample_box,
        "west": round(west, 6),
        "south": round(south_snapped, 6),
        "east": round(east_snapped, 6),
        "north": round(north, 6),
        "scale_m": scale_m,
        "cols": cols,
        "rows": rows,
    }


def _export_class_png(
    cls_img: ee.Image,
    grid: Dict[str, Any],
    palette_rgba: Dict[int, Tuple[int, int, int, int]],
    out_path: str,
) -> None:
    reprojected = (
        cls_img.toUint8()
        .rename("cls")
        .reproject(crs="EPSG:3857", crsTransform=grid["crs_transform"])
    )
    raw_grid = (
        reprojected.sampleRectangle(region=grid["sample_box"], defaultValue=0)
        .get("cls")
        .getInfo()
    )
    arr = np.array(raw_grid, dtype=np.uint8)
    rgba = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
    for cls_val, color in palette_rgba.items():
        rgba[arr == cls_val] = color

    Image.fromarray(rgba, mode="RGBA").save(out_path, format="PNG")
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"  Saved {out_path} ({arr.shape[1]}x{arr.shape[0]} px, {size_kb:.1f} KB)")


def _water_class_image(mosaic: ee.Image, clip_geom: ee.Geometry) -> ee.Image:
    """0=valid dry or outside AOI (transparent), 1=open water, 2=inund veg, 3=masked."""
    wtr = mosaic.select(sp.WTR_BAND).unmask(999).clip(clip_geom)
    return (
        ee.Image(3)
        .where(wtr.eq(0), 0)
        .where(wtr.eq(3), 2)
        .where(wtr.eq(1), 1)
        .clip(clip_geom)
        .unmask(0)
        .toUint8()
        .rename("cls")
    )


def _change_class_image(
    mosaic_t1: ee.Image, mosaic_t2: ee.Image, clip_geom: ee.Geometry
) -> ee.Image:
    """
    0 = persistent non-water or outside AOI (transparent)
    1 = persistent water
    2 = newly mapped water
    3 = receding water
    4 = uncomparable / masked in T1 or T2
    """
    w1 = mosaic_t1.select(sp.WTR_BAND).unmask(999).clip(clip_geom)
    w2 = mosaic_t2.select(sp.WTR_BAND).unmask(999).clip(clip_geom)
    valid1 = w1.lt(250)
    valid2 = w2.lt(250)
    both_valid = valid1.And(valid2)
    water1 = w1.eq(1).Or(w1.eq(3))
    water2 = w2.eq(1).Or(w2.eq(3))
    dry1 = w1.eq(0)
    dry2 = w2.eq(0)

    return (
        ee.Image(4)
        .where(both_valid.And(dry1).And(dry2), 0)
        .where(both_valid.And(water1).And(water2), 1)
        .where(both_valid.And(dry1).And(water2), 2)
        .where(both_valid.And(water1).And(dry2), 3)
        .clip(clip_geom)
        .unmask(0)
        .toUint8()
        .rename("cls")
    )


def _area_band(mask_img: ee.Image, name: str, px_area_km2: ee.Image) -> ee.Image:
    return px_area_km2.updateMask(mask_img).rename(name)


def _compute_upazila_change_row(
    shalla_geom: ee.Geometry,
    shalla_area_km2: float,
    mosaic_t1: ee.Image,
    meta_t1: Dict[str, Any],
    mosaic_t2: ee.Image,
    meta_t2: Dict[str, Any],
    adm3_asset: str,
) -> Dict[str, Any]:
    w1 = mosaic_t1.select(sp.WTR_BAND).unmask(999)
    w2 = mosaic_t2.select(sp.WTR_BAND).unmask(999)
    c2 = mosaic_t2.select(sp.CONF_BAND).unmask(999)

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
    pot_veg_t2 = valid2.And(c2.eq(5))

    px_area = ee.Image.pixelArea().divide(1e6)
    stack = ee.Image.cat(
        [
            _area_band(water1, "t1_water_km2", px_area),
            _area_band(valid1, "t1_valid_km2", px_area),
            _area_band(water2, "t2_water_km2", px_area),
            _area_band(valid2, "t2_valid_km2", px_area),
            _area_band(newly_mapped, "newly_mapped_water_km2", px_area),
            _area_band(persistent_non_water, "persistent_non_water_km2", px_area),
            _area_band(persistent_water, "persistent_water_km2", px_area),
            _area_band(receding, "receding_water_km2", px_area),
            _area_band(uncomparable, "uncomparable_masked_km2", px_area),
            _area_band(both_valid, "both_valid_km2", px_area),
            _area_band(nw_high_open, "new_water_high_conf_open_km2", px_area),
            _area_band(nw_conf_veg, "new_water_confirmed_inund_veg_km2", px_area),
            _area_band(nw_mod_open, "new_water_mod_conf_open_km2", px_area),
            _area_band(pot_veg_t2, "potential_inund_veg_t2_km2", px_area),
        ]
    )

    stats = (
        stack.reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=shalla_geom,
            scale=30,
            maxPixels=1e9,
            bestEffort=False,
            tileScale=4,
        ).getInfo()
        or {}
    )

    denom = shalla_area_km2 if shalla_area_km2 > 0 else 1.0
    t1_w = float(stats.get("t1_water_km2") or 0.0)
    t1_v = float(stats.get("t1_valid_km2") or 0.0)
    t2_w = float(stats.get("t2_water_km2") or 0.0)
    t2_v = float(stats.get("t2_valid_km2") or 0.0)
    nm = float(stats.get("newly_mapped_water_km2") or 0.0)
    p_dry = float(stats.get("persistent_non_water_km2") or 0.0)
    p_w = float(stats.get("persistent_water_km2") or 0.0)
    rec = float(stats.get("receding_water_km2") or 0.0)
    uncomp = float(stats.get("uncomparable_masked_km2") or 0.0)
    b_valid = float(stats.get("both_valid_km2") or 0.0)
    nw_hi = float(stats.get("new_water_high_conf_open_km2") or 0.0)
    nw_v = float(stats.get("new_water_confirmed_inund_veg_km2") or 0.0)
    nw_m = float(stats.get("new_water_mod_conf_open_km2") or 0.0)
    nw_edge = max(0.0, nm - (nw_hi + nw_v + nw_m))
    pot_v2 = float(stats.get("potential_inund_veg_t2_km2") or 0.0)

    return {
        "area_name": "Shalla Upazila",
        "boundary_source": adm3_asset,
        "satellite_product": sp.OPERA_COLLECTION,
        "mosaic_method": sp.MOSAIC_METHOD,
        "processing_timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "t1_date": meta_t1["obs_date"],
        "t1_acquisition_time_utc": meta_t1["acquisition_time_utc"],
        "t1_platform": meta_t1["platform"],
        "t1_orbit_pass": meta_t1["orbit_pass"],
        "t1_granule_count": meta_t1["granule_count"],
        "t1_granule_ids": "; ".join(meta_t1["granule_ids"]),
        "t1_pass_compatible": meta_t1["pass_compatible"],
        "t2_date": meta_t2["obs_date"],
        "t2_acquisition_time_utc": meta_t2["acquisition_time_utc"],
        "t2_platform": meta_t2["platform"],
        "t2_orbit_pass": meta_t2["orbit_pass"],
        "t2_granule_count": meta_t2["granule_count"],
        "t2_granule_ids": "; ".join(meta_t2["granule_ids"]),
        "t2_pass_compatible": meta_t2["pass_compatible"],
        "shalla_geom_area_km2": round(shalla_area_km2, 6),
        "t1_water_km2": round(t1_w, 6),
        "t1_water_pct": round((t1_w / denom) * 100.0, 2),
        "t1_valid_cov_pct": round((t1_v / denom) * 100.0, 2),
        "t2_water_km2": round(t2_w, 6),
        "t2_water_pct": round((t2_w / denom) * 100.0, 2),
        "t2_valid_cov_pct": round((t2_v / denom) * 100.0, 2),
        "newly_mapped_water_km2": round(nm, 6),
        "newly_mapped_pct_of_shalla": round((nm / denom) * 100.0, 2),
        "persistent_non_water_km2": round(p_dry, 6),
        "persistent_water_km2": round(p_w, 6),
        "receding_water_km2": round(rec, 6),
        "uncomparable_masked_km2": round(uncomp, 6),
        "both_valid_km2": round(b_valid, 6),
        "valid_overlap_pct": round((b_valid / denom) * 100.0, 2),
        "net_water_change_km2": round(nm - rec, 6),
        "new_water_high_conf_open_km2": round(nw_hi, 6),
        "new_water_confirmed_inund_veg_km2": round(nw_v, 6),
        "new_water_mod_conf_open_km2": round(nw_m, 6),
        "new_water_other_conf_edge_km2": round(nw_edge, 6),
        "potential_inund_veg_t2_km2": round(pot_v2, 6),
    }


def _export_boundaries_and_centroids(
    shalla_geom: ee.Geometry, unions_fc: ee.FeatureCollection
) -> Dict[str, List[float]]:
    adm3_geom_info = shalla_geom.simplify(maxError=15).getInfo()
    adm3_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "Shalla Upazila", "district": "Sunamganj"},
                "geometry": adm3_geom_info,
            }
        ],
    }
    adm3_path = os.path.join(OUT_DIR, "shalla_adm3.geojson")
    with open(adm3_path, "w", encoding="utf-8") as fh:
        json.dump(adm3_geojson, fh)
    print(f"  Saved {adm3_path}")

    def _enrich_union(feat: ee.Feature) -> ee.Feature:
        c = feat.geometry().centroid(maxError=10).coordinates()
        return feat.set("c_lon", c.get(0)).set("c_lat", c.get(1)).simplify(maxError=15)

    unions_info = unions_fc.map(_enrich_union).getInfo() or {}
    out_features: List[Dict[str, Any]] = []
    largest_by_core: Dict[str, Tuple[float, List[float]]] = {}

    for feat in unions_info.get("features", []):
        props = feat.get("properties") or {}
        union_name, shape_name, shape_id = uf_mod._extract_union_meta(props)
        area_km2 = float(props.get("ee_area_km2") or 0.0)
        is_core = union_name in CORE_UNIONS
        c_lat = props.get("c_lat")
        c_lon = props.get("c_lon")
        if is_core and c_lat is not None and c_lon is not None:
            prev = largest_by_core.get(union_name)
            if prev is None or area_km2 > prev[0]:
                largest_by_core[union_name] = (
                    area_km2,
                    [round(float(c_lat), 6), round(float(c_lon), 6)],
                )

        out_features.append(
            {
                "type": "Feature",
                "properties": {
                    "union_name": union_name,
                    "shape_name": shape_name,
                    "shape_id": shape_id,
                    "area_km2": round(area_km2, 4),
                    "is_core": is_core,
                },
                "geometry": feat.get("geometry"),
            }
        )

    unions_path = os.path.join(OUT_DIR, "shalla_unions.geojson")
    with open(unions_path, "w", encoding="utf-8") as fh:
        json.dump({"type": "FeatureCollection", "features": out_features}, fh)
    print(f"  Saved {unions_path} ({len(out_features)} feature(s))")

    return {k: v[1] for k, v in sorted(largest_by_core.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export FLOODLENS offline map layers & change CSV.")
    parser.add_argument("--key", default=df_mod.DEFAULT_KEY_FILE)
    parser.add_argument("--adm3-asset", default=df_mod.DEFAULT_ASSET_ID)
    parser.add_argument("--adm4-asset", default=None)
    parser.add_argument("--t1", default="2025-04-06")
    parser.add_argument("--t2", default="2025-06-17")
    parser.add_argument("--latest", default="latest")
    parser.add_argument("--hist-csv", default=df_mod.DEFAULT_CSV)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    project_id = df_mod.init_earth_engine(key_file=args.key)
    adm4_asset = args.adm4_asset or f"projects/{project_id}/assets/{uf_mod.DEFAULT_ASSET_NAME}"

    shalla_fc = (
        ee.FeatureCollection(args.adm3_asset)
        .filter(ee.Filter.eq("adm2_name", df_mod.DISTRICT_NAME))
        .filter(ee.Filter.eq("adm3_name", df_mod.UPAZILA_NAME))
    )
    shalla_geom = shalla_fc.geometry()
    shalla_area_km2 = float(shalla_geom.area(maxError=1).divide(1e6).getInfo())
    print(f"Loaded Shalla ADM3 ({shalla_area_km2:.2f} km²)")

    unions_fc, _, _ = uf_mod.load_unions_fc(adm4_asset)

    latest_date = (
        uf_mod.resolve_latest_usable_date(args.hist_csv)
        if args.latest == "latest"
        else args.latest
    )
    print(f"Dates: T1={args.t1} | T2={args.t2} | Latest={latest_date}")

    mosaic_t1, meta_t1 = sp.build_daily_mosaic(args.t1, shalla_geom, allow_empty=False)
    mosaic_t2, meta_t2 = sp.build_daily_mosaic(args.t2, shalla_geom, allow_empty=False)
    mosaic_latest, meta_latest = (
        sp.build_daily_mosaic(latest_date, shalla_geom, allow_empty=True)
        if latest_date
        else (None, {})
    )

    print(f"  T1 granules ({meta_t1['granule_count']}): compatible={meta_t1['pass_compatible']} | {meta_t1['orbit_pass']}")
    print(f"  T2 granules ({meta_t2['granule_count']}): compatible={meta_t2['pass_compatible']} | {meta_t2['orbit_pass']}")
    if latest_date and meta_latest:
        print(f"  Latest granules ({meta_latest['granule_count']}): compatible={meta_latest['pass_compatible']} | {meta_latest['orbit_pass']}")

    # 1. Reproducible Upazila T1 -> T2 Change CSV
    change_csv = f"FLOODLENS_Shalla_Change_{args.t1}_to_{args.t2}.csv"
    change_row = _compute_upazila_change_row(
        shalla_geom, shalla_area_km2, mosaic_t1, meta_t1, mosaic_t2, meta_t2, args.adm3_asset
    )
    pd.DataFrame([change_row]).to_csv(change_csv, index=False)
    print(
        f"\nSaved {change_csv} | Newly mapped={change_row['newly_mapped_water_km2']:.2f} km² "
        f"| Persistent={change_row['persistent_water_km2']:.2f} km² "
        f"| Receding={change_row['receding_water_km2']:.2f} km² "
        f"| Valid overlap={change_row['valid_overlap_pct']:.2f}%"
    )

    # 2. Exact Web Mercator pixel grid for sampleRectangle() PNG export
    ring = shalla_geom.bounds(maxError=10).coordinates().getInfo()[0]
    lons = [pt[0] for pt in ring]
    lats = [pt[1] for pt in ring]
    grid = _build_export_grid(
        west=min(lons) - BBOX_PAD_DEG,
        south=min(lats) - BBOX_PAD_DEG,
        east=max(lons) + BBOX_PAD_DEG,
        north=max(lats) + BBOX_PAD_DEG,
    )
    print(
        f"\nExporting transparent PNG overlays via sampleRectangle "
        f"({grid['cols']}x{grid['rows']} px, ~{grid['scale_m']:.0f} m Mercator grid) ..."
    )
    _export_class_png(_water_class_image(mosaic_t1, shalla_geom), grid, WATER_PALETTE, os.path.join(OUT_DIR, f"s1_dry_{args.t1}.png"))
    _export_class_png(_water_class_image(mosaic_t2, shalla_geom), grid, WATER_PALETTE, os.path.join(OUT_DIR, f"s1_peak_{args.t2}.png"))
    _export_class_png(_change_class_image(mosaic_t1, mosaic_t2, shalla_geom), grid, CHANGE_PALETTE, os.path.join(OUT_DIR, f"s1_change_{args.t1}_to_{args.t2}.png"))
    if mosaic_latest is not None and latest_date:
        _export_class_png(_water_class_image(mosaic_latest, shalla_geom), grid, WATER_PALETTE, os.path.join(OUT_DIR, f"s1_latest_{latest_date}.png"))

    try:
        dem = ee.ImageCollection(DEM_COLLECTION).filterBounds(shalla_geom).select("DEM").mosaic()
        dem_cls = dem.lt(5).clip(shalla_geom).unmask(0).toUint8().rename("cls")
        _export_class_png(dem_cls, grid, DEM_PALETTE, os.path.join(OUT_DIR, "dem_lt5m.png"))
    except Exception as err:
        print(f"  [WARN] Skipped dem_lt5m.png ({err})")

    # 3. GeoJSON boundaries + true polygon centroids
    print("\nExporting GeoJSON boundaries & real union centroids ...")
    union_centroids = _export_boundaries_and_centroids(shalla_geom, unions_fc)
    print(f"  Core union centroids: {union_centroids}")

    bounds_payload = {
        "west": grid["west"],
        "south": grid["south"],
        "east": grid["east"],
        "north": grid["north"],
        "crs": "EPSG:3857",
        "grid_scale_m": grid["scale_m"],
        "grid_cols": grid["cols"],
        "grid_rows": grid["rows"],
        "t1_date": args.t1,
        "t2_date": args.t2,
        "latest_date": latest_date,
        "union_centroids": union_centroids,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    bounds_path = os.path.join(OUT_DIR, "bounds.json")
    with open(bounds_path, "w", encoding="utf-8") as fh:
        json.dump(bounds_payload, fh, indent=2)
    print(f"  Saved {bounds_path}")

    audit_path = os.path.join(OUT_DIR, "mosaic_audit.json")
    with open(audit_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "mosaic_method": sp.MOSAIC_METHOD,
                "t1": meta_t1,
                "t2": meta_t2,
                "latest": meta_latest,
            },
            fh,
            indent=2,
        )
    print(f"  Saved {audit_path}")
    print("\nDone! Re-run: python verify_software.py --receiver-url http://127.0.0.1:8000")


if __name__ == "__main__":
    main()