"""
FLOODLENS v2 — Static Terrain (DEM) & Population (WorldPop) Extractor

Extracts union-level elevation statistics (Copernicus GLO-30 DEM, 30 m) and
population totals (WorldPop 100 m Bangladesh) for Shalla Upazila using the
verified Earth Engine asset `Shalla_Unions_Source`, normalizes `Sulla` -> `Shalla`,
and writes `FLOODLENS_Shalla_Unions_Terrain_Pop.csv`.

Usage:
    python terrain_pop_fetcher.py
    python terrain_pop_fetcher.py --asset projects/modern-heading-519010-k1/assets/Shalla_Unions_Source
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone

import ee
import pandas as pd
from google.oauth2 import service_account

DEFAULT_PROJECT = "modern-heading-519010-k1"
DEFAULT_KEY_PATH = ".secrets/gee-key.json"
DEFAULT_ASSET = f"projects/{DEFAULT_PROJECT}/assets/Shalla_Unions_Source"
DEFAULT_OUT = "FLOODLENS_Shalla_Unions_Terrain_Pop.csv"
CORE_UNIONS = {"Shalla", "Atgaon", "Bahara", "Habibpur"}
NAME_CANDIDATES = ("union_name", "shapeName", "ADM4_EN", "NAME_4", "name", "UNION_NAME")


def init_ee(project: str = DEFAULT_PROJECT, key_path: str = DEFAULT_KEY_PATH) -> None:
    if os.path.exists(key_path):
        creds = service_account.Credentials.from_service_account_file(
            key_path,
            scopes=["https://www.googleapis.com/auth/earthengine"],
        )
        ee.Initialize(credentials=creds, project=project)
        print(f"Authenticated to Earth Engine project: {project} (service account)")
    else:
        ee.Initialize(project=project)
        print(f"Authenticated to Earth Engine project: {project} (default credentials)")


def normalize_union_name(raw_name: str) -> str:
    name = str(raw_name).strip()
    if name.lower() == "sulla":
        return "Shalla"
    return name


def detect_name_property(fc: ee.FeatureCollection) -> str:
    sample_info = fc.first().getInfo()
    props = sample_info.get("properties", {}) if sample_info else {}
    for key in NAME_CANDIDATES:
        if key in props:
            print(f"Using union name property: '{key}'")
            return key
    raise KeyError(
        f"Could not find union name property. Available properties: {sorted(props.keys())}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract DEM elevation & WorldPop population per Shalla union."
    )
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--key-path", default=DEFAULT_KEY_PATH)
    parser.add_argument("--asset", default=DEFAULT_ASSET)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    init_ee(project=args.project, key_path=args.key_path)

    fc = ee.FeatureCollection(args.asset)
    name_prop = detect_name_property(fc)
    n_features = int(fc.size().getInfo())
    print(f"Loaded asset: {args.asset} ({n_features} polygons)")

    # Attach unique row index + geodesic area (km2)
    fc_list = fc.toList(n_features)

    def _tag_area(i):
        f = ee.Feature(fc_list.get(i))
        area_km2 = f.geometry().area(maxError=1).divide(1e6)
        return f.set({"_poly_id": i, "union_area_km2": area_km2})

    fc_tagged = ee.FeatureCollection(ee.List.sequence(0, n_features - 1).map(_tag_area))

    # 1. Copernicus GLO-30 DEM (30 m) — ImageCollection -> mosaic
    dem = (
        ee.ImageCollection("COPERNICUS/DEM/GLO30")
        .filterBounds(fc_tagged.geometry())
        .select("DEM")
        .mosaic()
        .rename("elev_m")
    )
    # Binary masks for low-lying land shares (0..1 -> multiply by 100 for %)
    dem_stack = ee.Image.cat(
        [
            dem,
            dem.lt(5).rename("lt5m"),
            dem.lt(7).rename("lt7m"),
            dem.lt(10).rename("lt10m"),
        ]
    )

    dem_reducer = (
        ee.Reducer.mean()
        .combine(ee.Reducer.minMax(), sharedInputs=True)
        .combine(ee.Reducer.percentile([10, 50, 90]), sharedInputs=True)
    )
    dem_fc = dem_stack.reduceRegions(
        collection=fc_tagged,
        reducer=dem_reducer,
        scale=30,
        tileScale=2,
    )
    dem_features = dem_fc.getInfo().get("features", [])

    # 2. WorldPop 100 m Bangladesh — latest available year dynamically selected
    pop_col = (
        ee.ImageCollection("WorldPop/GP/100m/pop")
        .filter(ee.Filter.eq("country", "BGD"))
        .sort("year", False)
    )
    pop_img = pop_col.first().select("population")
    pop_year = pop_img.get("year").getInfo()
    pop_proj = pop_img.projection()
    pop_crs = pop_proj.crs().getInfo()
    pop_scale = float(pop_proj.nominalScale().getInfo())
    print(
        f"WorldPop source: BGD year={pop_year} | crs={pop_crs} | native_scale={pop_scale:.2f} m"
    )

    pop_fc = pop_img.reduceRegions(
        collection=fc_tagged,
        reducer=ee.Reducer.sum(),
        crs=pop_crs,
        scale=pop_scale,
        tileScale=2,
    )
    pop_features = pop_fc.getInfo().get("features", [])

    pop_by_id: dict[int, float] = {}
    for feat in pop_features:
        props = feat.get("properties", {})
        pid = int(props["_poly_id"])
        pop_by_id[pid] = float(props.get("sum") or 0.0)

    extracted_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    for feat in dem_features:
        p = feat.get("properties", {})
        pid = int(p["_poly_id"])
        raw_name = p.get(name_prop, f"poly_{pid}")
        union_name = normalize_union_name(raw_name)
        area_km2 = float(p.get("union_area_km2") or 0.0)
        pop_total = pop_by_id.get(pid, 0.0)
        pop_density = (pop_total / area_km2) if area_km2 > 0 else 0.0

        rows.append(
            {
                "union_name": union_name,
                "raw_name": str(raw_name).strip(),
                "is_core_union": union_name in CORE_UNIONS,
                "union_area_km2": round(area_km2, 6),
                "elev_mean_m": round(float(p["elev_m_mean"]), 3) if p.get("elev_m_mean") is not None else None,
                "elev_min_m": round(float(p["elev_m_min"]), 3) if p.get("elev_m_min") is not None else None,
                "elev_p10_m": round(float(p["elev_m_p10"]), 3) if p.get("elev_m_p10") is not None else None,
                "elev_median_m": round(float(p["elev_m_p50"]), 3) if p.get("elev_m_p50") is not None else None,
                "elev_p90_m": round(float(p["elev_m_p90"]), 3) if p.get("elev_m_p90") is not None else None,
                "elev_max_m": round(float(p["elev_m_max"]), 3) if p.get("elev_m_max") is not None else None,
                "low_lying_pct_lt5m": round(float(p["lt5m_mean"]) * 100.0, 2) if p.get("lt5m_mean") is not None else None,
                "low_lying_pct_lt7m": round(float(p["lt7m_mean"]) * 100.0, 2) if p.get("lt7m_mean") is not None else None,
                "low_lying_pct_lt10m": round(float(p["lt10m_mean"]) * 100.0, 2) if p.get("lt10m_mean") is not None else None,
                "worldpop_year": pop_year,
                "worldpop_total": round(pop_total, 1),
                "pop_density_per_km2": round(pop_density, 1),
                "dem_source": "COPERNICUS/DEM/GLO30",
                "pop_source": "WorldPop/GP/100m/pop",
                "extracted_utc": extracted_utc,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(
        by=["is_core_union", "union_area_km2"], ascending=[False, False]
    ).reset_index(drop=True)
    df.to_csv(args.out, index=False)

    core = df[df["is_core_union"]]
    print(f"\nSaved {len(df)} polygons to {args.out}")
    print(f"Total area: {df['union_area_km2'].sum():.2f} km² | Total WorldPop: {df['worldpop_total'].sum():,.0f}")
    print(f"Core 4 unions: {len(core)} | Area: {core['union_area_km2'].sum():.2f} km² | WorldPop: {core['worldpop_total'].sum():,.0f}\n")
    cols_show = [
        "union_name",
        "union_area_km2",
        "elev_mean_m",
        "elev_median_m",
        "low_lying_pct_lt5m",
        "low_lying_pct_lt7m",
        "worldpop_total",
        "pop_density_per_km2",
    ]
    print(core[cols_show].to_string(index=False))

    if len(core) != 4:
        print(
            f"\nWARNING: Expected 4 core unions, found {len(core)}. Check union name normalization!",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()