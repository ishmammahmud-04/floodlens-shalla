"""
FLOODLENS v2 — Multi-Source Hydrometeorological Fetcher (Open-Meteo + Fallback)

Integrates free, key-less basin-level hydrometeorological context for Shalla Upazila
alongside the frozen Sentinel-1 satellite pipeline:
  - Rainfall (mm/day): Open-Meteo Weather Forecast API + Historical Archive (ERA5)
  - River Discharge (m³/s): Open-Meteo Flood API (GloFAS)
    NOTE: GloFAS reports modeled river *discharge* (flow volume in m³/s),
    NOT physical river water-level gauge height in metres.

Graceful Fallback Innovation:
  If any upstream source times out, errors, or is explicitly simulated offline
  (--simulate-outage), the fetcher falls back to the last cached JSON snapshot
  (or cleanly drops that source), re-normalizes weights across available sources,
  and outputs a transparent `data_health` + `confidence_score` report.

Usage:
    python multi_source_fetcher.py
    python multi_source_fetcher.py --build-archive --start-date 2024-01-01
    python multi_source_fetcher.py --simulate-outage rainfall
    python multi_source_fetcher.py --simulate-outage rainfall,discharge
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import requests

# Shalla Upazila approximate centroid (Sunamganj District, Sylhet Division, Bangladesh)
SHALLA_LAT = 24.67
SHALLA_LON = 91.27

FORECAST_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
FLOOD_API_URL = "https://flood-api.open-meteo.com/v1/flood"

CACHE_DIR = "cache"
SNAPSHOT_PATH = os.path.join(CACHE_DIR, "multi_source_latest.json")
RAINFALL_CACHE = os.path.join(CACHE_DIR, "rainfall_forecast.json")
DISCHARGE_CACHE = os.path.join(CACHE_DIR, "discharge_forecast.json")
ARCHIVE_CSV = "FLOODLENS_Shalla_Hydromet_Archive.csv"

# Base source reliability weights for multi-source confidence reporting.
# Sentinel-1 satellite remains the primary anchor (0.50); DEM + WorldPop are static (0.15).
BASE_WEIGHTS = {
    "sentinel1": 0.50,
    "rainfall": 0.175,
    "discharge": 0.175,
    "static_dem_pop": 0.15,
}
STATIC_CSV_DEFAULT = "FLOODLENS_Shalla_Unions_Terrain_Pop.csv"
HIST_CSV_DEFAULT = "FLOODLENS_Shalla_Historical_Water_Extent_2024_2026.csv"


def _ensure_cache_dir(cache_dir: str = CACHE_DIR) -> None:
    os.makedirs(cache_dir, exist_ok=True)


def _save_json(path: str, payload: dict[str, Any]) -> None:
    _ensure_cache_dir(os.path.dirname(path) or CACHE_DIR)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _load_json(path: str) -> dict[str, Any] | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _http_get_json(url: str, params: dict[str, Any], timeout: int = 20) -> dict[str, Any]:
    resp = requests.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def compute_source_health(
    statuses: dict[str, str],
    base_weights: dict[str, float] = BASE_WEIGHTS,
) -> dict[str, Any]:
    """
    Re-normalize weights across live/usable sources and compute a confidence score.

    Status values:
      - ONLINE: fresh data fetched (100% weight retained)
      - CACHED_FALLBACK: live fetch failed, using cached copy (60% reliability factor)
      - UNAVAILABLE / SIMULATED_OUTAGE: excluded; remaining weights re-normalized to 1.0
    """
    reliability = {
        "ONLINE": 1.0,
        "CACHED_FALLBACK": 0.6,
        "UNAVAILABLE": 0.0,
        "SIMULATED_OUTAGE": 0.0,
    }
    raw_active: dict[str, float] = {}
    effective_conf = 0.0
    total_base = sum(base_weights.values()) or 1.0
    degraded: list[str] = []

    for key, w in base_weights.items():
        st = statuses.get(key, "UNAVAILABLE")
        rel = reliability.get(st, 0.0)
        effective_conf += (w / total_base) * rel
        if rel > 0:
            raw_active[key] = w
        if st != "ONLINE":
            degraded.append(f"{key}={st}")

    active_sum = sum(raw_active.values())
    normalized_weights = (
        {k: round(v / active_sum, 4) for k, v in raw_active.items()}
        if active_sum > 0
        else {}
    )

    if effective_conf >= 0.90:
        tier = "HIGH"
    elif effective_conf >= 0.65:
        tier = "MEDIUM"
    else:
        tier = "LOW"

    note = (
        "All data sources online."
        if not degraded
        else "Degraded mode (" + ", ".join(degraded) + ") — weights re-normalized across available sources."
    )
    return {
        "statuses": statuses,
        "normalized_weights": normalized_weights,
        "confidence_score": round(effective_conf, 3),
        "confidence_tier": tier,
        "mode": "FULL" if not degraded else "FALLBACK",
        "note": note,
    }


def fetch_rainfall_forecast(
    lat: float = SHALLA_LAT,
    lon: float = SHALLA_LON,
    past_days: int = 14,
    forecast_days: int = 3,
    simulate_outage: bool = False,
    cache_path: str = RAINFALL_CACHE,
) -> tuple[str, dict[str, Any] | None, str]:
    """Fetch daily rainfall history + 24/48/72h forecast from Open-Meteo."""
    if simulate_outage:
        return "SIMULATED_OUTAGE", None, "Simulated rainfall API outage requested."
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "precipitation_sum,rain_sum,precipitation_probability_max",
        "past_days": past_days,
        "forecast_days": forecast_days + 1,  # today + next 3 days
        "timezone": "UTC",
    }
    try:
        raw = _http_get_json(FORECAST_WEATHER_URL, params=params)
        wrapped = {
            "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_url": FORECAST_WEATHER_URL,
            "lat_returned": raw.get("latitude"),
            "lon_returned": raw.get("longitude"),
            "daily": raw.get("daily", {}),
            "daily_units": raw.get("daily_units", {}),
        }
        _save_json(cache_path, wrapped)
        return "ONLINE", wrapped, "Fresh Open-Meteo rainfall data retrieved."
    except Exception as err:
        cached = _load_json(cache_path)
        if cached is not None:
            return (
                "CACHED_FALLBACK",
                cached,
                f"Live fetch failed ({err}); using cached data from {cached.get('fetched_utc', 'unknown')}.",
            )
        return "UNAVAILABLE", None, f"Live fetch failed ({err}) and no cache available."


def fetch_discharge_forecast(
    lat: float = SHALLA_LAT,
    lon: float = SHALLA_LON,
    past_days: int = 14,
    forecast_days: int = 3,
    simulate_outage: bool = False,
    cache_path: str = DISCHARGE_CACHE,
) -> tuple[str, dict[str, Any] | None, str]:
    """Fetch daily GloFAS river discharge (m³/s) history + 24/48/72h forecast."""
    if simulate_outage:
        return "SIMULATED_OUTAGE", None, "Simulated GloFAS discharge outage requested."
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "river_discharge,river_discharge_mean,river_discharge_max,river_discharge_min",
        "past_days": past_days,
        "forecast_days": forecast_days + 1,
    }
    try:
        raw = _http_get_json(FLOOD_API_URL, params=params)
        wrapped = {
            "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_url": FLOOD_API_URL,
            "lat_returned": raw.get("latitude"),
            "lon_returned": raw.get("longitude"),
            "note": "Modeled GloFAS river discharge (m³/s), NOT physical gauge height (m).",
            "daily": raw.get("daily", {}),
            "daily_units": raw.get("daily_units", {}),
        }
        _save_json(cache_path, wrapped)
        return "ONLINE", wrapped, "Fresh GloFAS river discharge retrieved."
    except Exception as err:
        cached = _load_json(cache_path)
        if cached is not None:
            return (
                "CACHED_FALLBACK",
                cached,
                f"Live fetch failed ({err}); using cached data from {cached.get('fetched_utc', 'unknown')}.",
            )
        return "UNAVAILABLE", None, f"Live fetch failed ({err}) and no cache available."


def add_rolling_hydromet_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute rolling 3d/7d/14d rainfall and discharge trends sorted by obs_date."""
    out = df.copy()
    out["obs_date"] = out["obs_date"].astype(str)
    out = out.sort_values("obs_date").reset_index(drop=True)

    if "rainfall_mm" in out.columns:
        out["rainfall_mm"] = pd.to_numeric(out["rainfall_mm"], errors="coerce")
        out["rain_3d_mm"] = out["rainfall_mm"].rolling(3, min_periods=1).sum().round(2)
        out["rain_7d_mm"] = out["rainfall_mm"].rolling(7, min_periods=1).sum().round(2)
        out["rain_14d_mm"] = out["rainfall_mm"].rolling(14, min_periods=1).sum().round(2)

    if "river_discharge_m3s" in out.columns:
        out["river_discharge_m3s"] = pd.to_numeric(out["river_discharge_m3s"], errors="coerce")
        out["discharge_3d_avg_m3s"] = out["river_discharge_m3s"].rolling(3, min_periods=1).mean().round(2)
        out["discharge_7d_avg_m3s"] = out["river_discharge_m3s"].rolling(7, min_periods=1).mean().round(2)
        out["discharge_change_3d_m3s"] = (
            out["river_discharge_m3s"] - out["river_discharge_m3s"].shift(3)
        ).round(2)

    return out


def _daily_dict_to_df(daily: dict[str, Any], mapping: dict[str, str]) -> pd.DataFrame:
    times = daily.get("time", [])
    if not times:
        return pd.DataFrame(columns=["obs_date", *mapping.values()])
    data: dict[str, Any] = {"obs_date": times}
    for src_col, dst_col in mapping.items():
        data[dst_col] = daily.get(src_col, [None] * len(times))
    return pd.DataFrame(data)


def summarize_horizons(
    rain_data: dict[str, Any] | None,
    discharge_data: dict[str, Any] | None,
    today_utc: str | None = None,
) -> dict[str, Any]:
    """Extract past 3d/7d/14d summaries and +24h/+48h/+72h outlook rows."""
    today_str = today_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    rain_df = (
        _daily_dict_to_df(
            rain_data.get("daily", {}),
            {
                "precipitation_sum": "rainfall_mm",
                "rain_sum": "rain_only_mm",
                "precipitation_probability_max": "precip_prob_pct",
            },
        )
        if rain_data
        else pd.DataFrame(columns=["obs_date", "rainfall_mm", "rain_only_mm", "precip_prob_pct"])
    )
    dis_df = (
        _daily_dict_to_df(
            discharge_data.get("daily", {}),
            {
                "river_discharge": "river_discharge_m3s",
                "river_discharge_mean": "river_discharge_mean_m3s",
                "river_discharge_max": "river_discharge_max_m3s",
                "river_discharge_min": "river_discharge_min_m3s",
            },
        )
        if discharge_data
        else pd.DataFrame(
            columns=[
                "obs_date",
                "river_discharge_m3s",
                "river_discharge_mean_m3s",
                "river_discharge_max_m3s",
                "river_discharge_min_m3s",
            ]
        )
    )

    if rain_df.empty and dis_df.empty:
        return {"recent_summary": {}, "horizons": {}, "daily_table": []}

    merged = pd.merge(rain_df, dis_df, on="obs_date", how="outer")
    merged = add_rolling_hydromet_features(merged)

    hist_rows = merged[merged["obs_date"] <= today_str]
    latest_row = hist_rows.iloc[-1] if not hist_rows.empty else merged.iloc[0]

    def _safe_float(val: Any) -> float | None:
        if val is None or pd.isna(val):
            return None
        return round(float(val), 2)

    recent_summary = {
        "ref_date": str(latest_row["obs_date"]),
        "rain_latest_mm": _safe_float(latest_row.get("rainfall_mm")),
        "rain_3d_mm": _safe_float(latest_row.get("rain_3d_mm")),
        "rain_7d_mm": _safe_float(latest_row.get("rain_7d_mm")),
        "rain_14d_mm": _safe_float(latest_row.get("rain_14d_mm")),
        "discharge_latest_m3s": _safe_float(latest_row.get("river_discharge_m3s")),
        "discharge_3d_avg_m3s": _safe_float(latest_row.get("discharge_3d_avg_m3s")),
        "discharge_7d_avg_m3s": _safe_float(latest_row.get("discharge_7d_avg_m3s")),
        "discharge_change_3d_m3s": _safe_float(latest_row.get("discharge_change_3d_m3s")),
    }

    future_rows = merged[merged["obs_date"] > today_str].reset_index(drop=True)
    horizons: dict[str, Any] = {}
    for idx, label in enumerate(("24h", "48h", "72h")):
        if idx < len(future_rows):
            r = future_rows.iloc[idx]
            horizons[label] = {
                "target_date": str(r["obs_date"]),
                "forecast_rainfall_mm": _safe_float(r.get("rainfall_mm")),
                "forecast_precip_prob_pct": _safe_float(r.get("precip_prob_pct")),
                "cumulative_rain_3d_mm": _safe_float(r.get("rain_3d_mm")),
                "cumulative_rain_7d_mm": _safe_float(r.get("rain_7d_mm")),
                "forecast_discharge_m3s": _safe_float(r.get("river_discharge_m3s")),
                "forecast_discharge_max_m3s": _safe_float(r.get("river_discharge_max_m3s")),
                "forecast_discharge_min_m3s": _safe_float(r.get("river_discharge_min_m3s")),
            }

    clean_table = json.loads(merged.to_json(orient="records"))
    return {
        "recent_summary": recent_summary,
        "horizons": horizons,
        "daily_table": clean_table,
    }


def fetch_snapshot(
    lat: float = SHALLA_LAT,
    lon: float = SHALLA_LON,
    simulate_outages: set[str] | None = None,
    hist_csv: str = HIST_CSV_DEFAULT,
    static_csv: str = STATIC_CSV_DEFAULT,
    snapshot_path: str = SNAPSHOT_PATH,
) -> dict[str, Any]:
    """Run live multi-source check, apply fallback logic, and persist snapshot JSON."""
    outages = {s.strip().lower() for s in (simulate_outages or set()) if s.strip()}

    s1_status = "SIMULATED_OUTAGE" if "sentinel1" in outages else (
        "ONLINE" if os.path.exists(hist_csv) else "UNAVAILABLE"
    )
    static_status = "SIMULATED_OUTAGE" if "static_dem_pop" in outages else (
        "ONLINE" if os.path.exists(static_csv) else "UNAVAILABLE"
    )

    rain_status, rain_data, rain_msg = fetch_rainfall_forecast(
        lat=lat, lon=lon, simulate_outage=("rainfall" in outages)
    )
    dis_status, dis_data, dis_msg = fetch_discharge_forecast(
        lat=lat, lon=lon, simulate_outage=("discharge" in outages)
    )

    health = compute_source_health(
        {
            "sentinel1": s1_status,
            "rainfall": rain_status,
            "discharge": dis_status,
            "static_dem_pop": static_status,
        }
    )

    summary = summarize_horizons(rain_data, dis_data)

    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "location": {
            "name": "Shalla Upazila (centroid proxy)",
            "lat_requested": lat,
            "lon_requested": lon,
            "rain_grid_lat": rain_data.get("lat_returned") if rain_data else None,
            "rain_grid_lon": rain_data.get("lon_returned") if rain_data else None,
            "discharge_grid_lat": dis_data.get("lat_returned") if dis_data else None,
            "discharge_grid_lon": dis_data.get("lon_returned") if dis_data else None,
        },
        "source_messages": {
            "sentinel1": f"Local CSV {'found' if s1_status == 'ONLINE' else s1_status}: {hist_csv}",
            "rainfall": rain_msg,
            "discharge": dis_msg,
            "static_dem_pop": f"Local CSV {'found' if static_status == 'ONLINE' else static_status}: {static_csv}",
        },
        "data_health": health,
        "recent_summary": summary["recent_summary"],
        "horizons": summary["horizons"],
        "daily_table": summary["daily_table"],
    }
    _save_json(snapshot_path, payload)
    return payload


def build_historical_archive(
    start_date: str = "2024-01-01",
    end_date: str | None = None,
    lat: float = SHALLA_LAT,
    lon: float = SHALLA_LON,
    out_csv: str = ARCHIVE_CSV,
) -> pd.DataFrame:
    """
    Download historical daily rainfall (ERA5) and GloFAS river discharge (m³/s)
    for ML training alignment against Sentinel-1 historical dates.
    """
    if end_date is None:
        end_date = (datetime.now(timezone.utc).date() - timedelta(days=5)).isoformat()

    print(f"Fetching historical rainfall archive [{start_date} .. {end_date}]...")
    rain_raw = _http_get_json(
        ARCHIVE_WEATHER_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "daily": "precipitation_sum,rain_sum",
            "timezone": "UTC",
        },
        timeout=45,
    )
    rain_df = _daily_dict_to_df(
        rain_raw.get("daily", {}),
        {"precipitation_sum": "rainfall_mm", "rain_sum": "rain_only_mm"},
    )
    print(f"  Rainfall rows: {len(rain_df)}")

    print(f"Fetching historical GloFAS discharge archive [{start_date} .. {end_date}]...")
    dis_raw = _http_get_json(
        FLOOD_API_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "daily": "river_discharge,river_discharge_mean,river_discharge_max,river_discharge_min",
        },
        timeout=45,
    )
    dis_df = _daily_dict_to_df(
        dis_raw.get("daily", {}),
        {
            "river_discharge": "river_discharge_m3s",
            "river_discharge_mean": "river_discharge_mean_m3s",
            "river_discharge_max": "river_discharge_max_m3s",
            "river_discharge_min": "river_discharge_min_m3s",
        },
    )
    print(f"  Discharge rows: {len(dis_df)}")

    merged = pd.merge(rain_df, dis_df, on="obs_date", how="outer")
    merged = add_rolling_hydromet_features(merged)
    merged["source_note"] = "Open-Meteo ERA5 rainfall + GloFAS river discharge (m³/s)"
    merged.to_csv(out_csv, index=False)
    print(f"Saved archive ({len(merged)} daily rows) to {out_csv}")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FLOODLENS v2 multi-source hydromet fetcher with caching & fallback."
    )
    parser.add_argument("--lat", type=float, default=SHALLA_LAT)
    parser.add_argument("--lon", type=float, default=SHALLA_LON)
    parser.add_argument(
        "--simulate-outage",
        default="",
        help="Comma-separated sources to force offline (e.g., rainfall,discharge)",
    )
    parser.add_argument(
        "--build-archive",
        action="store_true",
        help="Also download full historical rainfall + GloFAS discharge archive CSV.",
    )
    parser.add_argument("--start-date", default="2024-01-01")
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--archive-out", default=ARCHIVE_CSV)
    args = parser.parse_args()

    outages = {s.strip().lower() for s in args.simulate_outage.split(",") if s.strip()}
    snap = fetch_snapshot(lat=args.lat, lon=args.lon, simulate_outages=outages)
    dh = snap["data_health"]
    print(f"\n=== Multi-Source Health: {dh['mode']} | Confidence={dh['confidence_score']} ({dh['confidence_tier']}) ===")
    for k, st in dh["statuses"].items():
        w = dh["normalized_weights"].get(k, 0.0)
        print(f"  {k:16s}: {st:16s} | norm_weight={w:.3f} | {snap['source_messages'][k]}")
    print(f"  Note: {dh['note']}")

    rs = snap["recent_summary"]
    if rs:
        print(
            f"\nRecent ({rs.get('ref_date')}): "
            f"rain={rs.get('rain_latest_mm')} mm (3d={rs.get('rain_3d_mm')}, 7d={rs.get('rain_7d_mm')}) | "
            f"discharge={rs.get('discharge_latest_m3s')} m³/s (7d_avg={rs.get('discharge_7d_avg_m3s')})"
        )
    if snap["horizons"]:
        print("\nForecast Horizons:")
        for h, row in snap["horizons"].items():
            print(
                f"  +{h} ({row['target_date']}): "
                f"rain={row['forecast_rainfall_mm']} mm (cum3d={row['cumulative_rain_3d_mm']}), "
                f"discharge={row['forecast_discharge_m3s']} m³/s"
            )
    print(f"\nSaved snapshot to {SNAPSHOT_PATH}")

    if args.build_archive:
        print()
        build_historical_archive(
            start_date=args.start_date,
            end_date=args.end_date,
            lat=args.lat,
            lon=args.lon,
            out_csv=args.archive_out,
        )


if __name__ == "__main__":
    main()