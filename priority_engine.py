"""
FLOODLENS v2 — Explainable Rescue Priority Engine & What-If Simulator

Fuses verified Sentinel-1 union-level water extent with Copernicus GLO-30 DEM
low-lying terrain (%) and WorldPop population estimates to produce:
  1. Transparent, auditable 0–100 Priority Scores for the 4 core unions
     (Shalla, Atgaon, Bahara, Habibpur), with exact factor contributions.
  2. Plain-English "Why Rank #1" explanations & human-sign-off decision gates.
  3. Interactive What-If scenario simulation (water surge, weight shifts,
     source outage confidence impact, and Hamilton largest-remainder boat allocation).

Scientific Caveats:
  - Exposed population is an *area-proportional proxy*:
        exposed_pop_est = worldpop_total * (flooded_area_km2 / union_area_km2)
    assuming uniform population density within each union. It is NOT a house-level count.
  - Scenario surge adjustments are illustrative sensitivity tests, NOT hydrological forecasts.

Usage:
    python priority_engine.py
    python priority_engine.py --mode t2_peak --boats 12
    python priority_engine.py --mode snapshot --boats 10
    python priority_engine.py --water-surge-pct 15 --boats 10 --weights 0.2,0.2,0.45,0.15
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from datetime import datetime, timezone
from typing import Any

import pandas as pd

CORE_UNIONS = ("Shalla", "Atgaon", "Bahara", "Habibpur")
DEFAULT_CHANGE_PATTERN = "FLOODLENS_Shalla_Unions_Change_*.csv"
DEFAULT_TERRAIN_POP_CSV = "FLOODLENS_Shalla_Unions_Terrain_Pop.csv"
DEFAULT_SNAPSHOT_CSV = "FLOODLENS_Shalla_Unions_Snapshots.csv"
DEFAULT_HEALTH_JSON = os.path.join("cache", "multi_source_latest.json")
DEFAULT_OUT_CSV = "FLOODLENS_Shalla_Union_Priority_Audit.csv"

DEFAULT_WEIGHTS = {
    "flood_intensity": 0.30,    # % of union flooded (0–100 physical scale)
    "flood_footprint": 0.20,    # flooded km² relative to largest union footprint (0–100)
    "pop_exposure": 0.30,       # area-proportional exposed pop relative to max union (0–100)
    "terrain_vuln": 0.20,       # % of union below 5 m elevation (0–100 physical scale)
}

FACTOR_LABELS = {
    "flood_intensity": "Relative Water Expansion (% of union)",
    "flood_footprint": "Mapped Water Footprint (km² scale)",
    "pop_exposure": "Est. Population Exposure",
    "terrain_vuln": "Low-Lying Terrain (<5 m DEM)",
}

# Candidate column names to stay resilient across fetcher versions
COL_NEW_WATER = ("newly_mapped_water_km2", "new_water_km2", "newly_water_km2", "new_water")
COL_T2_WATER = ("t2_water_km2", "peak_water_km2", "water_t2_km2", "t2_total_water_km2")
COL_SNAP_WATER = ("total_water_km2", "water_area_km2", "mapped_water_km2", "water_km2")
COL_SNAP_DATE = ("obs_date", "date", "snapshot_date")
COL_VALID_OVERLAP = ("valid_overlap_pct", "overlap_pct", "valid_pct")


def _pick_col(df: pd.DataFrame, candidates: tuple[str, ...], required: bool = True) -> str | None:
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    if required:
        raise KeyError(
            f"None of expected columns {candidates} found. Available columns: {list(df.columns)}"
        )
    return None


def _normalize_union_name(name: Any) -> str:
    s = str(name).strip()
    return "Shalla" if s.lower() == "sulla" else s


def normalize_weights(weights: dict[str, float] | None) -> dict[str, float]:
    raw = dict(DEFAULT_WEIGHTS if weights is None else weights)
    cleaned: dict[str, float] = {}
    for k in DEFAULT_WEIGHTS:
        val = float(raw.get(k, 0.0))
        cleaned[k] = max(0.0, val)
    total = sum(cleaned.values())
    if total <= 0:
        return dict(DEFAULT_WEIGHTS)
    return {k: v / total for k, v in cleaned.items()}


def load_data_health(health_json: str = DEFAULT_HEALTH_JSON) -> dict[str, Any]:
    if not os.path.exists(health_json):
        return {
            "mode": "UNKNOWN",
            "confidence_score": 0.65,
            "confidence_tier": "MEDIUM",
            "note": f"Multi-source snapshot not found ({health_json}); using default caution confidence.",
        }
    try:
        with open(health_json, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data.get("data_health", {}) or {
            "mode": "UNKNOWN",
            "confidence_score": 0.65,
            "confidence_tier": "MEDIUM",
            "note": "data_health section missing in snapshot.",
        }
    except Exception as err:
        return {
            "mode": "UNKNOWN",
            "confidence_score": 0.65,
            "confidence_tier": "MEDIUM",
            "note": f"Could not read {health_json}: {err}",
        }


def load_core_union_table(
    mode: str = "newly_mapped",
    change_csv: str | None = None,
    terrain_pop_csv: str = DEFAULT_TERRAIN_POP_CSV,
    snapshot_csv: str = DEFAULT_SNAPSHOT_CSV,
    snapshot_date: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """
    Load and join the 4 core unions from verified CSVs.

    Modes:
      - "newly_mapped": Dry-to-monsoon newly mapped water (T1 -> T2 change CSV)
      - "t2_peak": Total surface water on T2 peak date (change CSV)
      - "snapshot": Latest (or selected) single-date union snapshot CSV
    """
    if not os.path.exists(terrain_pop_csv):
        raise FileNotFoundError(
            f"Missing static terrain/pop CSV: {terrain_pop_csv}. Run `python terrain_pop_fetcher.py` first."
        )
    tp = pd.read_csv(terrain_pop_csv)
    tp["union_name"] = tp["union_name"].apply(_normalize_union_name)
    tp = tp[tp["union_name"].isin(CORE_UNIONS)].copy()

    if mode in ("newly_mapped", "t2_peak"):
        if change_csv is None:
            matches = sorted(glob.glob(DEFAULT_CHANGE_PATTERN), reverse=True)
            if not matches:
                raise FileNotFoundError(f"No union change CSV matching {DEFAULT_CHANGE_PATTERN}.")
            change_csv = matches[0]
        wdf = pd.read_csv(change_csv)
        wdf["union_name"] = wdf["union_name"].apply(_normalize_union_name)
        wdf = wdf[wdf["union_name"].isin(CORE_UNIONS)].copy()

        if mode == "newly_mapped":
            wcol = _pick_col(wdf, COL_NEW_WATER)
            context_label = f"Newly Mapped Water ({os.path.basename(change_csv)})"
        else:
            wcol = _pick_col(wdf, COL_T2_WATER)
            context_label = f"T2 Peak Total Water ({os.path.basename(change_csv)})"

        ov_col = _pick_col(wdf, COL_VALID_OVERLAP, required=False)
        keep = pd.DataFrame(
            {
                "union_name": wdf["union_name"].values,
                "base_flooded_km2": pd.to_numeric(wdf[wcol], errors="coerce").fillna(0.0).values,
                "valid_overlap_pct": (
                    pd.to_numeric(wdf[ov_col], errors="coerce").fillna(100.0).values
                    if ov_col
                    else [100.0] * len(wdf)
                ),
            }
        )
    elif mode == "snapshot":
        if not os.path.exists(snapshot_csv):
            raise FileNotFoundError(f"Missing union snapshot CSV: {snapshot_csv}.")
        sdf = pd.read_csv(snapshot_csv)
        sdf["union_name"] = sdf["union_name"].apply(_normalize_union_name)
        dcol = _pick_col(sdf, COL_SNAP_DATE)
        target_date = snapshot_date or str(sdf[dcol].astype(str).max())
        sdf = sdf[(sdf[dcol].astype(str) == target_date) & (sdf["union_name"].isin(CORE_UNIONS))].copy()
        if sdf.empty:
            raise ValueError(f"No core union rows found in {snapshot_csv} for date={target_date}")
        wcol = _pick_col(sdf, COL_SNAP_WATER)
        ov_col = _pick_col(sdf, COL_VALID_OVERLAP, required=False)
        keep = pd.DataFrame(
            {
                "union_name": sdf["union_name"].values,
                "base_flooded_km2": pd.to_numeric(sdf[wcol], errors="coerce").fillna(0.0).values,
                "valid_overlap_pct": (
                    pd.to_numeric(sdf[ov_col], errors="coerce").fillna(100.0).values
                    if ov_col
                    else [100.0] * len(sdf)
                ),
            }
        )
        context_label = f"Snapshot {target_date} ({os.path.basename(snapshot_csv)})"
    else:
        raise ValueError(f"Unsupported mode '{mode}'. Choose 'newly_mapped', 't2_peak', or 'snapshot'.")

    merged = pd.merge(
        keep,
        tp[
            [
                "union_name",
                "union_area_km2",
                "elev_mean_m",
                "elev_median_m",
                "low_lying_pct_lt5m",
                "low_lying_pct_lt7m",
                "worldpop_year",
                "worldpop_total",
                "pop_density_per_km2",
            ]
        ],
        on="union_name",
        how="inner",
    )
    if len(merged) != 4:
        raise ValueError(
            f"Expected 4 core unions after merge, got {len(merged)}: {list(merged['union_name'])}"
        )
    return merged.reset_index(drop=True), context_label


def allocate_resources_hamilton(
    scores: list[float],
    total_units: int,
    min_per_unit: int = 0,
) -> list[int]:
    """
    Fair integer allocation via the Largest Remainder (Hamilton) method.
    Guarantees sum(result) == total_units exactly.
    """
    n = len(scores)
    if n == 0 or total_units <= 0:
        return [0] * n

    base_floor = min_per_unit if total_units >= n * min_per_unit else 0
    alloc = [base_floor] * n
    remaining = total_units - base_floor * n
    if remaining <= 0:
        return alloc

    weights = [max(0.0, float(s)) for s in scores]
    w_sum = sum(weights)
    if w_sum <= 0:
        weights = [1.0] * n
        w_sum = float(n)

    exact = [remaining * (w / w_sum) for w in weights]
    floors = [int(math.floor(x)) for x in exact]
    remainders = [(exact[i] - floors[i], i) for i in range(n)]
    alloc = [alloc[i] + floors[i] for i in range(n)]

    leftover = remaining - sum(floors)
    for _, idx in sorted(remainders, key=lambda t: (-t[0], t[1]))[:leftover]:
        alloc[idx] += 1
    return alloc


def score_unions(
    base_df: pd.DataFrame,
    weights: dict[str, float] | None = None,
    water_surge_pct: float = 0.0,
    extra_rain_3d_mm: float = 0.0,
    total_boats: int = 10,
    min_boats_per_union: int = 1,
    data_health: dict[str, Any] | None = None,
    context_label: str = "Verified Baseline",
) -> dict[str, Any]:
    """
    Compute explainable 0–100 priority scores, plain-English audit narratives,
    human sign-off flags, and fair integer boat allocation.
    """
    w = normalize_weights(weights)
    df = base_df.copy()

    # What-If water expansion:
    #   - water_surge_pct adds direct percentage points of union area (e.g., +10 -> +10% of area)
    #   - extra_rain_3d_mm applies an illustrative low-lying terrain stress proxy:
    #       +1 percentage point per 25 mm surplus 3-day rain scaled by (low_lying_pct_lt5m / 100)
    is_simulated = (abs(water_surge_pct) > 1e-6) or (abs(extra_rain_3d_mm) > 1e-6)
    area = df["union_area_km2"].astype(float)
    base_pct = (df["base_flooded_km2"].astype(float) / area * 100.0).clip(0.0, 100.0)
    rain_stress_pp = (
        (extra_rain_3d_mm / 25.0) * (df["low_lying_pct_lt5m"].astype(float) / 100.0)
        if extra_rain_3d_mm > 0
        else 0.0
    )
    sim_pct = (base_pct + float(water_surge_pct) + rain_stress_pp).clip(0.0, 100.0)
    sim_flooded_km2 = area * (sim_pct / 100.0)
    exposed_pop_est = df["worldpop_total"].astype(float) * (sim_pct / 100.0)

    max_km2 = max(float(sim_flooded_km2.max()), 1e-9)
    max_exp = max(float(exposed_pop_est.max()), 1e-9)

    # Component scores (all cleanly bounded 0..100)
    s_intensity = sim_pct                                   # physical 0–100% scale
    s_footprint = (sim_flooded_km2 / max_km2) * 100.0       # relative to largest footprint
    s_exposure = (exposed_pop_est / max_exp) * 100.0        # relative to max exposed union
    s_terrain = df["low_lying_pct_lt5m"].astype(float).clip(0.0, 100.0)  # physical 0–100% scale

    c_intensity = s_intensity * w["flood_intensity"]
    c_footprint = s_footprint * w["flood_footprint"]
    c_exposure = s_exposure * w["pop_exposure"]
    c_terrain = s_terrain * w["terrain_vuln"]
    priority_score = c_intensity + c_footprint + c_exposure + c_terrain

    df["base_flooded_pct"] = base_pct.round(2)
    df["flooded_km2"] = sim_flooded_km2.round(2)
    df["flooded_pct"] = sim_pct.round(2)
    df["exposed_pop_est"] = exposed_pop_est.round(0).astype(int)
    df["score_flood_intensity"] = s_intensity.round(2)
    df["score_flood_footprint"] = s_footprint.round(2)
    df["score_pop_exposure"] = s_exposure.round(2)
    df["score_terrain_vuln"] = s_terrain.round(2)
    df["contrib_flood_intensity"] = c_intensity.round(2)
    df["contrib_flood_footprint"] = c_footprint.round(2)
    df["contrib_pop_exposure"] = c_exposure.round(2)
    df["contrib_terrain_vuln"] = c_terrain.round(2)
    df["priority_score"] = priority_score.round(2)

    df = df.sort_values("priority_score", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1

    # Boat allocation (Hamilton largest remainder)
    df["allocated_boats"] = allocate_resources_hamilton(
        df["priority_score"].tolist(),
        total_units=int(total_boats),
        min_per_unit=int(min_boats_per_union),
    )

    # Confidence & decision audit gates
    dh = data_health or load_data_health()
    global_conf = float(dh.get("confidence_score", 0.65))
    dh_mode = str(dh.get("mode", "UNKNOWN"))

    # Tie-break gap between #1 and #2
    top_gap = float(df.loc[0, "priority_score"] - df.loc[1, "priority_score"]) if len(df) >= 2 else 99.0

    tiers: list[str] = []
    drivers: list[str] = []
    signoffs: list[bool] = []
    signoff_reasons: list[str] = []
    explanations: list[str] = []

    for idx, row in df.iterrows():
        sc = float(row["priority_score"])
        if sc >= 80.0:
            tier = "CRITICAL"
        elif sc >= 65.0:
            tier = "HIGH"
        elif sc >= 40.0:
            tier = "MODERATE"
        else:
            tier = "LOW"
        tiers.append(tier)

        contribs = {
            "flood_intensity": float(row["contrib_flood_intensity"]),
            "flood_footprint": float(row["contrib_flood_footprint"]),
            "pop_exposure": float(row["contrib_pop_exposure"]),
            "terrain_vuln": float(row["contrib_terrain_vuln"]),
        }
        ordered = sorted(contribs.items(), key=lambda kv: -kv[1])
        top_key, top_val = ordered[0]
        sec_key, sec_val = ordered[1]
        drivers.append(FACTOR_LABELS[top_key])

        reasons: list[str] = []
        if tier in ("CRITICAL", "HIGH"):
            reasons.append(f"tier={tier}")
        if global_conf < 0.85 or dh_mode == "FALLBACK":
            reasons.append(f"degraded_data_conf={global_conf:.2f}")
        if float(row.get("valid_overlap_pct", 100.0)) < 90.0:
            reasons.append(f"low_sat_overlap={row['valid_overlap_pct']:.1f}%")
        if is_simulated:
            reasons.append("what_if_simulation")
        if idx in (0, 1) and top_gap < 3.0:
            reasons.append(f"close_rank_gap={top_gap:.2f}_pts")

        need_human = len(reasons) > 0
        signoffs.append(need_human)
        signoff_reasons.append("; ".join(reasons) if reasons else "Routine monitoring")

        explanations.append(
            f"Rank #{int(row['rank'])} ({sc:.1f}/100, {tier}): driven primarily by "
            f"{FACTOR_LABELS[top_key]} (+{top_val:.1f} pts) and {FACTOR_LABELS[sec_key]} (+{sec_val:.1f} pts). "
            f"Flooded: {row['flooded_km2']:.2f} km² ({row['flooded_pct']:.1f}% of union); "
            f"est. exposed pop: {int(row['exposed_pop_est']):,}; "
            f"below 5 m DEM: {row['low_lying_pct_lt5m']:.1f}%. "
            f"Human sign-off: {'REQUIRED (' + signoff_reasons[-1] + ')' if need_human else 'Not required'}."
        )

    df["priority_tier"] = tiers
    df["primary_driver"] = drivers
    df["data_confidence"] = round(global_conf, 3)
    df["requires_human_signoff"] = signoffs
    df["signoff_reasons"] = signoff_reasons
    df["explanation"] = explanations

    top_row = df.iloc[0]
    audit_summary = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "context": context_label,
        "is_simulated": is_simulated,
        "simulation_params": {
            "water_surge_pct": float(water_surge_pct),
            "extra_rain_3d_mm": float(extra_rain_3d_mm),
            "total_boats": int(total_boats),
            "min_boats_per_union": int(min_boats_per_union),
        },
        "weights_normalized": {k: round(v, 4) for k, v in w.items()},
        "data_health_mode": dh_mode,
        "data_confidence_score": round(global_conf, 3),
        "data_health_note": dh.get("note", ""),
        "top_union": str(top_row["union_name"]),
        "top_score": float(top_row["priority_score"]),
        "top_two_gap_pts": round(top_gap, 2),
        "total_flooded_km2": round(float(df["flooded_km2"].sum()), 2),
        "total_exposed_pop_est": int(df["exposed_pop_est"].sum()),
        "why_number_one": str(top_row["explanation"]),
        "caveat": (
            "Exposed population assumes uniform distribution inside each union (area-proportional proxy). "
            "What-If rain/surge sliders are scenario stress tests, not trained hydrological forecasts."
        ),
    }

    return {"summary": audit_summary, "rankings": df}


def _parse_weights_arg(raw: str | None) -> dict[str, float] | None:
    if not raw:
        return None
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("--weights must have 4 comma-separated numbers: intensity,footprint,exposure,terrain")
    return {
        "flood_intensity": parts[0],
        "flood_footprint": parts[1],
        "pop_exposure": parts[2],
        "terrain_vuln": parts[3],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FLOODLENS v2 Explainable Union Priority Engine & What-If Simulator."
    )
    parser.add_argument(
        "--mode",
        choices=("newly_mapped", "t2_peak", "snapshot"),
        default="newly_mapped",
    )
    parser.add_argument("--snapshot-date", default=None)
    parser.add_argument("--water-surge-pct", type=float, default=0.0)
    parser.add_argument("--extra-rain-3d-mm", type=float, default=0.0)
    parser.add_argument("--boats", type=int, default=10)
    parser.add_argument("--min-boats", type=int, default=1)
    parser.add_argument(
        "--weights",
        default=None,
        help="Optional 4 weights: intensity,footprint,exposure,terrain (e.g. 0.3,0.2,0.3,0.2)",
    )
    parser.add_argument("--out", default=DEFAULT_OUT_CSV)
    args = parser.parse_args()

    base_df, context = load_core_union_table(mode=args.mode, snapshot_date=args.snapshot_date)
    weights = _parse_weights_arg(args.weights)
    result = score_unions(
        base_df,
        weights=weights,
        water_surge_pct=args.water_surge_pct,
        extra_rain_3d_mm=args.extra_rain_3d_mm,
        total_boats=args.boats,
        min_boats_per_union=args.min_boats,
        context_label=context,
    )

    s = result["summary"]
    df = result["rankings"]
    df.to_csv(args.out, index=False)

    print(f"\n=== FLOODLENS v2 Explainable Priority Ranking ({s['context']}) ===")
    print(
        f"Data Health: {s['data_health_mode']} (conf={s['data_confidence_score']}) | "
        f"Simulated: {s['is_simulated']} | Weights: {s['weights_normalized']}"
    )
    print(
        f"4-Union Flooded: {s['total_flooded_km2']:.2f} km² | "
        f"Est. Exposed Pop: {s['total_exposed_pop_est']:,} | Top-2 Gap: {s['top_two_gap_pts']:.2f} pts\n"
    )
    cols = [
        "rank",
        "union_name",
        "priority_score",
        "priority_tier",
        "flooded_pct",
        "flooded_km2",
        "exposed_pop_est",
        "low_lying_pct_lt5m",
        "allocated_boats",
        "requires_human_signoff",
    ]
    print(df[cols].to_string(index=False))

    print("\n--- Why #1? (Explainable Audit) ---")
    print(s["why_number_one"])
    print("\n--- Full Union Audit Trail ---")
    for _, r in df.iterrows():
        print(f"  {r['explanation']}")
    print(f"\nSaved audit CSV to {args.out}")


if __name__ == "__main__":
    main()