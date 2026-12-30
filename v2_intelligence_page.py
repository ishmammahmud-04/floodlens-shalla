"""
FLOODLENS v2 — Intelligence Hub Page (Drop-in Page 7 for app.py)

Requires zero changes to Pages 1–6:
- Tab 1: Multi-Source Data Health & Live Outage Fallback Simulator
- Tab 2: Explainable Union Priority Score, Real Satellite Change Map (offline PNGs +
         GeoJSON boundaries + optional 72h progression radar), Data Provenance,
         What-If Simulator & Boat Allocation
- Tab 3: Cloud AI (Experimental) 24/48/72h Water-Extent Outlook, Uncertainty Band
         & ESP32 Telemetry Test
"""

from __future__ import annotations

import base64
import json
import os
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

import multi_source_fetcher as msf
import priority_engine as pe

try:
    import ml_outlook
    ML_IMPORT_OK = True
except Exception:
    ML_IMPORT_OK = False

FALLBACK_UNION_COORDS = {
    "Habibpur": (24.713595, 91.310397),
    "Bahara": (24.657899, 91.272134),
    "Atgaon": (24.748722, 91.197892),
    "Shalla": (24.613403, 91.236479),
}

TIER_COLORS = {
    "CRITICAL": "#ef4444",
    "HIGH": "#f97316",
    "MODERATE": "#eab308",
    "LOW": "#22c55e",
}

BASEMAP_OPTIONS: dict[str, tuple[str, dict[str, Any] | None]] = {
    "Satellite + Labels": ("satellite-streets", None),
    "Pure Satellite": ("satellite", None),
    "Topography (OpenTopoMap)": (
        "white-bg",
        {
            "below": "traces",
            "sourcetype": "raster",
            "source": ["https://tile.opentopomap.org/{z}/{x}/{y}.png"],
            "sourceattribution": "© OpenTopoMap (CC-BY-SA)",
            "opacity": 1.0,
        },
    ),
    "Street Map": ("open-street-map", None),
    "Dark Tactical": ("carto-darkmatter", None),
}

JRC_WATER_LAYERS: dict[str, str | None] = {
    "Off": None,
    "Water Occurrence (1984–2021)": "occurrence",
    "Seasonal vs. Permanent Water": "seasonality",
    "Water Transitions": "transitions",
    "Surface Water Change": "change",
}

LOCAL_OVERLAY_DIR = os.path.join("cache", "maps")
HIST_CSV_NAME = "FLOODLENS_Shalla_Historical_Water_Extent_2024_2026.csv"
UNION_SNAPSHOT_CSV_NAME = "FLOODLENS_Shalla_Unions_Snapshots.csv"

UNION_LABEL_DIR = {
    "Atgaon": 1,     # label above
    "Habibpur": 1,   # label above
    "Bahara": -1,    # label below
    "Shalla": -1,    # label below
}

CAMERA_PRESETS = {
    "Whole Shalla Upazila (Boundaries)": (10.9, 0.0160, 0.72),
    "Wide Haor Context": (10.1, 0.0280, 0.56),
    "Central Zoom": (12.2, 0.0065, 0.90),
}


def _load_json_safe(path: str) -> dict[str, Any] | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _png_to_data_uri(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    except Exception:
        return None


def _discover_local_overlays(bounds: dict[str, Any] | None) -> list[tuple[str, str, str]]:
    """Return list of (label, filepath, kind) for available offline PNG layers."""
    if not bounds:
        return []
    t1 = str(bounds.get("t1_date") or "2025-04-06")
    t2 = str(bounds.get("t2_date") or "2025-06-17")
    latest = str(bounds.get("latest_date") or "")
    candidates = [
        (f"Change Detection: {t1} → {t2}", f"s1_change_{t1}_to_{t2}.png", "change"),
        (f"Baseline Water (T1: {t1})", f"s1_dry_{t1}.png", "water"),
        (f"Comparison Water (T2: {t2})", f"s1_peak_{t2}.png", "water"),
    ]
    if latest:
        candidates.append((f"Latest Pass Water ({latest})", f"s1_latest_{latest}.png", "water"))
    candidates.append(("Copernicus DEM (<5 m Low-Lying)", "dem_lt5m.png", "dem"))

    available: list[tuple[str, str, str]] = []
    for label, fname, kind in candidates:
        fpath = os.path.join(LOCAL_OVERLAY_DIR, fname)
        if os.path.exists(fpath):
            available.append((label, fpath, kind))
    return available


def _load_union_boundaries_geojson() -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    adm3 = _load_json_safe(os.path.join(LOCAL_OVERLAY_DIR, "shalla_adm3.geojson"))
    unions_raw = _load_json_safe(os.path.join(LOCAL_OVERLAY_DIR, "shalla_unions.geojson"))
    unions_core = None
    if unions_raw and isinstance(unions_raw.get("features"), list):
        core_feats = [
            f for f in unions_raw["features"]
            if (f.get("properties") or {}).get("is_core", True)
        ]
        if core_feats:
            unions_core = {"type": "FeatureCollection", "features": core_feats}
    return adm3, unions_core


def _tier_from_score(score: float) -> str:
    if score >= 75.0:
        return "CRITICAL"
    if score >= 55.0:
        return "HIGH"
    if score >= 35.0:
        return "MODERATE"
    return "LOW"


def _build_progression_steps(mode: str, outlook: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Build 12-hour timeline steps (0h -> +72h) for the optional radar demo player."""
    if mode == "Demo: Illustrative Surge Wave (0h → +72h)":
        return [
            {"label": "Now (0h)", "delta_pp": 0.0, "subtitle": "Baseline Snapshot (Illustrative Demo)"},
            {"label": "+12h", "delta_pp": 6.0, "subtitle": "Illustrative Early Runoff Rising"},
            {"label": "+24h", "delta_pp": 14.0, "subtitle": "Illustrative Lowlands Expanding"},
            {"label": "+36h", "delta_pp": 23.0, "subtitle": "Illustrative Spread Accelerating"},
            {"label": "+48h", "delta_pp": 31.0, "subtitle": "Illustrative HIGH Tier (≥60% Demo Threshold)"},
            {"label": "+60h", "delta_pp": 37.0, "subtitle": "Illustrative Peak Approaching"},
            {"label": "+72h", "delta_pp": 42.0, "subtitle": "Illustrative Peak Water Extent"},
        ]

    if mode == "Live ML Outlook (0h → +72h)" and outlook and outlook.get("horizons"):
        ls = outlook.get("last_clean_satellite", {})
        horizons = outlook.get("horizons", {})
        w0 = float(ls.get("water_pct", 0.0))
        w24 = float(horizons.get("24h", {}).get("predicted_water_pct", w0))
        w48 = float(horizons.get("48h", {}).get("predicted_water_pct", w24))
        w72 = float(horizons.get("72h", {}).get("predicted_water_pct", w48))
        raw_pts = [
            ("Now (0h)", w0),
            ("+12h", (w0 + w24) / 2.0),
            ("+24h", w24),
            ("+36h", (w24 + w48) / 2.0),
            ("+48h", w48),
            ("+60h", (w48 + w72) / 2.0),
            ("+72h", w72),
        ]
        steps: list[dict[str, Any]] = []
        for lbl, w_val in raw_pts:
            tier = "HIGH" if w_val >= 60.0 else ("MODERATE" if w_val >= 25.0 else "LOW")
            steps.append(
                {
                    "label": lbl,
                    "delta_pp": round(w_val - w0, 2),
                    "subtitle": f"Experimental ML Outlook: {w_val:.1f}% Shalla Water ({tier})",
                }
            )
        return steps

    return [{"label": "Current", "delta_pp": 0.0, "subtitle": "Static View"}]


def _step_traces_payload(
    mdf: pd.DataFrame,
    delta_pp: float,
    show_plumes: bool,
    show_pins: bool,
    show_labels: bool,
    zoom_scale: float,
) -> list[go.Scattermap]:
    """Generate the 5 synchronized Scattermap traces for one timeline frame."""
    lats = mdf["lat"].tolist()
    lons = mdf["lon"].tolist()
    label_lats = mdf["label_lat"].tolist()

    outer_sizes: list[float] = []
    core_sizes: list[float] = []
    pin_sizes: list[float] = []
    halo_sizes: list[float] = []
    pin_colors: list[str] = []
    badges: list[str] = []
    labels: list[str] = []
    hovers: list[str] = []

    for _, r in mdf.iterrows():
        low_lying = float(r.get("low_lying_pct_lt5m", 50.0))
        terrain_factor = 0.75 + 0.50 * (low_lying / 100.0)
        base_pct = float(r["flooded_pct"])
        step_pct = max(0.0, min(99.5, base_pct + delta_pp * terrain_factor))

        ratio = (step_pct / base_pct) if base_pct > 0.1 else 1.0
        step_km2 = (
            float(r["flooded_km2"]) * ratio
            if base_pct > 0.1
            else float(r.get("union_area_km2", 60.0)) * (step_pct / 100.0)
        )
        step_pop = (
            int(round(float(r["exposed_pop_est"]) * ratio))
            if base_pct > 0.1
            else int(r["exposed_pop_est"])
        )

        step_score = max(
            5.0, min(100.0, float(r["priority_score"]) + delta_pp * 0.65 * terrain_factor)
        )
        step_tier = (
            _tier_from_score(step_score) if abs(delta_pp) > 0.05 else str(r["priority_tier"])
        )

        core_sz = round((14.0 + step_pct * 0.62) * zoom_scale, 1)
        outer_sz = round((26.0 + step_pct * 1.15) * zoom_scale, 1)
        pin_sz = round(max(10.0, step_score) * 0.22 + 18.0, 1)

        outer_sizes.append(outer_sz)
        core_sizes.append(core_sz)
        pin_sizes.append(pin_sz)
        halo_sizes.append(pin_sz + 6.0)
        pin_colors.append(TIER_COLORS.get(step_tier, "#0ea5e9"))
        badges.append(f"#{int(r['rank'])}")
        labels.append(f"{r['union_name']} ({int(r['allocated_boats'])} boats)")
        hovers.append(
            f"<b>#{int(r['rank'])} {r['union_name']} Union</b><br>"
            f"Priority Score: {step_score:.1f}/100 ({step_tier})<br>"
            f"Mapped Water: {step_pct:.1f}% ({step_km2:.2f} km²)<br>"
            f"Est. Potentially Exposed Pop: {step_pop:,}<br>"
            f"Allocated Boats: {int(r['allocated_boats'])}"
        )

    trace_outer = go.Scattermap(
        lat=lats if show_plumes else [],
        lon=lons if show_plumes else [],
        mode="markers",
        marker=dict(size=outer_sizes if show_plumes else [], color="#38bdf8", opacity=0.22),
        hoverinfo="skip",
        showlegend=False,
        name="Water Outer Spread",
    )
    trace_core = go.Scattermap(
        lat=lats if show_plumes else [],
        lon=lons if show_plumes else [],
        mode="markers",
        marker=dict(size=core_sizes if show_plumes else [], color="#0284c7", opacity=0.38),
        hoverinfo="skip",
        showlegend=False,
        name="Water Core Extent",
    )
    trace_halo = go.Scattermap(
        lat=lats if show_pins else [],
        lon=lons if show_pins else [],
        mode="markers",
        marker=dict(size=halo_sizes if show_pins else [], color="#ffffff", opacity=0.55),
        hoverinfo="skip",
        showlegend=False,
        name="Pin Halo",
    )
    trace_pins = go.Scattermap(
        lat=lats if show_pins else [],
        lon=lons if show_pins else [],
        mode="markers+text",
        marker=dict(
            size=pin_sizes if show_pins else [],
            color=pin_colors if show_pins else [],
            opacity=0.94,
        ),
        text=badges if show_pins else [],
        textposition="middle center",
        textfont=dict(color="#ffffff", size=11),
        hovertext=hovers if show_pins else [],
        hoverinfo="text",
        showlegend=False,
        name="Core Unions",
    )
    show_lbl = show_pins and show_labels
    trace_labels = go.Scattermap(
        lat=label_lats if show_lbl else [],
        lon=lons if show_lbl else [],
        mode="text",
        text=labels if show_lbl else [],
        textposition="middle center",
        textfont=dict(color="#ffffff", size=12),
        hoverinfo="skip",
        showlegend=False,
        name="Union Labels",
    )
    return [trace_outer, trace_core, trace_halo, trace_pins, trace_labels]


def _render_provenance_panel(
    bounds: dict[str, Any] | None, audit: dict[str, Any] | None
) -> None:
    t1 = str((bounds or {}).get("t1_date") or "2025-04-06")
    t2 = str((bounds or {}).get("t2_date") or "2025-06-17")
    upazila_change_csv = f"FLOODLENS_Shalla_Change_{t1}_to_{t2}.csv"
    union_change_csv = f"FLOODLENS_Shalla_Unions_Change_{t1}_to_{t2}.csv"

    with st.expander("Data Provenance, Granule Audit & Scientific Methodology", expanded=False):
        st.markdown(
            "**Scientific Distinction & 30 m Limitation:** Newly mapped water represents pixels classified "
            "as non-water in the earlier observation and water in the later observation, where both "
            "observations have valid data. Because OPERA DSWx-S1 has 30 m pixel spacing, satellite observations "
            "alone cannot confirm damage to individual houses, roads, or crops, nor distinguish all seasonal "
            "water expansion from damaging inundation."
        )

        change_row: dict[str, Any] | None = None
        if os.path.exists(upazila_change_csv):
            try:
                cdf = pd.read_csv(upazila_change_csv)
                if not cdf.empty:
                    change_row = cdf.iloc[0].to_dict()
            except Exception:
                change_row = None

        p1, p2 = st.columns(2)
        with p1:
            st.markdown(
                f"- **Historical CSV:** `{HIST_CSV_NAME}`\n"
                f"- **Upazila Change CSV:** `{upazila_change_csv}`\n"
                f"- **Union Change CSV:** `{union_change_csv}`\n"
                f"- **Union Snapshot CSV:** `{UNION_SNAPSHOT_CSV_NAME}`\n"
                f"- **Satellite Product:** `OPERA/DSWX/L3_V1/S1` (30 m SAR)"
            )
        with p2:
            if change_row:
                st.markdown(
                    f"- **Boundary Source:** `{change_row.get('boundary_source', 'Shalla ADM3')}`\n"
                    f"- **Processing Timestamp (UTC):** `{change_row.get('processing_timestamp_utc', 'N/A')}`\n"
                    f"- **Mosaic Policy:** `{change_row.get('mosaic_method', 'qualityMosaic_prio_v1')}`\n"
                    f"- **T1 → T2 Valid Overlap:** **{float(change_row.get('valid_overlap_pct', 0.0)):.2f}%** "
                    f"(Uncomparable/Masked: {float(change_row.get('uncomparable_masked_km2', 0.0)):.2f} km²)\n"
                    f"- **Area Check:** Newly mapped **{float(change_row.get('newly_mapped_water_km2', 0.0)):.2f} km²**, "
                    f"Persistent **{float(change_row.get('persistent_water_km2', 0.0)):.2f} km²**, "
                    f"Receding **{float(change_row.get('receding_water_km2', 0.0)):.2f} km²**"
                )
            else:
                st.caption(f"Run `python export_map_assets.py` to generate `{upazila_change_csv}`.")

        if audit:
            audit_rows = []
            for label, key in (("T1 Baseline", "t1"), ("T2 Comparison", "t2"), ("Latest Pass", "latest")):
                meta = audit.get(key) or {}
                if not meta.get("obs_date"):
                    continue
                audit_rows.append(
                    {
                        "Role": label,
                        "UTC Date": meta.get("obs_date"),
                        "Acquisition UTC": meta.get("acquisition_time_utc"),
                        "Platform": meta.get("platform"),
                        "Orbit / Pass": meta.get("orbit_pass"),
                        "Granules": meta.get("granule_count"),
                        "Compatible": meta.get("pass_compatible"),
                        "Granule ID(s)": ", ".join(meta.get("granule_ids") or []),
                    }
                )
            if audit_rows:
                st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)

        st.caption(
            "Offline raster overlays in `cache/maps/` are rendered at "
            f"~{int((bounds or {}).get('grid_scale_m', 85))} m Web Mercator grid resolution via "
            "`sampleRectangle()`, while all CSV statistics are aggregated at native 30 m scale in Earth Engine. "
            "NASA's confidence band reflects product-level confidence, not independent ground-truth validation."
        )


def _render_union_map(df: pd.DataFrame) -> None:
    st.markdown("**Geographic Satellite Map — Shalla Upazila & 4 Core Unions**")

    bounds = _load_json_safe(os.path.join(LOCAL_OVERLAY_DIR, "bounds.json"))
    audit = _load_json_safe(os.path.join(LOCAL_OVERLAY_DIR, "mosaic_audit.json"))
    adm3_geo, unions_geo = _load_union_boundaries_geojson()
    local_overlays = _discover_local_overlays(bounds)
    local_labels = ["None"] + [item[0] for item in local_overlays]
    local_lookup = {item[0]: (item[1], item[2]) for item in local_overlays}

    has_local = len(local_overlays) > 0
    default_local_idx = 1 if has_local else 0
    default_jrc_idx = 0 if has_local else 1
    default_prog_idx = 0 if has_local else 2

    c1, c2, c3, c4 = st.columns([1.3, 1.9, 1.0, 1.3])
    basemap_name = c1.selectbox(
        "Basemap",
        list(BASEMAP_OPTIONS.keys()),
        index=0,
        key="v2_map_basemap",
    )
    selected_local = c2.selectbox(
        "OPERA Satellite Layer (Offline PNG)",
        local_labels,
        index=default_local_idx,
        key="v2_map_local",
        help="Pre-generated offline satellite PNGs from cache/maps/ (zero live Earth Engine requests needed).",
    )
    water_opacity = c3.slider("Layer Opacity", 0.15, 1.0, 0.80, 0.05, key="v2_map_opacity")
    view_mode = c4.selectbox(
        "Camera View",
        list(CAMERA_PRESETS.keys()),
        index=0,
        key="v2_map_view",
    )

    r1, r2, r3, r4 = st.columns([1.7, 1.8, 0.9, 1.0])
    jrc_label = r1.selectbox(
        "Historical Water Context (EC JRC)",
        list(JRC_WATER_LAYERS.keys()),
        index=default_jrc_idx,
        key="v2_map_jrc",
        help="Landsat 1984–2021 global surface water reference — different sensor and period than OPERA DSWx-S1.",
    )
    progression_mode = r2.selectbox(
        "72h Progression Radar (Optional)",
        [
            "Off (Static Satellite View)",
            "Live ML Outlook (0h → +72h)",
            "Demo: Illustrative Surge Wave (0h → +72h)",
        ],
        index=default_prog_idx,
        key="v2_map_prog_mode",
        help="Leave Off to inspect exact pixel-level OPERA satellite overlays; switch on to animate a 0h→72h wave.",
    )
    show_boundaries = r3.checkbox("Boundaries", value=True, key="v2_map_boundaries")
    show_pins = r4.checkbox("Union Pins", value=True, key="v2_map_pins")

    t1, t2 = st.columns([1.4, 2.6])
    show_labels = t1.checkbox("Show Union Labels", value=True, key="v2_map_labels")
    show_plumes_opt = t2.checkbox(
        "Show Animated Plumes (when Radar Mode is active)",
        value=True,
        key="v2_map_plumes",
    )

    style_name, custom_base_layer = BASEMAP_OPTIONS[basemap_name]
    map_layers: list[dict[str, Any]] = []
    if custom_base_layer is not None:
        map_layers.append(custom_base_layer)

    jrc_key = JRC_WATER_LAYERS[jrc_label]
    if jrc_key:
        map_layers.append(
            {
                "below": "traces",
                "sourcetype": "raster",
                "source": [
                    f"https://storage.googleapis.com/global-surface-water/tiles2021/{jrc_key}/{{z}}/{{x}}/{{y}}.png"
                ],
                "sourceattribution": "EC JRC / Google Global Surface Water",
                "opacity": float(water_opacity),
            }
        )

    selected_kind = "none"
    if selected_local != "None" and bounds and selected_local in local_lookup:
        png_path, selected_kind = local_lookup[selected_local]
        data_uri = _png_to_data_uri(png_path)
        if data_uri:
            w, s, e, n = (
                float(bounds["west"]),
                float(bounds["south"]),
                float(bounds["east"]),
                float(bounds["north"]),
            )
            map_layers.append(
                {
                    "below": "traces",
                    "sourcetype": "image",
                    "source": data_uri,
                    "coordinates": [[w, n], [e, n], [e, s], [w, s]],
                    "opacity": float(water_opacity),
                }
            )

    if show_boundaries:
        if unions_geo:
            map_layers.append(
                {
                    "below": "traces",
                    "sourcetype": "geojson",
                    "source": unions_geo,
                    "type": "line",
                    "color": "#f8fafc",
                    "line": {"width": 1.6},
                }
            )
        if adm3_geo:
            map_layers.append(
                {
                    "below": "traces",
                    "sourcetype": "geojson",
                    "source": adm3_geo,
                    "type": "line",
                    "color": "#38bdf8",
                    "line": {"width": 2.4},
                }
            )

    # Use true Earth Engine polygon centroids from bounds.json whenever available
    centroids_raw = (bounds or {}).get("union_centroids") or {}
    coord_lookup = {
        k: (float(v[0]), float(v[1]))
        for k, v in centroids_raw.items()
        if isinstance(v, (list, tuple)) and len(v) == 2
    }
    for u_name, fb in FALLBACK_UNION_COORDS.items():
        coord_lookup.setdefault(u_name, fb)

    mdf = df.copy()
    mdf["lat"] = mdf["union_name"].map(lambda u: coord_lookup.get(u, (24.682, 91.258))[0])
    mdf["lon"] = mdf["union_name"].map(lambda u: coord_lookup.get(u, (24.682, 91.258))[1])

    zoom_lvl, label_offset_lat, zoom_scale = CAMERA_PRESETS[view_mode]
    mdf["label_lat"] = mdf.apply(
        lambda r: r["lat"] + UNION_LABEL_DIR.get(r["union_name"], 1) * label_offset_lat,
        axis=1,
    )

    if bounds:
        center_lat = (float(bounds["south"]) + float(bounds["north"])) / 2.0
        center_lon = (float(bounds["west"]) + float(bounds["east"])) / 2.0
    else:
        center_lat = float(mdf["lat"].mean())
        center_lon = float(mdf["lon"].mean())

    outlook_path = (
        ml_outlook.OUTLOOK_JSON_DEFAULT
        if ML_IMPORT_OK
        else os.path.join("cache", "ml_outlook_latest.json")
    )
    outlook = _load_json_safe(outlook_path)
    steps = _build_progression_steps(progression_mode, outlook)
    is_animated = len(steps) > 1
    show_plumes = is_animated and show_plumes_opt

    initial_traces = _step_traces_payload(
        mdf=mdf,
        delta_pp=steps[0]["delta_pp"],
        show_plumes=show_plumes,
        show_pins=show_pins,
        show_labels=show_labels,
        zoom_scale=zoom_scale,
    )

    if not show_plumes and not show_pins:
        initial_traces[0] = go.Scattermap(
            lat=[center_lat],
            lon=[center_lon],
            mode="markers",
            marker=dict(size=1, opacity=0),
            hoverinfo="skip",
            showlegend=False,
        )

    frames: list[go.Frame] = []
    slider_steps: list[dict[str, Any]] = []
    if is_animated:
        for step in steps:
            f_traces = _step_traces_payload(
                mdf=mdf,
                delta_pp=step["delta_pp"],
                show_plumes=show_plumes,
                show_pins=show_pins,
                show_labels=show_labels,
                zoom_scale=zoom_scale,
            )
            frame_title = f"Shalla Upazila — {step['label']} | {step['subtitle']}"
            frames.append(
                go.Frame(
                    name=step["label"],
                    data=f_traces,
                    traces=[0, 1, 2, 3, 4],
                    layout=go.Layout(title=dict(text=frame_title, y=0.97, yanchor="top")),
                )
            )
            slider_steps.append(
                {
                    "label": step["label"],
                    "method": "animate",
                    "args": [
                        [step["label"]],
                        {
                            "frame": {"duration": 0, "redraw": True},
                            "mode": "immediate",
                            "transition": {"duration": 0},
                        },
                    ],
                }
            )

    if is_animated:
        title_text = f"Shalla Upazila — {steps[0]['label']} | {steps[0]['subtitle']}"
    elif selected_local != "None":
        title_text = f"Shalla Upazila — {selected_local}"
    else:
        title_text = f"Shalla Upazila — {basemap_name}"

    fig_map = go.Figure(data=initial_traces, frames=frames)
    layout_kwargs: dict[str, Any] = dict(
        title=dict(text=title_text, y=0.97, yanchor="top"),
        map=dict(
            style=style_name,
            layers=map_layers,
            center=dict(lat=center_lat, lon=center_lon),
            zoom=zoom_lvl,
        ),
        height=540 if is_animated else 510,
        margin=dict(l=0, r=0, t=42, b=10),
        showlegend=False,
    )

    if is_animated:
        layout_kwargs["updatemenus"] = [
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.01,
                "y": -0.04,
                "xanchor": "left",
                "yanchor": "top",
                "pad": {"r": 8, "t": 6},
                "showactive": False,
                "bgcolor": "#0f172a",
                "bordercolor": "#334155",
                "font": {"color": "#f8fafc", "size": 12},
                "buttons": [
                    {
                        "label": "▶ Play 72h",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 850, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "⏸ Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                ],
            }
        ]
        layout_kwargs["sliders"] = [
            {
                "active": 0,
                "x": 0.24,
                "len": 0.75,
                "y": -0.02,
                "xanchor": "left",
                "yanchor": "top",
                "pad": {"t": 6, "b": 4},
                "bgcolor": "#1e293b",
                "bordercolor": "#334155",
                "font": {"color": "#cbd5e1", "size": 11},
                "currentvalue": {
                    "prefix": "Horizon: ",
                    "visible": True,
                    "xanchor": "right",
                    "font": {"color": "#38bdf8", "size": 12},
                },
                "steps": slider_steps,
            }
        ]

    fig_map.update_layout(**layout_kwargs)
    st.plotly_chart(fig_map, use_container_width=True)

    # Dynamic colour-blind-friendly legend matching the active satellite layer
    legend_lines: list[str] = []
    if selected_kind == "change":
        legend_lines.append(
            "**Change Detection Legend (colour-blind-friendly):** "
            "🔵 Blue (`#2563eb`) = Persistent mapped water | "
            "🟠 Vermilion (`#ea580c`) = Newly mapped water | "
            "🔷 Light Blue (`#67e8f9`) = Receding water | "
            "⬜ Grey (`#6b7280`) = Masked / uncomparable (never treated as dry land) | "
            "Transparent = Persistent valid non-water."
        )
    elif selected_kind == "water":
        legend_lines.append(
            "**Surface Water Legend:** "
            "🔵 Dark Blue (`#0369a1`) = Open water | "
            "🔷 Cyan (`#06b6d4`) = Inundated vegetation | "
            "⬜ Grey (`#6b7280`) = Masked / unavailable pixels | "
            "Transparent = Valid non-water."
        )
    elif selected_kind == "dem":
        legend_lines.append(
            "**Terrain Layer:** Amber (`#f59e0b`) = Copernicus GLO-30 pixels below 5 m elevation."
        )

    if show_boundaries:
        legend_lines.append(
            "**Boundaries:** Cyan outline = Shalla Upazila (ADM3); white outlines = 4 core unions (geoBoundaries ADM4). "
            "Pins placed at true polygon centroids."
        )
    if jrc_key:
        legend_lines.append(
            "**Historical Water Reference:** EC JRC Landsat global surface water (1984–2021) — "
            "contextual reference only; different sensor and observation period from OPERA DSWx-S1."
        )
    legend_lines.append(
        "**Pins:** Size scales with Priority Score; color = Priority Tier "
        "(Red CRITICAL, Orange HIGH, Yellow MODERATE, Green LOW)."
    )
    st.caption("  \n".join(legend_lines))

    _render_provenance_panel(bounds, audit)


def _render_multisource_tab() -> dict[str, Any]:
    st.subheader("Multi-Source Data Health & Graceful Fallback")
    st.caption(
        "Combines Sentinel-1 SAR (30 m), Copernicus GLO-30 DEM (30 m), WorldPop 2020 estimates (100 m), "
        "Open-Meteo grid-based rainfall proxy (mm/day), and GloFAS modeled river discharge proxy "
        "(m³/s — flow volume, not a local Shalla gauge height in metres)."
    )

    col_btn, col_note = st.columns([1.2, 2.8])
    with col_btn:
        if st.button("Refresh Live Open-Meteo Feeds", use_container_width=True):
            with st.spinner("Fetching rainfall & GloFAS river discharge..."):
                try:
                    msf.fetch_snapshot()
                    st.success("Refreshed cache/multi_source_latest.json")
                    st.rerun()
                except Exception as err:
                    st.error(f"Refresh failed: {err}")

    snap = _load_json_safe(msf.SNAPSHOT_PATH)
    if not snap:
        st.warning(
            "No cached snapshot found at `cache/multi_source_latest.json`. "
            "Click **Refresh Live Open-Meteo Feeds** or run `python multi_source_fetcher.py`."
        )
        return {
            "statuses": {},
            "normalized_weights": {},
            "confidence_score": 0.65,
            "confidence_tier": "MEDIUM",
            "mode": "UNKNOWN",
            "note": "Snapshot missing; using default caution confidence.",
        }

    base_statuses = dict(snap.get("data_health", {}).get("statuses", {}))
    with col_note:
        st.caption(
            f"Last live fetch (UTC): `{snap.get('generated_utc', 'unknown')}` | "
            f"Location proxy: `{snap.get('location', {}).get('name', 'Shalla Upazila')}`"
        )

    st.markdown("**Simulate Source Outage (Non-destructive — re-normalizes weights live)**")
    c1, c2, c3, c4 = st.columns(4)
    sim_out: set[str] = set()
    if c1.checkbox("Sentinel-1 Offline", value=False, key="v2_sim_s1"):
        sim_out.add("sentinel1")
    if c2.checkbox("Rainfall API Offline", value=False, key="v2_sim_rain"):
        sim_out.add("rainfall")
    if c3.checkbox("River Discharge Offline", value=False, key="v2_sim_dis"):
        sim_out.add("discharge")
    if c4.checkbox("DEM / WorldPop Offline", value=False, key="v2_sim_static"):
        sim_out.add("static_dem_pop")

    effective_statuses = {
        key: ("SIMULATED_OUTAGE" if key in sim_out else base_statuses.get(key, "UNAVAILABLE"))
        for key in msf.BASE_WEIGHTS
    }
    health = msf.compute_source_health(effective_statuses)

    m1, m2, m3 = st.columns(3)
    m1.metric("Pipeline Mode", health["mode"])
    m2.metric("Data Availability Score", f"{health['confidence_score']:.3f}")
    m3.metric("Availability Tier", health["confidence_tier"])
    st.caption(
        "Data Availability Score reflects source availability and freshness only — not prediction accuracy."
    )
    if health["mode"] == "FULL":
        st.success(health["note"])
    else:
        st.warning(health["note"])

    labels = {
        "sentinel1": "Sentinel-1 (OPERA DSWx-S1)",
        "rainfall": "Rainfall (Open-Meteo)",
        "discharge": "River Discharge (GloFAS m³/s)",
        "static_dem_pop": "DEM + WorldPop Static",
    }
    rows = [
        {
            "Source": labels[k],
            "Status": effective_statuses.get(k, "UNAVAILABLE"),
            "Base Weight": round(msf.BASE_WEIGHTS[k], 3),
            "Active Normalized Weight": round(health["normalized_weights"].get(k, 0.0), 3),
        }
        for k in labels
    ]
    hdf = pd.DataFrame(rows)

    left, right = st.columns([1.2, 1.0])
    with left:
        st.dataframe(hdf, use_container_width=True, hide_index=True)
    with right:
        fig_w = go.Figure(
            data=[
                go.Bar(
                    name="Base Weight",
                    x=hdf["Source"],
                    y=hdf["Base Weight"],
                    marker_color="#94a3b8",
                ),
                go.Bar(
                    name="Active Normalized",
                    x=hdf["Source"],
                    y=hdf["Active Normalized Weight"],
                    marker_color="#0ea5e9",
                ),
            ]
        )
        fig_w.update_layout(
            barmode="group",
            title=dict(text="Dynamic Weight Re-Normalization", y=0.95, yanchor="top"),
            height=320,
            margin=dict(l=20, r=20, t=78, b=70),
            yaxis=dict(range=[0, 1.05], title="Weight"),
            xaxis=dict(tickangle=-15),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_w, use_container_width=True)

    daily = snap.get("daily_table", [])
    if daily:
        ddf = pd.DataFrame(daily)
        ddf["obs_date"] = ddf["obs_date"].astype(str)
        fig_h = go.Figure()
        has_trace = False

        if "rainfall" not in sim_out and "rainfall_mm" in ddf.columns:
            rain_vals = pd.to_numeric(ddf["rainfall_mm"], errors="coerce")
            if rain_vals.notna().any():
                fig_h.add_trace(
                    go.Bar(
                        x=ddf["obs_date"],
                        y=rain_vals,
                        name="Rainfall (mm/day)",
                        marker_color="#38bdf8",
                        yaxis="y",
                    )
                )
                has_trace = True

        if "discharge" not in sim_out and "river_discharge_m3s" in ddf.columns:
            dis_vals = pd.to_numeric(ddf["river_discharge_m3s"], errors="coerce")
            if dis_vals.notna().any():
                fig_h.add_trace(
                    go.Scatter(
                        x=ddf["obs_date"],
                        y=dis_vals,
                        name="River Discharge (m³/s)",
                        mode="lines+markers",
                        line=dict(color="#1d4ed8", width=2.5),
                        yaxis="y2",
                    )
                )
                has_trace = True

        if has_trace:
            fig_h.update_layout(
                title=dict(text="Shalla Hydrometeorological Context (Past 14d + Next 72h)", y=0.95, yanchor="top"),
                height=355,
                margin=dict(l=20, r=20, t=78, b=45),
                yaxis=dict(title="Rainfall (mm/day)"),
                yaxis2=dict(title="Discharge (m³/s)", overlaying="y", side="right"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(fig_h, use_container_width=True)
        else:
            st.info("Hydrometeorological chart hidden while both Rainfall and Discharge are simulated offline.")

    return health


def _render_priority_tab(data_health: dict[str, Any]) -> None:
    st.subheader("Explainable Union Priority Score & What-If Simulator")
    st.caption(
        "Ranks Shalla's 4 core unions (248.93 km², 96.23% of area; 128,494 WorldPop 2020 estimate, 96.12% of total) "
        "using transparent factor contributions. Potentially exposed population is a spatial estimate "
        "(uniform density assumed within each union — not a verified count of affected residents)."
    )

    c_mode, c_boats, c_min = st.columns([2.2, 1.0, 0.9])
    mode_choice = c_mode.selectbox(
        "Baseline Water Dataset",
        ["newly_mapped", "t2_peak", "snapshot"],
        key="v2_pe_mode",
        format_func=lambda m: {
            "newly_mapped": "Dry-to-Monsoon Newly Mapped Water (2025-04-06 -> 2025-06-17)",
            "t2_peak": "Monsoon Peak Total Water (2025-06-17)",
            "snapshot": "Latest Single-Date Snapshot (2026-12-25)",
        }[m],
    )
    total_boats = c_boats.slider("Hypothetical Boats Available for Allocation", 2, 30, 10, key="v2_boats")
    min_boats = c_min.slider("Min Hypothetical Boats / Union", 0, 3, 1, key="v2_min_boats")

    with st.expander("What-If Scenario Sliders & Factor Weights", expanded=True):
        s1, s2 = st.columns(2)
        water_surge = s1.slider(
            "What-If Water Expansion (+ percentage points of union area)",
            -15,
            30,
            0,
            key="v2_surge",
        )
        extra_rain = s2.slider(
            "What-If Extra 3-Day Rainfall Stress (mm)",
            0,
            250,
            0,
            step=10,
            key="v2_rain",
        )

        w1, w2, w3, w4 = st.columns(4)
        w_int = w1.slider("Weight: Relative Water Expansion (%)", 0.0, 1.0, 0.30, 0.05, key="v2_w_int")
        w_fp = w2.slider("Weight: Mapped Water Footprint (km²)", 0.0, 1.0, 0.20, 0.05, key="v2_w_fp")
        w_exp = w3.slider("Weight: Pop Exposure Proxy", 0.0, 1.0, 0.30, 0.05, key="v2_w_exp")
        w_ter = w4.slider("Weight: Terrain <5 m DEM", 0.0, 1.0, 0.20, 0.05, key="v2_w_ter")

    try:
        base_df, context_label = pe.load_core_union_table(mode=mode_choice)
    except Exception as err:
        st.error(f"Could not load union tables: {err}")
        return

    res = pe.score_unions(
        base_df,
        weights={
            "flood_intensity": w_int,
            "flood_footprint": w_fp,
            "pop_exposure": w_exp,
            "terrain_vuln": w_ter,
        },
        water_surge_pct=float(water_surge),
        extra_rain_3d_mm=float(extra_rain),
        total_boats=int(total_boats),
        min_boats_per_union=int(min_boats),
        data_health=data_health,
        context_label=context_label,
    )
    summary = res["summary"]
    df = res["rankings"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Top Priority Union", f"#1 {summary['top_union']}")
    k1.caption(f"Score: **{summary['top_score']:.1f}/100**")
    k2.metric("4-Union Mapped Water", f"{summary['total_flooded_km2']:.2f} km²")
    k3.metric("Est. Exposed Pop (Proxy)", f"{summary['total_exposed_pop_est']:,}")
    k4.metric("Top-2 Score Gap", f"{summary['top_two_gap_pts']:.2f} pts")

    if summary["is_simulated"]:
        st.info("WHAT-IF SIMULATION ACTIVE — illustrative sensitivity test only, not a hydrological forecast.")
    if data_health.get("mode") == "FALLBACK":
        st.warning(
            f"Running with degraded Data Availability Score ({summary['data_confidence_score']:.3f}) "
            "from Tab 1 outage toggles — human approval required."
        )
    # --- Live ESP8266 Auto-Sync (What-If Scenario) ---
    with st.container(border=True):
        c_tog, c_url = st.columns([1.1, 1.5])
        sync_hw = c_tog.toggle(
            "Auto-sync What-If to ESP8266",
            value=False,
            key="v2_sync_esp8266",
        )
        esp_url = c_url.text_input(
            "ESP8266 URL",
            value="http://192.168.0.105:8000",
            disabled=not sync_hw,
            key="v2_esp8266_url",
            label_visibility="collapsed",
        )

        if not sync_hw:
            st.session_state["v2_last_hw_tier"] = None
        else:
            from datetime import datetime, timezone
            import uuid
            import risk_engine

            # Derive deterministic tier from the same 25% / 60% thresholds used in Tab 3
            max_flood_pct = float(df["flooded_pct"].max()) if not df.empty else float("nan")
            total_flood_km2 = float(df["flooded_km2"].sum()) if not df.empty else 0.0

            if data_health.get("mode") == "FALLBACK" or not pd.notna(max_flood_pct):
                sim_risk = "UNKNOWN"
                sim_action = "HOLD_NO_SIGNAL"
            elif max_flood_pct >= 60.0:
                sim_risk = "HIGH"
                sim_action = "PRIORITIZE_FIELD_ASSESSMENT"
            elif max_flood_pct >= 25.0:
                sim_risk = "MODERATE"
                sim_action = "INCREASE_MONITORING"
            else:
                sim_risk = "LOW"
                sim_action = "NORMAL_MONITORING"

            cov_pct = max(0.0, min(100.0, float(summary.get("data_confidence_score", 1.0)) * 100.0))
            now_utc = datetime.now(timezone.utc)

            sim_payload = {
                "system": "FLOODLENS",
                "location": f"Shalla ({summary.get('top_union', 'Core Unions')})",
                "obs_date": now_utc.strftime("%Y-%m-%d"),
                "risk_level": sim_risk,
                "water_area_km2": round(max(0.0, total_flood_km2), 2),
                "valid_coverage_pct": round(cov_pct, 2),
                "action": sim_action,
                "generated_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "message_id": f"sim-{uuid.uuid4().hex[:6]}",
            }

            if sim_risk != st.session_state.get("v2_last_hw_tier"):
                res = risk_engine.send_payload(sim_payload, base_url=esp_url, dry_run=False)
                st.session_state["v2_last_hw_tier"] = sim_risk
                if res.get("ok"):
                    st.toast(f"ESP8266 updated → {sim_risk} (peak {max_flood_pct:.1f}%)")
                else:
                    st.warning(f"ESP8266 unreachable: {res.get('response')}")

            st.caption(
                f"Peak union water: **{max_flood_pct:.1f}%** → Hardware tier: **`{sim_risk}`** "
                f"(auto-sends only when tier changes)."
            )
    st.markdown(f"**Why #1 ({summary['top_union']})?**  \n{summary['why_number_one']}")

    _render_union_map(df)

    ordered_df = df.sort_values("priority_score", ascending=True)
    fig_p = go.Figure()
    for col, label, color in (
        ("contrib_flood_intensity", "Relative Water Expansion (%)", "#0284c7"),
        ("contrib_flood_footprint", "Mapped Water Footprint (km²)", "#0d9488"),
        ("contrib_pop_exposure", "Est. Pop Exposure (Proxy)", "#ea580c"),
        ("contrib_terrain_vuln", "Low-Lying Terrain (<5 m)", "#7c3aed"),
    ):
        fig_p.add_trace(
            go.Bar(
                y=ordered_df["union_name"],
                x=ordered_df[col],
                name=label,
                orientation="h",
                marker_color=color,
            )
        )
    fig_p.update_layout(
        barmode="stack",
        title=dict(text="Explainable Priority Score Breakdown (0–100 pts)", y=0.95, yanchor="top"),
        height=345,
        margin=dict(l=20, r=20, t=78, b=45),
        xaxis=dict(range=[0, 105], title="Weighted Score Contribution"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal"),
    )
    st.plotly_chart(fig_p, use_container_width=True)

    show_cols = [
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
        "signoff_reasons",
    ]
    st.dataframe(
        df[show_cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            "rank": st.column_config.NumberColumn("#", width="small"),
            "union_name": st.column_config.TextColumn("Union"),
            "priority_score": st.column_config.NumberColumn("Score", format="%.2f"),
            "priority_tier": st.column_config.TextColumn("Tier"),
            "flooded_pct": st.column_config.NumberColumn("Water %", format="%.2f"),
            "flooded_km2": st.column_config.NumberColumn("km²", format="%.2f"),
            "exposed_pop_est": st.column_config.NumberColumn("Pop Proxy", format="%d"),
            "low_lying_pct_lt5m": st.column_config.NumberColumn("<5m %", format="%.1f"),
            "allocated_boats": st.column_config.NumberColumn("Boats", width="small"),
            "requires_human_signoff": st.column_config.CheckboxColumn("Sign-off"),
            "signoff_reasons": st.column_config.TextColumn("Reason", width="medium"),
        },
    )

    with st.expander("Full Decision Audit Trail (All 4 Core Unions)"):
        for _, r in df.iterrows():
            st.markdown(f"- **{r['union_name']}** — {r['explanation']}")
        st.caption(summary["caveat"])


def _render_cloud_ai_tab() -> None:
    st.subheader("Cloud AI (Experimental): 24h / 48h / 72h Water-Extent Outlook & Uncertainty")

    outlook_path = (
        ml_outlook.OUTLOOK_JSON_DEFAULT
        if ML_IMPORT_OK
        else os.path.join("cache", "ml_outlook_latest.json")
    )
    metrics_path = (
        ml_outlook.METRICS_PATH_DEFAULT
        if ML_IMPORT_OK
        else os.path.join("models", "ml_metrics.json")
    )

    if ML_IMPORT_OK and os.path.exists(ml_outlook.MODEL_PATH_DEFAULT):
        if st.button("Re-run 24/48/72h ML Outlook from Latest Snapshot", key="v2_rerun_ml"):
            with st.spinner("Running 200-tree ensemble across 24h / 48h / 72h horizons..."):
                try:
                    ml_outlook.predict_horizons()
                    st.success("Updated cache/ml_outlook_latest.json")
                    st.rerun()
                except Exception as err:
                    st.error(f"Outlook refresh failed: {err}")

    outlook = _load_json_safe(outlook_path)
    metrics = _load_json_safe(metrics_path)

    if not outlook:
        st.warning(
            "No cached ML outlook found at `cache/ml_outlook_latest.json`. "
            "Run `python ml_outlook.py --train --predict` first."
        )
    else:
        ls = outlook.get("last_clean_satellite", {})
        hm = outlook.get("holdout_metrics", {})
        st.caption(
            f"Model: `{outlook.get('model_version', 'unknown')}` | "
            f"Anchor Sentinel-1 pass: `{ls.get('obs_date')}` "
            f"({float(ls.get('water_pct', 0.0)):.2f}% `{ls.get('risk_level')}`)"
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("2026 Holdout MAE (RF)", f"{hm.get('ml_mae_pct_points', 'N/A')} pp")
        m1.caption(f"Persistence: {hm.get('persistence_mae_pct_points', 'N/A')} pp")

        m2.metric("2026 Holdout R² (RF)", f"{hm.get('ml_r2', 'N/A')}")
        m2.caption(f"Persistence: {hm.get('persistence_r2', 'N/A')}")

        m3.metric("Tier Accuracy (RF)", f"{hm.get('tier_accuracy_pct', 'N/A')}%")
        m3.caption(f"Persistence: {hm.get('persistence_tier_accuracy_pct', 'N/A')}%")

        m4.metric("HIGH ROC-AUC (RF)", f"{hm.get('high_flood_roc_auc', 'N/A')}")
        m4.caption(f"Persistence: {hm.get('persistence_high_flood_roc_auc', 'N/A')}")

        st.info(
            "On the 2026 holdout (n = 85) with strictly lagged (t-1 day) weather drivers, "
            "the persistence baseline outperforms the Random Forest across all 4 metrics. "
            "Accordingly, this model is retained strictly as an experimental benchmark "
            "(single model rolled forward recursively — not separately horizon-trained) "
            "and never drives ESP32 hardware alerts."
        )
        horizons = outlook.get("horizons", {})
        if horizons:
            cols = st.columns(3)
            x_dates: list[str] = []
            y_mean: list[float] = []
            y_p10: list[float] = []
            y_p90: list[float] = []
            for idx, h_key in enumerate(("24h", "48h", "72h")):
                row = horizons.get(h_key)
                if not row:
                    continue
                x_dates.append(f"+{h_key} ({row['target_date']})")
                y_mean.append(float(row["predicted_water_pct"]))
                y_p10.append(float(row["interval_p10_pct"]))
                y_p90.append(float(row["interval_p90_pct"]))
                with cols[idx]:
                    st.metric(
                        f"+{h_key} ({row['target_date']})",
                        f"{row['predicted_water_pct']:.1f}% ({row['estimated_risk_tier']})",
                    )
                    st.caption(
                        f"Ensemble spread (p10–p90): {row['interval_p10_pct']:.1f}–{row['interval_p90_pct']:.1f}% | "
                        f"P(HIGH): **{row['prob_high_flood_pct']:.1f}%** | "
                        f"Avail: **{row['confidence_score']:.3f} ({row['confidence_tier']})**"
                    )

            fig_u = go.Figure()
            fig_u.add_trace(
                go.Scatter(
                    x=x_dates + x_dates[::-1],
                    y=y_p90 + y_p10[::-1],
                    fill="toself",
                    fillcolor="rgba(14, 165, 233, 0.22)",
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    name="200-Tree Model Ensemble Spread (p10–p90)",
                )
            )
            fig_u.add_trace(
                go.Scatter(
                    x=x_dates,
                    y=y_mean,
                    mode="lines+markers",
                    line=dict(color="#0284c7", width=3),
                    name="Predicted Water % (Ensemble Mean)",
                )
            )
            fig_u.add_hline(y=60, line_dash="dash", line_color="#dc2626", annotation_text="HIGH (60%)")
            fig_u.add_hline(y=25, line_dash="dot", line_color="#ca8a04", annotation_text="MODERATE (25%)")
            y_top = max(75.0, (max(y_p90) + 10.0) if y_p90 else 75.0)
            fig_u.update_layout(
                title=dict(text="Experimental 24h / 48h / 72h Outlook (Model Ensemble Spread)", y=0.95, yanchor="top"),
                height=370,
                yaxis=dict(range=[0, y_top], title="Predicted Water % of Shalla"),
                margin=dict(l=20, r=20, t=78, b=45),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(fig_u, use_container_width=True)

        if metrics and metrics.get("feature_importances"):
            fdf = pd.DataFrame(metrics["feature_importances"][:6]).sort_values("importance", ascending=True)
            fig_f = go.Figure(
                go.Bar(
                    y=fdf["label"],
                    x=fdf["importance"],
                    orientation="h",
                    marker_color="#0f766e",
                )
            )
            fig_f.update_layout(
                title="Top Model Drivers (Random Forest Feature Importance)",
                height=265,
                margin=dict(l=20, r=20, t=45, b=35),
                xaxis=dict(title="Relative Importance"),
            )
            st.plotly_chart(fig_f, use_container_width=True)

        st.caption(outlook.get("caveat", ""))

    st.divider()
    st.markdown("**Option B Cloud AI — ESP32 Telemetry Fusion Tester (`POST /telemetry`)**")
    st.caption(
        "Connects to local `cloud_ai_server.py` (capsize limit tightens automatically from 35° to 28° "
        "when satellite risk is `HIGH`). Cloud-hosted Streamlit cannot reach `127.0.0.1`."
    )

    t1, t2, t3, t4 = st.columns([1.8, 1.0, 1.0, 1.0])
    api_base = t1.text_input("Cloud AI Server URL", value="http://127.0.0.1:8000", key="v2_api_url")
    pitch = t2.slider("MPU-6050 Pitch (°)", -60.0, 60.0, 12.0, 0.5, key="v2_pitch")
    roll = t3.slider("MPU-6050 Roll (°)", -60.0, 60.0, 4.0, 0.5, key="v2_roll")
    accel_g = t4.slider("Total Accel (g)", 0.2, 2.5, 1.0, 0.05, key="v2_accel")

    b1, b2 = st.columns([1, 1])
    if b1.button("Check Server /status", use_container_width=True, key="v2_btn_status"):
        try:
            resp = requests.get(f"{api_base.rstrip('/')}/status", timeout=5)
            st.write(f"HTTP `{resp.status_code}`")
            st.json(resp.json())
        except Exception as err:
            st.warning(f"Could not reach `{api_base}/status` ({err}).")

    if b2.button("Send Simulated ESP32 Telemetry", use_container_width=True, key="v2_btn_telem"):
        payload = {
            "device_id": "esp32-shalla-01",
            "pitch_deg": float(pitch),
            "roll_deg": float(roll),
            "accel_g": float(accel_g),
            "gyro_dps": 15.0,
        }
        try:
            resp = requests.post(f"{api_base.rstrip('/')}/telemetry", json=payload, timeout=5)
            st.write(f"HTTP `{resp.status_code}`")
            st.json(resp.json())
        except Exception as err:
            st.warning(
                f"Could not reach `{api_base}/telemetry` ({err}). "
                "Start it locally with `python -m uvicorn cloud_ai_server:app --host 0.0.0.0 --port 8000`."
            )


def render_v2_intelligence_page() -> None:
    st.title("FLOODLENS v2 — Intelligence Hub")
    st.markdown(
        "Multi-source hydrometeorological context, explainable union rescue prioritization, "
        "offline satellite change maps, What-If scenario analysis, and experimental Cloud AI outlook."
    )
    tab1, tab2, tab3 = st.tabs(
        [
            "1. Multi-Source Health & Fallback",
            "2. Explainable Priority & Change Map",
            "3. Cloud AI 24–72h ML Outlook",
        ]
    )
    with tab1:
        health = _render_multisource_tab()
    with tab2:
        _render_priority_tab(health)
    with tab3:
        _render_cloud_ai_tab()