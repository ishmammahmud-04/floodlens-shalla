"""
FLOODLENS v2 — Intelligence Hub Page (Drop-in Page 7 for app.py)

Requires zero changes to Pages 1–6:
- Tab 1: Multi-Source Data Health & Live Outage Fallback Simulator
- Tab 2: Explainable Union Priority Score, What-If Simulator & Boat Allocation
- Tab 3: Cloud AI 24/48/72h ML Flood Outlook, Uncertainty Band & ESP32 Telemetry Test
"""

from __future__ import annotations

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


def _load_json_safe(path: str) -> dict[str, Any] | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _render_multisource_tab() -> dict[str, Any]:
    st.subheader("Multi-Source Data Health & Graceful Fallback")
    st.caption(
        "Combines Sentinel-1 SAR (30 m), Copernicus GLO-30 DEM (30 m), WorldPop (100 m), "
        "Open-Meteo Rainfall (mm/day), and GloFAS modeled River Discharge (m³/s — flow volume, "
        "not physical water-level gauge height in metres)."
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
    m2.metric("Multi-Source Confidence", f"{health['confidence_score']:.3f}")
    m3.metric("Confidence Tier", health["confidence_tier"])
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
        "Ranks Shalla's 4 core unions (248.93 km², 96.23% of area; 128,494 WorldPop, 96.12% of total) "
        "using transparent factor contributions. Exposed population is an area-proportional proxy "
        "(uniform population density assumed within each union)."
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
    total_boats = c_boats.slider("Available Rescue Boats", 2, 30, 10, key="v2_boats")
    min_boats = c_min.slider("Min Boats / Union", 0, 3, 1, key="v2_min_boats")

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
        w_int = w1.slider("Weight: Flood Intensity (%)", 0.0, 1.0, 0.30, 0.05, key="v2_w_int")
        w_fp = w2.slider("Weight: Flood Footprint (km²)", 0.0, 1.0, 0.20, 0.05, key="v2_w_fp")
        w_exp = w3.slider("Weight: Pop Exposure", 0.0, 1.0, 0.30, 0.05, key="v2_w_exp")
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
    k2.metric("4-Union Flooded Area", f"{summary['total_flooded_km2']:.2f} km²")
    k3.metric("Est. Exposed Pop", f"{summary['total_exposed_pop_est']:,}")
    k4.metric("Top-2 Score Gap", f"{summary['top_two_gap_pts']:.2f} pts")

    if summary["is_simulated"]:
        st.info("WHAT-IF SIMULATION ACTIVE — illustrative sensitivity test only, not a hydrological forecast.")
    if data_health.get("mode") == "FALLBACK":
        st.warning(
            f"Running with degraded multi-source confidence ({summary['data_confidence_score']:.3f}) "
            "from Tab 1 outage toggles — human sign-off flags automatically enforced."
        )

    st.markdown(f"**Why #1 ({summary['top_union']})?**  \n{summary['why_number_one']}")

    ordered_df = df.sort_values("priority_score", ascending=True)
    fig_p = go.Figure()
    for col, label, color in (
        ("contrib_flood_intensity", "Flood Intensity (%)", "#0284c7"),
        ("contrib_flood_footprint", "Flood Footprint (km²)", "#0d9488"),
        ("contrib_pop_exposure", "Est. Pop Exposure", "#ea580c"),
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
            "flooded_pct": st.column_config.NumberColumn("Flood %", format="%.2f"),
            "flooded_km2": st.column_config.NumberColumn("km²", format="%.2f"),
            "exposed_pop_est": st.column_config.NumberColumn("Pop Est.", format="%d"),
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
    st.subheader("Cloud AI: 24h / 48h / 72h Flood Risk Outlook & Uncertainty")

    outlook_path = ml_outlook.OUTLOOK_JSON_DEFAULT if ML_IMPORT_OK else os.path.join("cache", "ml_outlook_latest.json")
    metrics_path = ml_outlook.METRICS_PATH_DEFAULT if ML_IMPORT_OK else os.path.join("models", "ml_metrics.json")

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
        m1.metric("2026 Holdout MAE (ML)", f"{hm.get('ml_mae_pct_points', 'N/A')} pp")
        m1.caption(f"vs Persistence: {hm.get('persistence_mae_pct_points', 'N/A')} pp")
        m2.metric("2026 Holdout R²", f"{hm.get('ml_r2', 'N/A')}")
        m2.caption(f"vs Persistence: {hm.get('persistence_r2', 'N/A')}")
        m3.metric("Tier Accuracy (2026)", f"{hm.get('tier_accuracy_pct', 'N/A')}%")
        m4.metric("HIGH-Flood ROC-AUC", f"{hm.get('high_flood_roc_auc', 'N/A')}")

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
                        f"p10–p90: {row['interval_p10_pct']:.1f}–{row['interval_p90_pct']:.1f}% | "
                        f"P(HIGH): **{row['prob_high_flood_pct']:.1f}%** | "
                        f"Conf: **{row['confidence_score']:.3f} ({row['confidence_tier']})**"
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
                    name="200-Tree p10–p90 Uncertainty Band",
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
                title=dict(text="24h / 48h / 72h Water Extent Outlook with Uncertainty Band", y=0.95, yanchor="top"),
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
        "interactive What-If scenario analysis, and Cloud AI 24/48/72h outlook."
    )
    tab1, tab2, tab3 = st.tabs(
        [
            "1. Multi-Source Health & Fallback",
            "2. Explainable Priority & What-If",
            "3. Cloud AI 24–72h ML Outlook",
        ]
    )
    with tab1:
        health = _render_multisource_tab()
    with tab2:
        _render_priority_tab(health)
    with tab3:
        _render_cloud_ai_tab()