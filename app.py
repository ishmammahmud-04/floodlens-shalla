import glob
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
if not os.path.exists(".secrets/gee-key.json"):
    try:
        if "gee_key_json" in st.secrets:
            os.makedirs(".secrets", exist_ok=True)
            with open(".secrets/gee-key.json", "w", encoding="utf-8") as _f:
                _f.write(st.secrets["gee_key_json"])
    except Exception:
        pass
import risk_engine
from v2_intelligence_page import render_v2_intelligence_page
st.set_page_config(
    page_title="FLOODLENS — Shalla Upazila Flood Intelligence",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

SHALLA_AREA_KM2 = 258.676932
DEFAULT_CSV = "FLOODLENS_Shalla_Historical_Water_Extent_2024_2026.csv"
DEFAULT_CHANGE_CSV = "FLOODLENS_Shalla_Change_2025-04-06_to_2025-06-17.csv"
UNION_CHANGE_PATTERN = "FLOODLENS_Shalla_Unions_Change_*.csv"
UNION_SNAPSHOT_CSV = "FLOODLENS_Shalla_Unions_Snapshots.csv"
CORE_UNIONS = ["Shalla", "Atgaon", "Bahara", "Habibpur"]


@st.cache_data
def cached_load(source) -> pd.DataFrame:
    return risk_engine.load_historical_data(source)


@st.cache_data
def cached_read_csv(path: str, mtime: float) -> pd.DataFrame:
    # Including mtime in the cache key auto-refreshes if a CSV is updated on disk.
    return pd.read_csv(path)


def format_latest_pass(dataframe: pd.DataFrame) -> str:
    latest = dataframe.iloc[-1]
    match = re.search(r"_(\d{8}T\d{6}Z)_", str(latest.get("first_granule_id", "")))
    if match:
        acq_dt = datetime.strptime(match.group(1), "%Y%m%dT%H%M%SZ").replace(
            tzinfo=timezone.utc
        )
        hours = max(0.0, (datetime.now(timezone.utc) - acq_dt).total_seconds() / 3600.0)
        age = f"{hours:.0f}h ago" if hours < 48 else f"{hours / 24:.1f} days ago"
        return f"{acq_dt.strftime('%Y-%m-%d %H:%M UTC')} ({age})"
    return f"{latest['obs_date']} UTC"


st.sidebar.title("🛰️ FLOODLENS")
st.sidebar.caption("Shalla Upazila, Sunamganj • Historical Monitoring")

page = st.sidebar.radio(
    "Navigation",
    [
        "1. Overview",
        "2. Historical Time Series",
        "3. Change Detection & Confidence",
        "4. Community Exposure",
        "5. IoT Risk Dispatch",
        "6. Methodology & Limitations",
        "7. v2 Intelligence Hub"
    ],
)

st.sidebar.divider()

if os.path.exists(DEFAULT_CSV):
    df = cached_load(DEFAULT_CSV)
    st.sidebar.success(f"Loaded `{DEFAULT_CSV}` ({len(df)} dates)")
    st.sidebar.caption(f"**Latest satellite pass:** {format_latest_pass(df)}")
    if "last_sync_msg" in st.session_state:
        st.sidebar.info(st.session_state.pop("last_sync_msg"))

    if st.sidebar.button("🛰️ Check for New Satellite Pass", width="stretch"):
        with st.sidebar.status(
            "Checking NASA OPERA DSWx-S1 via Earth Engine...", expanded=False
        ) as status:
            try:
                import data_fetcher

                res = data_fetcher.fetch_new_passes(csv_path=DEFAULT_CSV)
                if res["updated"]:
                    st.session_state["last_sync_msg"] = (
                        f"Added {res['new_rows']} new pass(es): "
                        f"{', '.join(res['dates'])}"
                    )
                    cached_load.clear()
                    st.rerun()
                else:
                    status.update(
                        label="Up to date — no new Shalla pass yet.",
                        state="complete",
                    )
            except Exception as err:
                status.update(label="Earth Engine check failed", state="error")
                st.sidebar.error(str(err))
else:
    uploaded = st.sidebar.file_uploader("Upload Shalla Historical CSV", type=["csv"])
    if uploaded is None:
        st.warning(
            f"Place `{DEFAULT_CSV}` in the same folder as `app.py`, "
            "or upload it using the sidebar."
        )
        st.stop()
    df = cached_load(uploaded)

usable_df = df[df["is_usable"] == 1].copy()
consistent_df = usable_df[usable_df["is_consistent_pass"]].copy()

st.sidebar.info(
    "**Important Distinction:** FLOODLENS is a historical satellite monitoring "
    "and impact assessment tool — **not** a flood prediction or real-time "
    "early-warning system."
)

# ============================================================================
# PAGE 1: OVERVIEW
# ============================================================================
if page == "1. Overview":
    st.title("FLOODLENS — Shalla Upazila Overview")
    geom_area = float(df["shalla_geom_area_km2"].iloc[0])
    src_area = float(df["shalla_source_area_km2"].iloc[0])
    area_diff_pct = ((geom_area - src_area) / src_area) * 100

    st.caption(
        "Pilot Study Area: Shalla Upazila, Sunamganj District, Bangladesh "
        f"(Verified Geodesic Area: {geom_area:.2f} km²) | "
        "Source: NASA OPERA DSWx-S1 (30 m Sentinel-1 Radar)"
    )

    date_options = usable_df["obs_date"].tolist()[::-1]
    selected_date = st.selectbox(
        "Select Usable Satellite Observation Date",
        options=date_options,
        index=0,
    )

    row = usable_df[usable_df["obs_date"] == selected_date].iloc[0]
    prev_row = risk_engine.find_previous_same_pass(df, row)
    if prev_row is not None:
        delta_km2 = float(row["total_water_km2"] - prev_row["total_water_km2"])
        delta_label = f"{delta_km2:+.2f} km² vs {prev_row['obs_date']} (same pass)"
    else:
        delta_label = None

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Mapped Water Area",
        f"{row['total_water_km2']:.2f} km²",
        delta=delta_label,
        delta_color="inverse",
    )
    col2.metric(
        "Share of Shalla Upazila",
        f"{row['water_pct_of_shalla']:.1f}%",
        help="Mapped water (open water + inundated vegetation) divided by Shalla geodesic area.",
    )
    masked_km2 = float(row["hand_masked_km2"] + row["layover_shadow_masked_km2"])
    col3.metric(
        "Valid Coverage",
        f"{row['valid_coverage_pct']:.2f}%",
        delta=f"Masked: {masked_km2:.2f} km²",
        delta_color="off",
    )
    col4.metric(
        "Satellite Pass & Sensor",
        f"{row['sensor']} • {row['pass_slot'].split(' ')[0]}",
        delta="Consistent pass" if row["is_consistent_pass"] else "Variable pass (use caution)",
        delta_color="normal" if row["is_consistent_pass"] else "off",
    )

    st.divider()

    left, right = st.columns([1.3, 1])
    with left:
        st.subheader(f"Surface Classification on {selected_date}")
        class_df = pd.DataFrame(
            {
                "Category": [
                    "Not Water (0)",
                    "Open Water (1)",
                    "Inundated Vegetation (3)",
                ],
                "Area (km²)": [
                    row["not_water_km2"],
                    row["open_water_km2"],
                    row["inundated_veg_km2"],
                ],
            }
        )
        fig_bar = px.bar(
            class_df,
            x="Category",
            y="Area (km²)",
            color="Category",
            color_discrete_map={
                "Not Water (0)": "#b0bec5",
                "Open Water (1)": "#0066ff",
                "Inundated Vegetation (3)": "#00bfa5",
            },
            text=class_df["Area (km²)"].map(lambda x: f"{x:.2f} km²"),
        )
        fig_bar.update_layout(
            showlegend=False,
            height=340,
            margin=dict(t=20, b=20, l=20, r=20),
            yaxis_range=[0, geom_area + 10],
        )
        st.plotly_chart(fig_bar, width="stretch")

    with right:
        st.subheader("Pilot Dataset Highlights")
        dry_low = consistent_df.loc[consistent_df["total_water_km2"].idxmin()]
        peak = usable_df.loc[usable_df["total_water_km2"].idxmax()]
        st.markdown(
            f"""
- **Observation span:** `{df['obs_date'].min()}` to `{df['obs_date'].max()}`
- **Total unique UTC dates:** `{len(df)}` (`{len(usable_df)}` usable, `{len(df) - len(usable_df)}` partial)
- **Dry-season low (consistent pass):** `{dry_low['total_water_km2']:.2f} km²` (`{dry_low['water_pct_of_shalla']:.1f}%` of Shalla, `{dry_low['obs_date']}`)
- **Monsoon peak (usable):** `{peak['total_water_km2']:.2f} km²` (`{peak['water_pct_of_shalla']:.1f}%` of Shalla, `{peak['obs_date']}`)
- **Average mapped water:** `{usable_df['total_water_km2'].mean():.2f} km²` (`{usable_df['water_pct_of_shalla'].mean():.1f}%`)
- **Boundary verification:** `{geom_area:.2f} km²` geodesic vs. `{src_area:.2f} km²` HDX attribute (`{area_diff_pct:+.2f}%`)
            """
        )
        st.caption(
            "Note: A 30 m satellite pixel classifies surface water extent — it does not "
            "independently confirm flooding of individual houses or narrow village roads."
        )

# ============================================================================
# PAGE 2: HISTORICAL TIME SERIES
# ============================================================================
elif page == "2. Historical Time Series":
    st.title("Historical Water Extent Time Series (2024–2026)")

    c1, c2, c3 = st.columns([1.2, 1.2, 1])
    with c1:
        pass_mode = st.radio(
            "Satellite Pass Filter",
            [
                "Consistent passes only (~12:05 & ~23:48 UTC)",
                "All usable passes (highlight variable-pass drops)",
            ],
        )
    with c2:
        show_components = st.checkbox(
            "Show Open Water vs. Inundated Vegetation (consistent passes)",
            value=False,
        )
    with c3:
        show_gap = st.checkbox("Highlight Jul–Sep 2026 sensor transition gap", value=True)

    fig = go.Figure()

    if show_gap:
        fig.add_vrect(
            x0="2026-07-17",
            x1="2026-09-12",
            fillcolor="rgba(144, 164, 174, 0.22)",
            line_width=0,
            annotation_text="No-data gap (S1A → S1D)",
            annotation_position="top left",
        )

    if pass_mode.startswith("Consistent"):
        fig.add_trace(
            go.Scatter(
                x=consistent_df["obs_date_dt"],
                y=consistent_df["total_water_km2"],
                mode="lines+markers",
                name="Total Mapped Water (Consistent Passes)",
                line=dict(color="#0b3c5d", width=2.5),
                marker=dict(size=5),
                fill="tozeroy",
                fillcolor="rgba(30, 136, 229, 0.14)",
                hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Total Water: %{y:.2f} km²<extra></extra>",
            )
        )
    else:
        noisy_df = usable_df[~usable_df["is_consistent_pass"]]
        fig.add_trace(
            go.Scatter(
                x=consistent_df["obs_date_dt"],
                y=consistent_df["total_water_km2"],
                mode="lines+markers",
                name="Consistent Passes (~12:05 & ~23:48 UTC)",
                line=dict(color="#0b3c5d", width=2.2),
                marker=dict(size=5),
                hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Consistent: %{y:.2f} km²<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=noisy_df["obs_date_dt"],
                y=noisy_df["total_water_km2"],
                mode="markers",
                name="Variable Passes (~11:57 & ~23:56 UTC — prone to radar drops)",
                marker=dict(color="#e53935", size=6, opacity=0.65, symbol="circle-open"),
                hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Variable Pass: %{y:.2f} km²<extra></extra>",
            )
        )

    if show_components:
        fig.add_trace(
            go.Scatter(
                x=consistent_df["obs_date_dt"],
                y=consistent_df["open_water_km2"],
                mode="lines",
                name="Open Water (Class 1, Consistent)",
                line=dict(color="#0066ff", width=1.5, dash="dot"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=consistent_df["obs_date_dt"],
                y=consistent_df["inundated_veg_km2"],
                mode="lines",
                name="Inundated Vegetation (Class 3, Consistent)",
                line=dict(color="#00bfa5", width=1.5, dash="dash"),
            )
        )

    fig.add_hline(
        y=SHALLA_AREA_KM2,
        line_dash="dash",
        line_color="#546e7a",
        annotation_text=f"Total Shalla Area: {SHALLA_AREA_KM2:.2f} km²",
        annotation_position="top right",
    )

    fig.update_layout(
        height=470,
        xaxis_title="Observation Date",
        yaxis_title="Mapped Water Area (km²)",
        yaxis_range=[0, 275],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(t=40, b=30, l=20, r=20),
    )
    st.plotly_chart(fig, width="stretch")

    st.subheader("Quick Two-Date Area Comparison (Same-Pass Recommended)")
    comp_dates = consistent_df["obs_date"].tolist()
    dc1, dc2 = st.columns(2)
    with dc1:
        default_t1 = comp_dates.index("2025-04-06") if "2025-04-06" in comp_dates else 0
        d1 = st.selectbox("Earlier Date (T1)", comp_dates, index=default_t1)
    with dc2:
        default_t2 = comp_dates.index("2025-06-17") if "2025-06-17" in comp_dates else len(comp_dates) - 1
        d2 = st.selectbox("Later Date (T2)", comp_dates, index=default_t2)

    r1 = consistent_df[consistent_df["obs_date"] == d1].iloc[0]
    r2 = consistent_df[consistent_df["obs_date"] == d2].iloc[0]
    net_diff = float(r2["total_water_km2"] - r1["total_water_km2"])

    m1, m2, m3 = st.columns(3)
    m1.metric(f"T1 ({d1})", f"{r1['total_water_km2']:.2f} km²", r1["pass_slot"].split(" ")[0])
    m2.metric(f"T2 ({d2})", f"{r2['total_water_km2']:.2f} km²", r2["pass_slot"].split(" ")[0])
    m3.metric(
        "Net Change (T2 − T1)",
        f"{net_diff:+.2f} km²",
        f"{(net_diff / SHALLA_AREA_KM2) * 100:+.1f}% of Shalla",
        delta_color="inverse",
    )

    if r1["pass_slot"] != r2["pass_slot"]:
        st.warning(
            "Selected dates use different satellite pass times. For pixel-level change "
            "detection, matching pass slots minimizes viewing-geometry differences."
        )

    with st.expander("View Raw Observation Table (including flagged partial dates)"):
        st.dataframe(
            df[
                [
                    "obs_date",
                    "sensor",
                    "pass_slot",
                    "granule_count",
                    "open_water_km2",
                    "inundated_veg_km2",
                    "total_water_km2",
                    "water_pct_of_shalla",
                    "valid_coverage_pct",
                    "is_usable",
                ]
            ],
            width="stretch",
        )

# ============================================================================
# PAGE 3: CHANGE DETECTION & CONFIDENCE (MODULE B & C)
# ============================================================================
elif page == "3. Change Detection & Confidence":
    st.title("Pixel-Level Change Detection & Confidence Assessment")

    if os.path.exists(DEFAULT_CHANGE_CSV):
        cdf = pd.read_csv(DEFAULT_CHANGE_CSV).iloc[0]
        newly_mapped = float(cdf["newly_mapped_water_km2"])
        pers_dry = float(cdf["persistent_non_water_km2"])
        pers_water = float(cdf["persistent_water_km2"])
        receding = float(cdf["receding_water_km2"])
        uncomp = float(cdf.get("uncomparable_masked_or_missing_km2", cdf.get("uncomparable_masked_km2", 0.0)))
        net_chg = float(cdf["net_water_change_km2"])
        nw_high = float(cdf["new_water_high_conf_open_km2"])
        nw_veg = float(cdf["new_water_confirmed_inund_veg_km2"])
        nw_mod = float(cdf["new_water_mod_conf_open_km2"])
        nw_edge = float(cdf["new_water_other_conf_edge_km2"])
        source_note = f"Loaded from `{DEFAULT_CHANGE_CSV}`"
    else:
        newly_mapped = 196.885955
        pers_dry = 50.610084
        pers_water = 9.072282
        receding = 1.549982
        uncomp = 0.0
        net_chg = 195.335973
        nw_high = 194.856802
        nw_veg = 1.973403
        nw_mod = 0.054122
        nw_edge = 0.001628
        source_note = (
            "Verified GEE Module B & C output (drop the change CSV into this folder to load dynamically)"
        )

    st.caption(
        f"Clean ~12:05 UTC Sentinel-1A Pair: 2025-04-06 (Dry Baseline) → 2025-06-17 (Monsoon Peak) • {source_note}"
    )

    high_plus_veg_pct = ((nw_high + nw_veg) / newly_mapped) * 100

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Newly Mapped Water", f"{newly_mapped:.2f} km²", f"{newly_mapped / SHALLA_AREA_KM2 * 100:.1f}% of Shalla")
    k2.metric("Net Water Increase", f"+{net_chg:.2f} km²", "19.4× dry-to-monsoon jump")
    k3.metric("High-Confidence Share", f"{high_plus_veg_pct:.2f}%", "High-conf open + confirmed veg")
    k4.metric("Masked / Uncomparable", f"{uncomp:.2f} km²", "99.78% valid overlap")

    st.divider()

    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Change Detection Breakdown (Shalla Upazila)")
        change_df = pd.DataFrame(
            {
                "Change Class": [
                    "Newly Mapped Water",
                    "Persistent Non-Water",
                    "Persistent Water",
                    "Receding Water",
                ],
                "Area (km²)": [newly_mapped, pers_dry, pers_water, receding],
            }
        )
        fig_chg = px.bar(
            change_df,
            x="Area (km²)",
            y="Change Class",
            orientation="h",
            color="Change Class",
            color_discrete_map={
                "Newly Mapped Water": "#00b0ff",
                "Persistent Non-Water": "#b0bec5",
                "Persistent Water": "#0b3c5d",
                "Receding Water": "#ff7043",
            },
            text=change_df["Area (km²)"].map(lambda x: f"{x:.2f} km²"),
        )
        fig_chg.update_layout(showlegend=False, height=340, margin=dict(t=15, b=15))
        st.plotly_chart(fig_chg, width="stretch")

    with col_r:
        st.subheader("Confidence Composition of Newly Mapped Water")
        conf_df = pd.DataFrame(
            {
                "NASA CONF_Confidence Tier": [
                    "High-Confidence Open Water (1, 31)",
                    "Confirmed Inundated Vegetation (35)",
                    "Moderate-Confidence Open Water (2, 32)",
                    "Edge Overlap",
                ],
                "Area (km²)": [nw_high, nw_veg, nw_mod, nw_edge],
            }
        )
        fig_conf = px.pie(
            conf_df,
            names="NASA CONF_Confidence Tier",
            values="Area (km²)",
            hole=0.48,
            color_discrete_sequence=["#0d47a1", "#00bfa5", "#42a5f5", "#90a4ae"],
        )
        fig_conf.update_layout(height=340, margin=dict(t=15, b=15))
        st.plotly_chart(fig_conf, width="stretch")

    st.info(
        "**Union-Level Breakdown Live:** Open **4. Community Exposure** in the sidebar "
        "to inspect per-union rankings across Atgaon, Bahara, Habibpur, and Shalla."
    )

# ============================================================================
# PAGE 4: COMMUNITY EXPOSURE (MODULE D — ADM4 UNION-LEVEL VIEW)
# ============================================================================
elif page == "4. Community Exposure":
    st.title("Union-Level Community Exposure")
    st.caption(
        "Shalla Upazila (ADM4) surface water impact across its 4 core unions — "
        "Shalla, Atgaon, Bahara, and Habibpur — from NASA OPERA DSWx-S1."
    )

    if "last_union_sync_msg" in st.session_state:
        st.success(st.session_state.pop("last_union_sync_msg"))

    union_change_files = sorted(glob.glob(UNION_CHANGE_PATTERN), reverse=True)
    if not union_change_files:
        st.warning(
            "No union change CSV found yet. Run `python union_fetcher.py` inside "
            "`C:\\FloodLens` to generate the union-level Sentinel-1 CSVs."
        )
        st.stop()

    sel_col, btn_col = st.columns([3, 1])
    with sel_col:
        selected_union_csv = st.selectbox(
            "Union Change-Detection File",
            options=union_change_files,
            index=0,
        )
    with btn_col:
        st.write("")
        if st.button("Reload Union CSVs", width="stretch"):
            cached_read_csv.clear()
            st.rerun()

    raw_union_df = cached_read_csv(
        selected_union_csv, os.path.getmtime(selected_union_csv)
    )
    raw_union_df["union_name"] = raw_union_df["union_name"].astype(str).str.strip()

    core_df = raw_union_df[raw_union_df["union_name"].isin(CORE_UNIONS)].copy()
    sliver_df = raw_union_df[~raw_union_df["union_name"].isin(CORE_UNIONS)].copy()

    if core_df.empty:
        st.error(
            f"`{selected_union_csv}` does not contain any of the 4 expected Shalla "
            f"unions ({', '.join(CORE_UNIONS)})."
        )
        st.stop()

    core_new_total = float(core_df["newly_mapped_water_km2"].sum())
    core_df["share_of_4_union_new_water_pct"] = (
        ((core_df["newly_mapped_water_km2"] / core_new_total) * 100.0).round(2)
        if core_new_total > 0
        else 0.0
    )
    core_df = core_df.sort_values(
        "newly_mapped_pct_of_union", ascending=False
    ).reset_index(drop=True)
    sliver_df = sliver_df.sort_values(
        "union_area_km2", ascending=False
    ).reset_index(drop=True)

    t1_date = str(core_df["t1_date"].iloc[0])
    t2_date = str(core_df["t2_date"].iloc[0])
    all_area = float(raw_union_df["union_area_km2"].sum())
    core_area = float(core_df["union_area_km2"].sum())
    sliver_area = float(sliver_df["union_area_km2"].sum())
    all_new = float(raw_union_df["newly_mapped_water_km2"].sum())
    sliver_new = float(sliver_df["newly_mapped_water_km2"].sum())
    core_t2 = float(core_df["t2_water_km2"].sum())
    avg_overlap = float(core_df["valid_overlap_pct"].mean())

    top_int_row = core_df.iloc[0]
    top_area_row = core_df.loc[core_df["newly_mapped_water_km2"].idxmax()]

    st.markdown(
        f"**Comparison window:** `{t1_date}` (dry baseline) → `{t2_date}` (monsoon peak)  |  "
        f"**Avg. valid pixel overlap (4 unions):** `{avg_overlap:.2f}%`"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Highest Relative Water Expansion",
        str(top_int_row["union_name"]),
        f"{float(top_int_row['newly_mapped_pct_of_union']):.2f}% newly mapped water",
        delta_color="inverse",
    )
    k2.metric(
        "Largest Mapped Water Footprint",
        str(top_area_row["union_name"]),
        f"{float(top_area_row['newly_mapped_water_km2']):.2f} km² newly mapped water",
        delta_color="inverse",
    )
    k3.metric(
        "4-Union Newly Mapped Water",
        f"{core_new_total:.2f} km²",
        f"{(core_new_total / core_area * 100.0):.1f}% of {core_area:.2f} km²",
        delta_color="off",
    )
    k4.metric(
        "4-Union Peak Water (T2)",
        f"{core_t2:.2f} km²",
        f"{(core_t2 / core_area * 100.0):.1f}% of 4-union area",
        delta_color="off",
    )

    st.divider()

    st.subheader("1. Flood Expansion Ranking (T1 → T2)")
    c_left, c_right = st.columns(2)
    union_order = core_df["union_name"].tolist()

    with c_left:
        st.markdown("**Intensity: % of union newly inundated**")
        fig_pct = px.bar(
            core_df,
            x="newly_mapped_pct_of_union",
            y="union_name",
            orientation="h",
            color="newly_mapped_pct_of_union",
            color_continuous_scale="Blues",
            text=core_df["newly_mapped_pct_of_union"].map(lambda x: f"{x:.2f}%"),
            labels={
                "newly_mapped_pct_of_union": "Newly Mapped Water (% of Union)",
                "union_name": "",
            },
        )
        fig_pct.update_traces(textposition="outside")
        fig_pct.update_layout(
            coloraxis_showscale=False,
            height=300,
            xaxis_range=[0, 100],
            yaxis=dict(categoryorder="array", categoryarray=union_order[::-1]),
            margin=dict(t=15, b=20, l=10, r=30),
        )
        st.plotly_chart(fig_pct, width="stretch")

    with c_right:
        st.markdown("**Total Footprint: Dry (T1) vs. Monsoon Peak (T2)**")
        compare_long = core_df[
            ["union_name", "t1_water_km2", "t2_water_km2"]
        ].melt(id_vars="union_name", var_name="Period", value_name="Water (km²)")
        compare_long["Period"] = compare_long["Period"].map(
            {
                "t1_water_km2": f"Baseline ({t1_date})",
                "t2_water_km2": f"Monsoon ({t2_date})",
            }
        )
        fig_foot = px.bar(
            compare_long,
            x="union_name",
            y="Water (km²)",
            color="Period",
            barmode="group",
            color_discrete_map={
                f"Baseline ({t1_date})": "#90caf9",
                f"Monsoon ({t2_date})": "#0d47a1",
            },
            category_orders={"union_name": union_order},
            text=compare_long["Water (km²)"].map(lambda x: f"{x:.1f}"),
            labels={"union_name": ""},
        )
        fig_foot.update_traces(textposition="outside")
        max_foot = float(compare_long["Water (km²)"].max())
        fig_foot.update_layout(
            height=300,
            yaxis_range=[0, max(10.0, max_foot * 1.18)],
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(t=35, b=20, l=10, r=10),
        )
        st.plotly_chart(fig_foot, width="stretch")

    conf_spec = [
        ("new_water_high_conf_open_km2", "High-Conf Open Water", "#0d47a1"),
        ("new_water_confirmed_inund_veg_km2", "Confirmed Inundated Veg", "#00bfa5"),
        ("new_water_mod_conf_open_km2", "Moderate-Conf Open Water", "#42a5f5"),
        ("new_water_other_conf_edge_km2", "Other / Edge Overlap", "#90a4ae"),
    ]
    if all(col in core_df.columns for col, _, _ in conf_spec):
        with st.expander("View NASA CONF_Confidence breakdown for newly mapped water"):
            conf_long = core_df[
                ["union_name"] + [c for c, _, _ in conf_spec]
            ].melt(id_vars="union_name", var_name="tier_key", value_name="Area (km²)")
            conf_long["Confidence Tier"] = conf_long["tier_key"].map(
                {k: label for k, label, _ in conf_spec}
            )
            fig_uconf = px.bar(
                conf_long,
                x="Area (km²)",
                y="union_name",
                color="Confidence Tier",
                orientation="h",
                barmode="stack",
                color_discrete_map={label: clr for _, label, clr in conf_spec},
                labels={"union_name": ""},
            )
            fig_uconf.update_layout(
                height=260,
                yaxis=dict(categoryorder="array", categoryarray=union_order[::-1]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                margin=dict(t=35, b=20, l=10, r=10),
            )
            st.plotly_chart(fig_uconf, width="stretch")

    table_cols = [
        c
        for c in [
            "union_name",
            "union_area_km2",
            "t1_water_km2",
            "t2_water_km2",
            "t2_water_pct",
            "newly_mapped_water_km2",
            "newly_mapped_pct_of_union",
            "share_of_4_union_new_water_pct",
            "valid_overlap_pct",
        ]
        if c in core_df.columns
    ]
    disp_change_df = core_df[table_cols].rename(
        columns={
            "union_name": "Union",
            "union_area_km2": "Area (km²)",
            "t1_water_km2": f"T1 Water ({t1_date}, km²)",
            "t2_water_km2": f"T2 Water ({t2_date}, km²)",
            "t2_water_pct": "T2 Water (%)",
            "newly_mapped_water_km2": "Newly Mapped (km²)",
            "newly_mapped_pct_of_union": "newly mapped water (%)",
            "share_of_4_union_new_water_pct": "Share of 4-Union New Water (%)",
            "valid_overlap_pct": "Valid Overlap (%)",
        }
    )
    st.dataframe(disp_change_df, width="stretch", hide_index=True)

    st.download_button(
        label="Download 4-Union Change Summary (CSV)",
        data=disp_change_df.to_csv(index=False).encode("utf-8"),
        file_name=f"FLOODLENS_Shalla_4Unions_{t1_date}_to_{t2_date}.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("2. Latest Union Water Snapshots")

    if not os.path.exists(UNION_SNAPSHOT_CSV):
        st.info(
            f"No snapshot file found at `{UNION_SNAPSHOT_CSV}`. "
            "Run `python union_fetcher.py` to generate it."
        )
    else:
        raw_snap_df = cached_read_csv(
            UNION_SNAPSHOT_CSV, os.path.getmtime(UNION_SNAPSHOT_CSV)
        )
        raw_snap_df["union_name"] = raw_snap_df["union_name"].astype(str).str.strip()
        snap_core = raw_snap_df[raw_snap_df["union_name"].isin(CORE_UNIONS)].copy()

        if snap_core.empty:
            st.warning("Snapshot CSV contains no matching Shalla union records.")
        else:
            snap_dates = sorted(
                snap_core["obs_date"].astype(str).unique(), reverse=True
            )
            chosen_snap_date = st.selectbox(
                "Snapshot Observation Date (UTC)",
                options=snap_dates,
                index=0,
            )
            day_df = (
                snap_core[snap_core["obs_date"].astype(str) == chosen_snap_date]
                .sort_values("water_pct_of_union", ascending=False)
                .reset_index(drop=True)
            )
            day_water = float(day_df["total_water_km2"].sum())
            day_area = float(day_df["union_area_km2"].sum())
            day_pct = (day_water / day_area * 100.0) if day_area > 0 else 0.0

            s1, s2, s3 = st.columns(3)
            s1.metric("Snapshot Date (UTC)", chosen_snap_date)
            s2.metric("4-Union Water Extent", f"{day_water:.2f} km²")
            s3.metric("4-Union % Under Water", f"{day_pct:.1f}%")

            snap_order = day_df["union_name"].tolist()
            fig_snap = px.bar(
                day_df,
                x="water_pct_of_union",
                y="union_name",
                orientation="h",
                color="water_pct_of_union",
                color_continuous_scale="Teal",
                text=day_df["water_pct_of_union"].map(lambda x: f"{x:.2f}%"),
                labels={
                    "water_pct_of_union": "Surface Water (% of Union)",
                    "union_name": "",
                },
            )
            fig_snap.update_traces(textposition="outside")
            max_snap_pct = float(day_df["water_pct_of_union"].max())
            fig_snap.update_layout(
                coloraxis_showscale=False,
                height=260,
                xaxis_range=[0, max(25.0, max_snap_pct * 1.22)],
                yaxis=dict(categoryorder="array", categoryarray=snap_order[::-1]),
                margin=dict(t=15, b=20, l=10, r=30),
            )
            st.plotly_chart(fig_snap, width="stretch")

            snap_cols = [
                c
                for c in [
                    "union_name",
                    "union_area_km2",
                    "open_water_km2",
                    "inundated_veg_km2",
                    "total_water_km2",
                    "water_pct_of_union",
                    "valid_coverage_pct",
                ]
                if c in day_df.columns
            ]
            st.dataframe(
                day_df[snap_cols].rename(
                    columns={
                        "union_name": "Union",
                        "union_area_km2": "Area (km²)",
                        "open_water_km2": "Open Water (km²)",
                        "inundated_veg_km2": "Inundated Veg (km²)",
                        "total_water_km2": "Total Water (km²)",
                        "water_pct_of_union": "Water (%)",
                        "valid_coverage_pct": "Valid Coverage (%)",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

            if os.path.exists("union_fetcher.py"):
                if st.button("🛰️ Refresh Union Snapshot for Latest Pass"):
                    with st.spinner("Querying Earth Engine via union_fetcher.py..."):
                        res = subprocess.run(
                            [
                                sys.executable,
                                "union_fetcher.py",
                                "--snapshot-date",
                                "latest",
                            ],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                    if res.returncode == 0:
                        cached_read_csv.clear()
                        st.session_state["last_union_sync_msg"] = (
                            "Union snapshot refreshed from Earth Engine."
                        )
                        st.rerun()
                    else:
                        st.error("Union snapshot refresh failed.")
                        if res.stderr:
                            st.code(res.stderr[-1200:])

    with st.expander(
        f"Methodology & Boundary Reconciliation ({len(sliver_df)} border slivers excluded)"
    ):
        core_area_pct = (core_area / all_area * 100.0) if all_area > 0 else 0.0
        sliver_area_pct = (sliver_area / all_area * 100.0) if all_area > 0 else 0.0
        core_new_pct = (core_new_total / all_new * 100.0) if all_new > 0 else 0.0
        sliver_new_pct = (sliver_new / all_new * 100.0) if all_new > 0 else 0.0

        st.markdown(
            f"""
Union boundaries come from **geoBoundaries BGD ADM4** clipped to the official
**HDX COD-AB ADM3** Shalla Upazila polygon (`{SHALLA_AREA_KM2:.2f} km²`). Because
the two source layers differ slightly along the outer perimeter, the clip produced
**{len(raw_union_df)} polygons**: Shalla's **4 core unions** plus **{len(sliver_df)}
tiny edge slivers** from neighboring unions.

- **4 Core Unions:** `{core_area:.2f} km²` (**{core_area_pct:.2f}%** of Shalla) | `{core_new_total:.2f} km²` newly mapped (**{core_new_pct:.2f}%** of total new water)
- **{len(sliver_df)} Border Slivers (excluded from ranking):** `{sliver_area:.2f} km²` (**{sliver_area_pct:.2f}%** of Shalla) | `{sliver_new:.2f} km²` newly mapped (**{sliver_new_pct:.2f}%**)
- **Combined Total:** `{all_area:.2f} km²` | `{all_new:.2f} km²` newly mapped — reconciles with the upazila-level asset.
- **Name Normalization:** geoBoundaries label `Sulla` is mapped to `Shalla`.
            """
        )
        if not sliver_df.empty:
            sl_cols = [
                c
                for c in [
                    "union_name",
                    "union_area_km2",
                    "newly_mapped_water_km2",
                    "newly_mapped_pct_of_union",
                ]
                if c in sliver_df.columns
            ]
            st.dataframe(
                sliver_df[sl_cols].rename(
                    columns={
                        "union_name": "Neighboring Fragment",
                        "union_area_km2": "Sliver Area (km²)",
                        "newly_mapped_water_km2": "Newly Mapped (km²)",
                        "newly_mapped_pct_of_union": "newly mapped water (%)",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

# ============================================================================
# PAGE 5: IOT RISK DISPATCH (SOFTWARE SIMULATION & FUTURE ESP32 BRIDGE)
# ============================================================================
elif page == "5. IoT Risk Dispatch":
    st.title("IoT Risk Dispatch & Payload Inspector")
    st.caption(
        "Layer 2 → Layer 3 Bridge • Generates standardized JSON payloads from real "
        "Shalla satellite observations for the virtual receiver now and ESP32-C3 later."
    )

    st.warning(
        "**Demonstration Mode:** Risk tiers below use documented historical area "
        "thresholds (`<25%` LOW, `25–<60%` MODERATE, `>=60%` HIGH) — they are "
        "**not** validated flood forecasts or real emergency alerts."
    )

    if "dispatch_log" not in st.session_state:
        st.session_state.dispatch_log = []

    col_cfg, col_pick = st.columns([1.2, 1])
    with col_cfg:
        target_url = st.text_input(
            "Receiver Base URL (mock server now, ESP32 IP later)",
            value="http://127.0.0.1:8000",
        )
        dry_run = st.checkbox(
            "Dry-run only (validate locally without sending HTTP POST)",
            value=True,
        )
        if st.button("Check Receiver /status"):
            ok, msg = risk_engine.check_receiver_status(target_url)
            if ok:
                st.success(f"Receiver online — {msg}")
            else:
                st.error(f"Receiver unreachable — {msg}")

    with col_pick:
        all_dates = df["obs_date"].tolist()[::-1]
        default_idx = all_dates.index("2025-06-17") if "2025-06-17" in all_dates else 0
        sel_date = st.selectbox(
            "Select Observation Date (includes flagged dates to test safety guards)",
            options=all_dates,
            index=default_idx,
        )
        st.caption(
            "Quick test dates — LOW: `2025-04-06` | MODERATE: `2024-11-13` | "
            "HIGH: `2025-06-17` | UNKNOWN: `2025-08-18`, `2026-12-16`"
        )

    sel_row = df[df["obs_date"] == sel_date].iloc[0]
    prev_row = risk_engine.find_previous_same_pass(df, sel_row)
    payload = risk_engine.evaluate_observation(sel_row, prev_row)

    tier_outputs = {
        "LOW": "🟢 GREEN LED ON • BUZZER OFF",
        "MODERATE": "🟡 YELLOW LED ON • BUZZER OFF",
        "HIGH": "🔴 RED LED ON • BUZZER ON",
        "UNKNOWN": "⚪ ALL OFF (SAFE HOLD — NO FALSE ALERT)",
    }

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Risk Tier (Demo)", payload["risk_level"])
    m2.metric("Action", payload["action"])
    m3.metric(
        "Mapped Water",
        f"{payload['water_area_km2']:.2f} km²",
        f"{payload['water_pct_of_shalla']:.1f}% of Shalla",
    )
    m4.metric("Valid Coverage", f"{payload['valid_coverage_pct']:.2f}%")

    st.info(
        f"**Simulated Hardware Output:** {tier_outputs[payload['risk_level']]}  \n"
        f"**Rule note:** {payload['reason']}"
    )

    st.subheader("Generated Standardized JSON Payload")
    st.code(json.dumps(payload, indent=2), language="json")

    if st.button("Dispatch Payload", type="primary"):
        result = risk_engine.send_payload(payload, base_url=target_url, dry_run=dry_run)
        st.session_state.dispatch_log.insert(
            0,
            {
                "obs_date": payload["obs_date"],
                "risk_level": payload["risk_level"],
                "water_area_km2": payload["water_area_km2"],
                "mode": result["mode"],
                "ok": result["ok"],
                "response": result["response"],
            },
        )
        if result["ok"]:
            st.success(f"[{result['mode']}] {result['response']}")
        else:
            st.error(f"[{result['mode']}] {result['response']}")

    if st.session_state.dispatch_log:
        st.subheader("Session Dispatch Log")
        st.dataframe(pd.DataFrame(st.session_state.dispatch_log), width="stretch")

elif page == "6. Methodology & Limitations":
    st.title("Methodology, Confidence Legend & Scientific Limitations")

    st.subheader("Verified NASA OPERA DSWx-S1 `CONF_Confidence` Interpretation")
    st.markdown(
        """
- **Codes `1` & `31`:** High-confidence open water (outside / inside NASA's input wetland mask).
- **Codes `2` & `32`:** Moderate-confidence open water.
- **Code `35`:** Confirmed inundated vegetation (overlapping NASA's wetland mask).
- **Code `5` (Kept Separate — NOT Counted as Water):** *Potential inundated vegetation* outside NASA's wetland mask. FLOODLENS intentionally excludes this from mapped water totals to avoid overestimating flooding over wet vegetation or paddy fields.
- **Codes `250` & `251`:** HAND masked and Layover/shadow masked — tracked explicitly and never treated as dry land.
        """
    )

    st.subheader("Demonstration IoT Risk Rules (`risk_engine.py`)")
    st.markdown(
        """
| Risk Tier | Action | Rule |
|---|---|---|
| `UNKNOWN` | `HOLD_NO_SIGNAL` | `is_usable != 1` or `valid_coverage_pct < 80%` |
| `UNKNOWN` | `VERIFY_PASS_QUALITY` | Variable pass (`~11:57` / `~23:56 UTC`) in Jun–Oct with `< 25%` water |
| `LOW` | `NORMAL_MONITORING` | `< 25%` of Shalla (`< 64.67 km²`) |
| `MODERATE` | `INCREASE_MONITORING` | `25%` to `< 60%` of Shalla (`64.67–155.20 km²`) |
| `HIGH` | `PRIORITIZE_FIELD_ASSESSMENT` | `>= 60%` of Shalla (`>= 155.21 km²`) |
        """
    )

    st.subheader("Core Scientific & Presentation Limitations")
    st.markdown(
        """
1. **Monitoring vs. experimental ML outlook:** Pages 1–6 map historical satellite-observed water extent. Page 7 (`v2 Intelligence Hub`) adds an experimental 24h/48h/72h Random Forest outlook (`floodlens-rf-v2.0`) with p10–p90 uncertainty bands, not a certified operational flood-warning or hydrological forecast.
2. **30-metre spatial resolution:** Individual houses, narrow village roads, and small drainage channels cannot be confirmed as flooded from 30 m radar pixels alone.
3. **Viewing-geometry sensitivity:** Sentinel-1 passes at `~11:57 UTC` and `~23:56 UTC` exhibit occasional monsoon under-detection (e.g., `2025-08-18`), so same-pass comparisons (`~12:05` or `~23:48 UTC`) are used for change detection.
4. **Non-continuous observations:** Observations occur every few days rather than continuously, with a documented sensor-transition gap between `2026-07-16` and `2026-09-13` (Sentinel-1A → Sentinel-1D).
5. **Boundary accuracy:** All Shalla calculations use the verified HDX ADM3 polygon (`258.68 km²` geodesic area), superseding the earlier temporary test rectangle (`314.74 km²`).
6. **ADM4 union boundary alignment:** Union rankings filter geoBoundaries BGD ADM4 (clipped to HDX ADM3) to Shalla's 4 core unions (`248.93 km²`, `96.23%` of area; `Sulla` normalized to `Shalla`) and exclude 12 tiny perimeter slivers (`9.75 km²`, `3.77%`), documented in the reconciliation expander on Page 4.
7. **Modeled river discharge, not gauge height:** GloFAS discharge data on Page 7 represents modeled flow volume (`m³/s`), not physical river-stage height in metres.
8. **Exposed population proxy:** Union-level exposed population estimates assume uniform WorldPop (`100 m`) density within each union (area-proportional scaling).
9. **Local Cloud AI backend:** The ESP32 telemetry fusion tester in Page 7 calls a local FastAPI server (`cloud_ai_server.py` at `127.0.0.1:8000`) and is unavailable from cloud-hosted Streamlit deployments.
        """
    )

elif page == "7. v2 Intelligence Hub":
    render_v2_intelligence_page()