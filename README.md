# FLOODLENS — Shalla Upazila Flood Intelligence Pipeline

Historical satellite-based surface water monitoring, union-level community exposure
analysis, and standardized IoT alert dispatch for **Shalla Upazila, Sunamganj District,
Bangladesh**.

> **Important Distinction:** FLOODLENS maps *past satellite-observed surface water extent*
> using 30 m Sentinel-1 radar imagery. It is **not** a real-time flood forecast, a water-depth
> sensor, or a certified emergency-warning system.

## Architecture (Software-First, Hardware-Ready)

1. **Satellite Data Layer (Google Earth Engine + Python)**
   - Dataset: NASA OPERA DSWx-S1 (`OPERA/DSWX/L3_V1/S1`, 30 m radar surface water)
   - `data_fetcher.py`: Fetches upazila-level passes over `Shalla_Boundary_Source` (HDX ADM3, verified geodesic area **258.68 km²**).
   - `union_fetcher.py`: Computes pixel-level change detection and single-date snapshots across `Shalla_Unions_Source` (geoBoundaries BGD ADM4 clipped to ADM3; `Sulla` normalized to `Shalla`).
   - Same-day mosaics use `qualityMosaic` priority (`open water > inundated vegetation > not water > masked`) so `CONF_Confidence` matches the exact winning pixel.
2. **Decision & Dispatch Layer (`risk_engine.py`, `auto_sync.py`)**
   - Converts satellite observations into standardized JSON payloads (`LOW`, `MODERATE`, `HIGH`, `UNKNOWN`) with quality guards blocking alerts on low-coverage or suspect monsoon variable passes.
   - Dispatches via HTTP POST to any compatible receiver (virtual mock receiver now, ESP32 DevKit V1 / ESP32-C3 + local sensors later).
3. **Interactive Dashboard (`app.py`, Streamlit + Plotly)**
   - **1. Overview** — Date selector, surface class breakdown, dataset highlights
   - **2. Historical Time Series** — 2024–2026 radar trend, pass consistency filter, sensor transition gap
   - **3. Change Detection & Confidence** — Pixel-level dry-to-monsoon change and NASA `CONF_Confidence` tiers
   - **4. Community Exposure** — Union-level intensity & footprint rankings, latest snapshots, ADM3/ADM4 reconciliation expander
   - **5. IoT Risk Dispatch** — Payload inspector, dry-run validation, HTTP POST dispatch, session log
   - **6. Methodology & Limitations** — Band definitions, risk thresholds, documented constraints

## Key Verified Results (`2025-04-06` Dry Baseline → `2025-06-17` Monsoon Peak)

- **Upazila (`258.68 km²`, clean ~12:05 UTC Sentinel-1A pair):**
  - Newly mapped water: **196.89 km²** (**76.11%** of Shalla) | Net change: **+195.34 km²**
  - Persistent non-water: **50.61 km²** | Persistent water: **9.07 km²** | Receding: **1.55 km²**
  - Confidence: **99.97%** of newly mapped water is high-confidence open water (`194.86 km²`) or confirmed inundated vegetation (`1.97 km²`). Potential inundated vegetation (`CONF_Confidence = 5`) is kept separate and excluded from water totals.
- **4 Core Unions (`248.93 km²`, `96.23%` of Shalla, `99.78%` avg. valid overlap):**

| Union | Area (km²) | Newly Mapped Water | % of Union Newly Flooded | Share of 4-Union New Water | Latest Snapshot (`2026-12-25`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Shalla** | 55.58 | 45.07 km² | **81.09%** | 23.71% | 7.96 km² (14.31%) |
| **Atgaon** | 58.85 | 46.79 km² | **79.50%** | 24.61% | 9.50 km² (16.14%) |
| **Bahara** | 58.44 | 44.50 km² | **76.16%** | 23.41% | 5.64 km² (9.65%) |
| **Habibpur** | 76.07 | **53.75 km²** | 70.66% | **28.27%** | 8.35 km² (10.98%) |

*Note: 12 perimeter slivers totaling **9.75 km²** (**3.77%**) from the ADM3–ADM4 boundary offset are excluded from union rankings and disclosed in the Page 4 reconciliation table.*

## Demonstration Risk Rules (`risk_engine.py`)

| Tier | Action | Rule |
| --- | --- | --- |
| `UNKNOWN` | `HOLD_NO_SIGNAL` | `is_usable != 1` or `valid_coverage_pct < 80%` |
| `UNKNOWN` | `VERIFY_PASS_QUALITY` | Variable pass (`~11:57` / `~23:56 UTC`) in Jun–Oct with `< 25%` water |
| `LOW` | `NORMAL_MONITORING` | `< 25%` of Shalla (`< 64.67 km²`) |
| `MODERATE` | `INCREASE_MONITORING` | `25%` to `< 60%` of Shalla (`64.67–155.20 km²`) |
| `HIGH` | `ISSUE_WARNING` | `>= 60%` of Shalla (`>= 155.21 km²`) |

## Quickstart

1. Place your GCP Earth Engine service-account key at `.secrets/gee-key.json` (git-ignored).
2. Install Python dependencies (typically `streamlit`, `pandas`, `plotly`, `earthengine-api`, `requests`).
3. Run the verification suite:
   ```powershell
   python verify_software.py