# FLOODLENS v2

**Hardware-in-the-Loop Flood Intelligence & Field-Alert Prototype for Shalla Upazila, Sunamganj**

*UFTB IRE 2026 Innovation Summit*  
Live Dashboard: [floodlensv2.streamlit.app](https://floodlensv2.streamlit.app) | Active Branch: `v2-intelligence`

---

## Overview

**FLOODLENS v2** connects historical satellite surface-water monitoring with explainable union-level priority scoring, human-in-the-loop sign-off, and physical **ESP8266** warning hardware. Built for **Shalla Upazila, Sunamganj** (4 core unions), the system turns Earth-observation water-extent records and interactive What-If stress tests into deterministic LED and buzzer alerts—usable both **remotely via a public URL** and **locally offline**.

---

## Key Features

- **7-Page Streamlit Dashboard (`app.py`):**
  1. `Overview`
  2. `Historical Time Series`
  3. `Change Detection & Confidence`
  4. `Community Exposure`
  5. `IoT Risk Dispatch`
  6. `Methodology & Limitations`
  7. `v2 Intelligence Hub` (`v2_intelligence_page.py`)
- **Historical Satellite Monitoring:** Tracks surface-water extent across **250 dates** (`FLOODLENS_Shalla_Historical_Water_Extent_2024_2026.csv`) paired with an offline **OPERA Satellite Layer (PNG)** map.
- **Explainable Multi-Factor Scoring:** Ranks the 4 core unions transparently with adjustable default weights:
  - Relative Water Expansion (%): `0.30`
  - Population Exposure Proxy: `0.30`
  - Mapped Water Footprint (km²): `0.20`
  - Terrain `<5 m DEM`: `0.20`
- **Human-in-the-Loop Governance:** Flags `CRITICAL` unions with **Human sign-off: `REQUIRED`**.
- **Interactive What-If Sliders & Event-Driven Sync:** Adjust extra water expansion (percentage points) and extra 3-day rainfall stress (mm). **Auto-sync What-If to ESP8266** sends `POST /api/risk` **only when the hardware risk tier changes** (avoiding alert spam).
- **ML Benchmark (v2.1 — Page 7, Tab 3):** Compares **Random Forest** against a **Persistence** baseline across 4 evaluation metrics *(see Results below)*.
- **Dual-Mode Connectivity:** Run purely offline over LAN (`localhost`), or trigger physical hardware from any external network via `floodlensv2.streamlit.app` + a `cloudflared` HTTPS quick tunnel.

---

## System Architecture

```text
Satellite Water Data (CSV, 250 dates) + Offline OPERA PNG + Local Forecast Cache (JSON)
                                     │
                                     ▼
                    Streamlit Dashboard (7 Pages)
                 Page 7: v2 Intelligence Hub (Scoring + What-If)
                                     │
                ┌────────────────────┴────────────────────┐
                │                                         │
      [Remote Demo Mode]                       [Local Offline Mode]
  floodlensv2.streamlit.app                    python -m streamlit run app.py
                │                                         │
  cloudflared HTTPS Quick Tunnel                Direct LAN HTTP Request
  (https://<random>.trycloudflare.com)                    │
                │                                         │
                └────────────────────┬────────────────────┘
                                     ▼
                 ESP8266 NodeMCU / Wemos D1 Mini
              HTTP Server on LAN (:8000) — NTP Synced
               ├── GET  /status     (telemetry JSON)
               └── POST /api/risk   (tier update)
                                     │
                                     ▼
         LEDs (D1 Red, D2 Green, D5 Blue) + Buzzer (D6) + Ack Button (D7)
```

---

## Hardware Setup (ESP8266)

Board: **ESP8266 (NodeMCU / Wemos D1 Mini)** *(replaces earlier ESP32 pin drafts)*

### Pinout

| ESP8266 Pin | Component | Wiring / Notes |
| --- | --- | --- |
| `D1` | Red LED | `HIGH` risk indicator |
| `D2` | Green LED | `LOW` risk indicator |
| `D5` | Blue LED | `MODERATE` risk indicator |
| `D6` | Active Buzzer | VCC/+ driven directly by `D6` (**active-HIGH**; prevents always-on buzzer) |
| `D7` | Acknowledge Button | Physical mute button for `HIGH` buzzer |

### Deterministic Alert States

| Tier | LEDs | Buzzer (`D6`) | Behavior |
| --- | --- | --- | --- |
| `LOW` | Green (`D2`) ON | OFF | Normal / low risk |
| `MODERATE` | Blue (`D5`) ON | OFF | Elevated watch |
| `HIGH` | Red (`D1`) ON | ON | Pressing `D7` mutes buzzer while Red LED stays latched ON |
| `UNKNOWN` | All OFF | OFF | Safe hold when no valid tier is set |

### Local HTTP API

Once connected to Wi-Fi and NTP-synced, the ESP8266 prints its local address on the Arduino Serial Monitor (for example, `http://192.168.0.105:8000`):

- **`GET /status`** — Returns live JSON status (e.g., `"system": "FLOODLENS_ESP8266"`, `"risk_level"`).
- **`POST /api/risk`** — Accepts risk tier updates from the Streamlit dashboard.

---

## Repository Structure

Key files tracked on the `v2-intelligence` branch *(verify exact list against your repo before publishing)*:

```text
FloodLens/
├── app.py                                              # Main Streamlit entry point
├── v2_intelligence_page.py                             # Page 7: v2 Intelligence Hub & auto-sync logic
├── cloud_ai_server.py                                  # Cloud / forecast intelligence helpers
├── esp32_server.py                                     # Local IoT bridge module (legacy filename; deployed node is ESP8266)
├── verify_software.py                                  # Automated software checks (42/42 PASS)
├── FLOODLENS_Shalla_Historical_Water_Extent_2024_2026.csv
├── floodlens_esp8266.ino                               # [Optional backup copy — REDACT Wi-Fi credentials first!]
└── cache/                                              # Auto-generated local runtime cache (keep untracked in Git)
    ├── multi_source_latest.json
    ├── discharge_forecast.json
    └── rainfall_forecast.json
```

---

## Running FLOODLENS v2

### 1. Power & Verify the ESP8266

1. Flash `floodlens_esp8266.ino` using the Arduino IDE (with your own Wi-Fi SSID and password set **locally**—do not commit real credentials).
2. Open the Serial Monitor and confirm boot output:
   - Wi-Fi connected
   - `Syncing NTP time. synced!`
   - `ESP8266 IP Address: http://<ESP8266_IP>:8000` (example: `http://192.168.0.105:8000`)
   - `HTTP server started (/status, /api/risk).`
3. Verify locally by opening `http://<ESP8266_IP>:8000/status` in a browser on the same Wi-Fi network.

### 2. Option A — Remote Public Demo (No Local Python Needed)

Use this mode when judges or teammates trigger your board from another device or Wi-Fi/mobile network:

1. Start a Cloudflare quick tunnel from a terminal on a laptop connected to the **same Wi-Fi** as the ESP8266:
   ```powershell
   cloudflared tunnel --url [http://192.168.0.105:8000](http://192.168.0.105:8000)
   ```
   *(Replace `192.168.0.105` with your board's current IP if DHCP assigns a different one. Leave this terminal open and your laptop awake.)*
2. Copy the temporary `https://<random-words>.trycloudflare.com` URL printed in the terminal.
   - To **view** live JSON externally, open `https://<random-words>.trycloudflare.com/status`.
   - To **control** the hardware, use the **base URL only** (no `/status`, no trailing slash).
3. Open **[floodlensv2.streamlit.app](https://floodlensv2.streamlit.app)** → **`7. v2 Intelligence Hub`**.
4. Toggle **Auto-sync What-If to ESP8266** **ON**, paste the base `.trycloudflare.com` URL into the URL field, and press **Enter**.
   *(Each user's browser session is independent, so every remote tester must toggle sync ON and paste the tunnel URL.)*
5. Change the scenario dropdown or What-If sliders so the `Hardware tier:` label changes (e.g., `HIGH` → `MODERATE`/`LOW` → `HIGH`). Auto-sync only sends when the tier actually changes.
6. Press **`Ctrl+C`** in the `cloudflared` terminal when finished to close the public link.

> **Important:** Quick tunnel URLs (`trycloudflare.com`) have no uptime SLA and generate a new random URL every time `cloudflared` restarts.

### 3. Option B — Local Offline Backup

Use this mode if venue internet is unavailable:

```bash
git clone <your-repo-url>
cd FloodLens
git checkout v2-intelligence
# Install your Python environment dependencies, then launch:
python -m streamlit run app.py
```

Point the dashboard's ESP8266 URL field to `http://192.168.0.105:8000` (your board's local LAN IP).

---

## Verification & Sample Results

### Automated Software Checks

- `verify_software.py`: **`42/42` PASS**

### Sample Scenario Output (`Dry-to-Monsoon Newly Mapped Water: 2025-04-06 -> 2025-06-17`, default What-If = `0`)

| Metric | Value |
| --- | --- |
| 4-Union Mapped Water | `190.11 km²` |
| Est. Exposed Population (Proxy) | `97,711` |
| Top Priority Union | `#1 Habibpur` (`85.4/100`, **`CRITICAL`**) |
| Top-2 Score Gap | `4.43 pts` |
| Habibpur Flooded Area | `53.75 km²` (`70.7%` of union) |
| Habibpur Est. Exposed Pop / `<5 m DEM` | `29,923` / `71.0%` |
| Primary Score Drivers | Est. Population Exposure (`+30.0 pts`), Relative Water Expansion (`+21.2 pts`) |
| Peak Union Water → Hardware Tier | `81.1%` → **`HIGH`** |
| Human Sign-Off | **`REQUIRED (tier=CRITICAL)`** |

### v2.1 ML Benchmark (Page 7, Tab 3 — Random Forest vs. Persistence)

| Metric | Random Forest | Persistence Baseline |
| --- | --- | --- |
| `[Metric 1]` | `[insert value]` | `[insert value]` |
| `[Metric 2]` | `[insert value]` | `[insert value]` |
| `[Metric 3]` | `[insert value]` | `[insert value]` |
| `[Metric 4]` | `[insert value]` | `[insert value]` |

### Hardware & Evidence Pack

- [ ] `verify_software.py` `42/42` screenshot
- [ ] 4 ESP8266 state photos (`LOW`, `MODERATE`, `HIGH`, `UNKNOWN`)
- [ ] 15–20 s clip showing `HIGH` Red + buzzer and `D7` mute latch
- [ ] Page 7 Tabs 1, 2, and 3 screenshots

---

## Security & Git Hygiene

- **Never commit Wi-Fi credentials:** Before copying `floodlens_esp8266.ino` into this repository, replace your real SSID and password with `"YOUR_WIFI_NAME"` and `"YOUR_WIFI_PASSWORD"`.
- **Ignore runtime cache files:** Keep `cache/` out of Git (add `cache/` to `.gitignore`) so local forecast JSON updates (`multi_source_latest.json`, `discharge_forecast.json`, `rainfall_forecast.json`) don't clutter commits.
- **Close tunnels after demos:** Stop `cloudflared` with `Ctrl+C` so no one outside your team can trigger the buzzer after testing.

---

## Limitations

- **Proxy Data & Static Terrain:** Population exposure values are estimates rather than live headcounts; `<5 m DEM` does not model drainage blockages or embankment failures.
- **Revisit & API Latency:** Satellite passes occur at multi-day intervals (latest pass in the current snapshot: `2026-12-25 23:46 UTC`), limiting detection of sub-daily flash floods; forecast JSONs rely on external API availability.
- **Prototype Connectivity & Power:** `trycloudflare.com` quick tunnels are strictly for live demos and require the host laptop to remain awake on the same LAN. The current breadboard node runs on USB power without an IP-rated enclosure or battery/solar backup.

---

## Future Work

- Weatherproof PCB enclosure with battery and solar power management
- **LoRa / GSM (SMS)** failover for off-grid alerting when Wi-Fi or broadband drops
- Authenticated **MQTT over TLS** (or persistent named tunnels) replacing quick tunnels
- Integration of real-time upstream river-gauge feeds and local disaster committee validation
- Multi-node expansion across neighboring Sunamganj/haor upazilas with Bangla voice/SMS alerts