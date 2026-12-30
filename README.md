# FLOODLENS v2

**Hardware-in-the-Loop Flood Intelligence & Field-Alert Prototype for Shalla Upazila, Sunamganj**

*UFTB IRE 2026 Innovation Summit*  
Live Dashboard: [floodlensv2.streamlit.app](https://floodlensv2.streamlit.app) | Repository: [ishmammahmud-04/floodlens-shalla](https://github.com/ishmammahmud-04/floodlens-shalla) | Active Branch: `v2-intelligence`

---

## Overview

**FLOODLENS v2** connects historical satellite surface-water monitoring with explainable union-level priority scoring, human-in-the-loop sign-off, and physical **ESP8266** warning hardware. Built for **Shalla Upazila, Sunamganj** (4 core unions), the system turns Earth-observation water-extent records and interactive What-If stress tests into deterministic LED and buzzer alerts — usable both **remotely via a public URL** and **locally offline**.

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
- **Interactive What-If Sliders & Event-Driven Sync:** Adjust extra water expansion (percentage points) and extra 3-day rainfall stress (mm). **Auto-sync What-If to ESP8266** sends `POST /api/risk` **only when the hardware risk tier changes** (preventing network spam and repeated buzzer triggers).
- **ML Benchmark (v2.1 — Page 7, Tab 3):** Compares **Random Forest** against a **Persistence** baseline across 4 evaluation metrics *(see Results below)*.
- **Dual-Mode Hardware Control:** Run purely offline over local Wi-Fi (`localhost`), or trigger physical hardware from any external network via `floodlensv2.streamlit.app` + a **Cloudflare Quick Tunnel** (`cloudflared`).

---

## System Architecture

```text
Satellite Water Data (CSV, 250 dates) + Offline OPERA PNG + Local Forecast Cache (JSON)
                                        │
                                        ▼
                      Streamlit Dashboard (7 Pages)
                 Page 7: v2 Intelligence Hub (Scoring + What-If)
               (Auto-sync triggers ONLY when hardware tier changes)
                                        │
                 ┌──────────────────────┴──────────────────────┐
                 │                                             │
       [Remote Demo Mode]                            [Local Offline Mode]
   floodlensv2.streamlit.app                       python -m streamlit run app.py
                 │                                             │
     HTTPS POST /api/risk                            Direct LAN HTTP POST
   (https://<random>.trycloudflare.com)            ([http://192.168.0.105:8000](http://192.168.0.105:8000))
                 │                                             │
                 ▼                                             │
      Cloudflare Edge (TLS + Routing)                          │
                 │                                             │
   Outbound Encrypted QUIC Tunnel                              │
   (No router port-forwarding needed)                          │
                 │                                             │
                 ▼                                             │
     Host Laptop (cloudflared CLI)                             │
     Forwards to [http://192.168.0.105:8000](http://192.168.0.105:8000)                     │
                 │                                             │
                 └──────────────────────┬──────────────────────┘
                                        ▼
                  ESP8266 NodeMCU / Wemos D1 Mini (:8000)
                   Wi-Fi LAN  •  NTP Synced  •  HTTP Server
                    ├── GET  /status     (telemetry JSON)
                    └── POST /api/risk   (tier update)
                                        │
                                        ▼
          LEDs (D1 Red, D2 Green, D5 Blue) + Buzzer (D6) + Ack Button (D7)
```

---

## How the ESP8266 Firmware & Hardware Work

The physical alert node runs `esp8266.ino` (392 lines, committed on `v2-intelligence` at `a7b2d15`) on an **ESP8266 (NodeMCU / Wemos D1 Mini)** *(replacing earlier ESP32 pin drafts)* acting as a lightweight local HTTP server on port `8000`. It has **no direct outbound connection to Streamlit Cloud**; it listens on the local Wi-Fi network and updates its GPIO outputs deterministically whenever a valid risk command arrives or the physical button is pressed.

### 1. Boot Sequence & Runtime Loop

On power-up or reset, the firmware executes four startup stages (visible in the Arduino Serial Monitor):

1. **GPIO Initialization:** Configures LED outputs (`D1`, `D2`, `D5`), buzzer drive (`D6`), and acknowledge input (`D7`).
2. **Wi-Fi Connection:** Connects to the configured local Wi-Fi network (real credentials are applied locally only; the committed `esp8266.ino` uses `"demo"` for both SSID and password) and obtains a LAN IP via DHCP (e.g., `192.168.0.105`).
3. **NTP Time Sync:** Synchronizes internal clock via NTP (`Syncing NTP time. synced!`) so status outputs and event logging share accurate UTC timestamps.
4. **HTTP Server Startup:** Starts the web server on port `8000` (`HTTP server started (/status, /api/risk).`) and prints its reachable local base URL (`http://192.168.0.105:8000`).

### 2. Local HTTP Endpoints

| Method & Path | Purpose | Behavior |
| --- | --- | --- |
| `GET /status` | Live telemetry / health check | Returns current JSON state (including `"system": "FLOODLENS_ESP8266"` and current `"risk_level"`). Safe for read-only browser checks. |
| `POST /api/risk` | Tier update command | Called by Streamlit when the hardware tier changes. Updates the active risk state and drives LEDs and buzzer accordingly. |

### 3. Pin Mapping & Hardware Design

| ESP8266 Pin | Component | Wiring / Drive Logic |
| --- | --- | --- |
| `D1` | Red LED | Active indicator for `HIGH` tier |
| `D2` | Green LED | Active indicator for `LOW` tier |
| `D5` | Blue LED | Active indicator for `MODERATE` tier |
| `D6` | Active Buzzer | **VCC/+ wired directly to `D6` (active-HIGH drive)** |
| `D7` | Acknowledge Button | Physical local mute button during `HIGH` alerts |

> **Hardware Fix — Buzzer "Always-On" Resolution:** Earlier breadboard wiring triggered the buzzer continuously at idle. Wiring the active buzzer's **VCC/+ terminal directly to `D6`** and driving it **active-HIGH** ensures `D6 = LOW` silences the buzzer cleanly across `LOW`, `MODERATE`, and `UNKNOWN`, and `D6 = HIGH` sounds it only during an unacknowledged `HIGH` alert.

### 4. Deterministic Alert State Machine & Acknowledge Latch

| Tier | Green (`D2`) | Blue (`D5`) | Red (`D1`) | Buzzer (`D6`) | Notes |
| --- | :---: | :---: | :---: | :---: | --- |
| `LOW` | ON | OFF | OFF | OFF | Baseline / safe condition |
| `MODERATE` | OFF | ON | OFF | OFF | Elevated watch condition |
| `HIGH` | OFF | OFF | ON | ON | Active alarm; pressing **`D7`** mutes buzzer while **Red LED stays latched ON** |
| `UNKNOWN` | OFF | OFF | OFF | OFF | Safe hold when no valid tier is received |

- **Human Acknowledgment (`D7`):** Pressing the physical button silences the audible alarm for operator comfort while keeping the Red LED latched ON so the visual `HIGH` warning is never lost.
- **Event-Driven Sync (Dashboard Side):** On `v2 Intelligence Hub`, the app monitors the derived hardware tier (for example, `Peak union water: 81.1% -> Hardware tier: HIGH`). It sends `POST /api/risk` **only when the tier changes** (e.g., `HIGH` -> `MODERATE` -> `HIGH`), avoiding redundant HTTP traffic and repetitive buzzer resets.

---

## How the Cloudflare Tunnel Integration Works

### Why a Tunnel Is Needed

When FLOODLENS v2 runs in the cloud at `floodlensv2.streamlit.app`, the Streamlit backend runs on remote cloud servers over **HTTPS**. It **cannot** send a request directly to `http://192.168.0.105:8000` for two reasons:

1. **Private LAN Isolation:** `192.168.0.105` is a private local IP reachable only inside your local Wi-Fi router — the public internet cannot route to it.
2. **Router Firewall & HTTPS Requirements:** Standard Wi-Fi routers block unsolicited inbound connections, and exposing raw unencrypted local HTTP devices via router port-forwarding exposes your home/venue network and breaks TLS/HTTPS expectations.

Using a **Cloudflare Quick Tunnel (`cloudflared`)** solves both **without changing a single line of ESP8266 firmware**, without opening router ports, and without needing a Cloudflare account or custom domain.

### End-to-End Request Flow

1. **Outbound Tunnel Setup:** On a Windows laptop sharing the same Wi-Fi network as the ESP8266, run:
   ```powershell
   cloudflared tunnel --url [http://192.168.0.105:8000](http://192.168.0.105:8000)
   ```
2. **Encrypted Edge Connection:** `cloudflared` performs connectivity pre-checks (DNS, UDP, TCP, Cloudflare API) and opens an **outbound encrypted connection** to the nearest Cloudflare edge location — using **QUIC** as the primary protocol (with HTTP/2 over TCP verified as fallback). No inbound router ports are opened.
3. **Ephemeral Public HTTPS Endpoint:** Cloudflare assigns a random, TLS-secured hostname in the form `https://<random-words>.trycloudflare.com` (with edge DDoS protection and without exposing your local IP).
4. **Remote User Trigger:** A teammate or judge on **any external Wi-Fi or mobile network** opens `floodlensv2.streamlit.app` -> **`7. v2 Intelligence Hub`**, turns ON **Auto-sync What-If to ESP8266**, pastes the **base** `https://<random-words>.trycloudflare.com` URL (no `/status`, no trailing slash), and changes the What-If sliders or scenario dropdown so the hardware tier transitions.
5. **Cloud-to-Edge-to-Hardware Relay:**
   - Streamlit sends `POST https://<random-words>.trycloudflare.com/api/risk`.
   - Cloudflare terminates HTTPS at its edge and routes the request down the active outbound tunnel to `cloudflared` on the host laptop.
   - `cloudflared` relays the plain HTTP request over local Wi-Fi to `http://192.168.0.105:8000/api/risk`.
   - The ESP8266 updates its LEDs and buzzer within ~1–2 seconds.
6. **Read-Only External Verification:** Opening `https://<random-words>.trycloudflare.com/status` in any browser externally returns the live JSON status directly from the board.
7. **Teardown:** Pressing `Ctrl+C` in the `cloudflared` terminal closes the tunnel and immediately invalidates the public URL for everyone.

### Remote Demo Mode vs. Local Offline Mode

| Aspect | Remote Demo Mode (Cloudflare Tunnel) | Local Offline Mode (LAN Direct) |
| --- | --- | --- |
| **Dashboard URL** | `https://floodlensv2.streamlit.app` | `http://localhost:8501` |
| **ESP8266 URL in App** | `https://<random>.trycloudflare.com` | `http://192.168.0.105:8000` |
| **Who Can Trigger It** | Anyone on any Wi-Fi / mobile data (with the current URL) | Devices connected to the same local Wi-Fi / LAN |
| **Router Config / Port Forwarding** | None (outbound QUIC/HTTP2 tunnel) | None |
| **Internet Required** | Yes (host laptop + tester) | No (works even if venue internet drops) |
| **ESP8266 Firmware Changes** | None | None |

### Operational Limits & Security Notes

- **Temporary / Demo-Only:** Cloudflare Quick Tunnels carry **no uptime guarantee**, rotate to a **new random hostname** every time `cloudflared` restarts, support up to **200 in-flight requests** (returning HTTP `429` beyond that), and do not support Server-Sent Events (SSE).
- **Per-Session Browser Isolation:** Each visitor's Streamlit session is independent, so every remote tester must enable **Auto-sync** and paste the active `.trycloudflare.com` base URL on their own device.
- **Host Dependency:** The host laptop running `cloudflared` must stay **awake**, keep the terminal open, and remain on the **same Wi-Fi network** as the ESP8266 (if DHCP changes the ESP8266 IP after a reboot, restart `cloudflared` with the new IP).
- **Why `--allowed-mail` Is Not Used for Triggers:** Although newer `cloudflared` versions (`2026.9.2+`) support email one-time PIN gates via `--allowed-mail`, that feature requires an interactive browser session and does not support non-interactive API requests like Streamlit's `POST /api/risk`. Instead, restrict demo access by sharing the ephemeral URL only during the live test and shutting down the tunnel with `Ctrl+C` right afterward.
- **Production Path:** For permanent deployment, replace Quick Tunnels with authenticated **MQTT over TLS** (or a named persistent tunnel with device auth tokens) so field sirens cannot be triggered anonymously.

---

## Repository Structure

Key files tracked on the `v2-intelligence` branch:

```text
floodlens-shalla/
├── app.py                                              # Main Streamlit entry point
├── v2_intelligence_page.py                             # Page 7: v2 Intelligence Hub & tier-change auto-sync
├── cloud_ai_server.py                                  # Cloud / forecast intelligence helpers
├── esp32_server.py                                     # Local IoT bridge module (legacy filename; deployed node is ESP8266)
├── verify_software.py                                  # Automated software checks (42/42 PASS)
├── esp8266.ino                                         # ESP8266 firmware (392 lines; SSID/password set to "demo")
├── FLOODLENS_Shalla_Historical_Water_Extent_2024_2026.csv
└── cache/                                              # Auto-generated local runtime cache (keep untracked in Git)
    ├── multi_source_latest.json
    ├── discharge_forecast.json
    └── rainfall_forecast.json
```

---

## Quick Start Guide

### 1. Flash & Boot the ESP8266

1. Open `esp8266.ino` in the Arduino IDE (or your separate local flashing sketch). The committed repo copy uses `"demo"` for both Wi-Fi SSID and password — replace both **locally** with your real network credentials before uploading, and do **not** commit real credentials back to GitHub.
2. Upload to your NodeMCU / Wemos D1 Mini and open the Serial Monitor.
3. Confirm boot output:
   - Wi-Fi connected
   - `Syncing NTP time. synced!`
   - `ESP8266 IP Address: http://<ESP8266_IP>:8000` (example: `http://192.168.0.105:8000`)
   - `HTTP server started (/status, /api/risk).`
4. Verify locally in a browser on the same Wi-Fi: `http://<ESP8266_IP>:8000/status`.

### 2. Option A — Start Remote Public Demo (`cloudflared`)

```powershell
# Run on a laptop connected to the same Wi-Fi as the ESP8266:
# (Install if missing: winget install --id Cloudflare.cloudflared)
cloudflared tunnel --url [http://192.168.0.105:8000](http://192.168.0.105:8000)
```

1. Copy the printed `https://<random-words>.trycloudflare.com` URL.
2. Verify externally on mobile data by opening `https://<random-words>.trycloudflare.com/status`.
3. Open **[floodlensv2.streamlit.app](https://floodlensv2.streamlit.app)** -> **`7. v2 Intelligence Hub`**.
4. Toggle **Auto-sync What-If to ESP8266** **ON**, paste the **base** URL (no `/status`, no trailing slash), and press **Enter**.
5. Change the scenario dropdown or What-If sliders until the `Hardware tier:` label switches (e.g., `HIGH` -> `MODERATE`/`LOW` -> `HIGH`).
6. Press **`Ctrl+C`** in PowerShell when finished to close the tunnel.

### 3. Option B — Local Offline Backup

```bash
git clone [https://github.com/ishmammahmud-04/floodlens-shalla.git](https://github.com/ishmammahmud-04/floodlens-shalla.git)
cd floodlens-shalla
git checkout v2-intelligence
python -m streamlit run app.py
```

Enter `http://192.168.0.105:8000` (or the board's current LAN IP) into the ESP8266 URL box.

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
| Peak Union Water -> Hardware Tier | `81.1%` -> **`HIGH`** |
| Human Sign-Off | **`REQUIRED (tier=CRITICAL)`** |

### v2.1 ML Benchmark (Page 7, Tab 3 — Random Forest vs. Persistence)

| Metric | Random Forest | Persistence Baseline |
| --- | --- | --- |
| `MAE` | `7.2 pp` | `6.28 pp` |
| `Holdout R²` | `0.7224` | `0.7295` |
| `Tier Accuracy` | `78.82%` | `83.53%` |
| `HIGH ROC-AUC` | `0.8996` | `0.922` |

### Evidence Pack Checklist

- [x] `esp8266.ino` committed to `v2-intelligence` (`a7b2d15`, credentials set to `"demo"`)
- [x] Remote public URL trigger verified (`floodlensv2.streamlit.app` -> `cloudflared` -> ESP8266)
- [ ] `verify_software.py` `42/42` screenshot
- [ ] 4 ESP8266 state photos (`LOW`, `MODERATE`, `HIGH`, `UNKNOWN`)
- [ ] 15–20 s clip showing `HIGH` Red + buzzer and `D7` mute latch
- [ ] Page 7 Tabs 1, 2, and 3 screenshots

---

## Security & Git Hygiene

- **Never commit Wi-Fi credentials:** The tracked `esp8266.ino` keeps `"demo"` as the placeholder for both SSID and password. If editing it locally to flash your board, restore `"demo"` (or flash from a separate local sketch) before committing.
- **Keep runtime caches untracked:** Add `cache/` to `.gitignore` so local JSON refreshes (`multi_source_latest.json`, `discharge_forecast.json`, `rainfall_forecast.json`) don't pollute commits.
- **Always close demo tunnels:** Press `Ctrl+C` in PowerShell once testing wraps up so the public URL stops accepting triggers.

---

## Limitations

- **Proxy Data & Static Terrain:** Population exposure values are estimates, not live headcounts; `<5 m DEM` does not model drainage blockages or embankment failures.
- **Satellite & Forecast Latency:** Multi-day satellite revisit intervals (latest pass in current snapshot: `2026-12-25 23:46 UTC`) limit sub-daily flash-flood detection; forecast JSONs depend on external APIs.
- **Hardware & Transport Scope:** Breadboard USB-powered single-node build lacks an IP-rated enclosure, solar/battery backup, and off-grid cellular/LoRa failover. `trycloudflare.com` quick tunnels are strictly for live demos, not production alerting.

---

## Future Work

- Weatherproof PCB enclosure with battery and solar power management
- **LoRa / GSM (SMS)** failover for off-grid alerting when local Wi-Fi or broadband fails
- Authenticated **MQTT over TLS** (or persistent named tunnel with device auth tokens) replacing quick tunnels
- Integration of real-time upstream river-gauge feeds and local disaster committee validation
- Multi-node rollout across neighboring Sunamganj/haor upazilas with Bangla voice/SMS alerts

---
