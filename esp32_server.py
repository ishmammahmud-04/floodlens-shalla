import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import risk_engine

HOST = "127.0.0.1"
PORT = 8000
MAX_BODY_BYTES = 65536

INDICATOR_MAP = {
    "LOW": "GREEN=ON  | YELLOW=OFF | RED=OFF | BUZZER=OFF",
    "MODERATE": "GREEN=OFF | YELLOW=ON  | RED=OFF | BUZZER=OFF",
    "HIGH": "GREEN=OFF | YELLOW=OFF | RED=ON  | BUZZER=ON",
    "UNKNOWN": "GREEN=OFF | YELLOW=OFF | RED=OFF | BUZZER=OFF (SAFE HOLD — NO ALERT)",
}


def _reject_json_constant(token: str):
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


class MockESP32Handler(BaseHTTPRequestHandler):
    def _send_json(self, status_code: int, body: dict):
        encoded = json.dumps(body, allow_nan=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        if self.path == "/status":
            self._send_json(
                200,
                {
                    "system": "FLOODLENS_MOCK_ESP32",
                    "status": "online",
                    "mode": "software_simulation",
                },
            )
            return
        self._send_json(404, {"status": "error", "reason": "not_found"})

    def do_POST(self):
        if self.path != "/api/risk":
            self._send_json(404, {"status": "error", "reason": "not_found"})
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            self._send_json(400, {"status": "rejected", "reason": "invalid_content_length"})
            return

        if length <= 0:
            self._send_json(400, {"status": "rejected", "reason": "empty_body"})
            return
        if length > MAX_BODY_BYTES:
            self._send_json(400, {"status": "rejected", "reason": "payload_too_large"})
            return

        raw_body = self.rfile.read(length).decode("utf-8", errors="replace")
        try:
            data = json.loads(raw_body, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as err:
            print(f"\n[REJECTED] Invalid JSON received: {err}")
            self._send_json(400, {"status": "rejected", "reason": "invalid_json", "errors": [str(err)]})
            return

        is_valid, errors = risk_engine.validate_payload(data)
        if not is_valid:
            print(f"\n[REJECTED] Payload validation failed: {errors}")
            self._send_json(400, {"status": "rejected", "reason": "validation_failed", "errors": errors})
            return

        risk = data["risk_level"]
        action = data["action"]

        print("\n=== MOCK ESP32 RECEIVED FLOODLENS MESSAGE ===")
        print(f"Location : {data.get('location')} | Date: {data.get('obs_date', 'N/A')}")
        print(
            f"Water    : {data.get('water_area_km2')} km² | "
            f"Coverage: {data.get('valid_coverage_pct')}% | Mode: {data.get('mode', 'N/A')}"
        )
        print(f"Risk     : {risk} | Action: {action}")
        print(f"Outputs  : {INDICATOR_MAP[risk]}")

        self._send_json(
            200,
            {
                "status": "received",
                "risk_level": risk,
                "action": action,
                "message_id": data.get("message_id"),
                "indicator_state": INDICATOR_MAP[risk],
            },
        )

    def log_message(self, format, *args):
        return


if __name__ == "__main__":
    server = HTTPServer((HOST, PORT), MockESP32Handler)
    print(f"FLOODLENS Mock ESP32 listening at http://{HOST}:{PORT}")
    print("  Health check : GET  /status")
    print("  Risk endpoint: POST /api/risk")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nMock ESP32 stopped.")
        server.server_close()