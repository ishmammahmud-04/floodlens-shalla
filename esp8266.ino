#include <ESP8266WiFi.h>
#include <ESP8266WebServer.h>
#include <ArduinoJson.h>
#include <math.h>
#include <string.h>
#include <time.h>

// ============================================================================
// FLOODLENS v2 — ESP8266 Receiver (/status & /api/risk)
// ============================================================================
const char* WIFI_SSID = "Demo";
const char* WIFI_PASS = "Demo";

// Safe NodeMCU / Wemos D1 Mini pins (raw GPIO numbers work on both)
constexpr int PIN_LED_RED   = 5;   // D1 -> HIGH risk
constexpr int PIN_LED_GREEN = 4;   // D2 -> LOW risk
constexpr int PIN_LED_BLUE  = 14;  // D5 -> MODERATE risk
constexpr int PIN_BUZZER    = 12;  // D6 -> 3-pin buzzer module
constexpr int PIN_BTN_ACK   = 13;  // D7 -> 3-pin button module

// Set to false ONLY if you have a common-anode RGB LED (long leg to 3V3)
constexpr bool LED_ACTIVE_HIGH = true;
// Set to false if your 3-pin buzzer module is active-LOW (buzzes when pin is LOW)
constexpr bool BUZZER_ACTIVE_HIGH = true;

constexpr int HTTP_PORT = 8000;
constexpr size_t MAX_BODY_BYTES = 4096;

ESP8266WebServer server(HTTP_PORT);

String currentRisk = "UNKNOWN";
bool alarmAcknowledged = false;
unsigned long lastBtnMs = 0;

void writeLed(int pin, bool on) {
  digitalWrite(pin, (LED_ACTIVE_HIGH ? on : !on) ? HIGH : LOW);
}

void writeBuzzer(bool on) {
  digitalWrite(PIN_BUZZER, (BUZZER_ACTIVE_HIGH ? on : !on) ? HIGH : LOW);
}

void applyOutputs() {
  bool r = false, g = false, b = false, buzz = false;

  if (currentRisk == "LOW") {
    g = true;
  } else if (currentRisk == "MODERATE") {
    b = true;
  } else if (currentRisk == "HIGH") {
    r = true;
    buzz = !alarmAcknowledged;
  } else {
    // UNKNOWN -> Safe hold (all outputs OFF)
  }

  writeLed(PIN_LED_RED, r);
  writeLed(PIN_LED_GREEN, g);
  writeLed(PIN_LED_BLUE, b);
  writeBuzzer(buzz);
}

const char* indicatorStateText() {
  if (currentRisk == "LOW")      return "RED=OFF | GREEN=ON | BLUE=OFF | BUZZER=OFF";
  if (currentRisk == "MODERATE") return "RED=OFF | GREEN=OFF | BLUE=ON | BUZZER=OFF";
  if (currentRisk == "HIGH") {
    return alarmAcknowledged
      ? "RED=ON | GREEN=OFF | BLUE=OFF | BUZZER=ACK_MUTED"
      : "RED=ON | GREEN=OFF | BLUE=OFF | BUZZER=ON";
  }
  return "RED=OFF | GREEN=OFF | BLUE=OFF | BUZZER=OFF (SAFE HOLD)";
}

void sendJson(int code, JsonDocument& doc) {
  String out;
  serializeJson(doc, out);
  server.sendHeader("Connection", "close");
  server.send(code, "application/json", out);
}

bool isLeapYear(int y) {
  return (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
}

int daysInMonth(int y, int m) {
  static const int days[12] = {31,28,31,30,31,30,31,31,30,31,30,31};
  if (m == 2 && isLeapYear(y)) return 29;
  return days[m - 1];
}

int parseDigits(const char* s, int len) {
  int val = 0;
  for (int i = 0; i < len; i++) {
    if (!isdigit((unsigned char)s[i])) return -1;
    val = val * 10 + (s[i] - '0');
  }
  return val;
}

bool isValidObsDate(const char* s) {
  if (!s || strlen(s) != 10) return false;
  if (s[4] != '-' || s[7] != '-') return false;
  int y = parseDigits(s, 4);
  int m = parseDigits(s + 5, 2);
  int d = parseDigits(s + 8, 2);
  if (y < 2000 || y > 2100 || m < 1 || m > 12) return false;
  return (d >= 1 && d <= daysInMonth(y, m));
}

// Validates ISO-8601 UTC timestamp "YYYY-MM-DDTHH:MM:SSZ" and rejects >3600s stale
// Validates ISO-8601 UTC timestamp with optional fractional seconds and 'Z' or '+00:00'
bool isValidFreshTimestamp(const char* ts, const char*& errReason) {
  if (!ts || strlen(ts) < 20 || ts[4] != '-' || ts[7] != '-' ||
      ts[10] != 'T' || ts[13] != ':' || ts[16] != ':') {
    errReason = "invalid_timestamp";
    return false;
  }
  int y  = parseDigits(ts, 4);
  int mo = parseDigits(ts + 5, 2);
  int d  = parseDigits(ts + 8, 2);
  int h  = parseDigits(ts + 11, 2);
  int mi = parseDigits(ts + 14, 2);
  int sc = parseDigits(ts + 17, 2);
  if (y < 2000 || y > 2100 || mo < 1 || mo > 12 || d < 1 || d > daysInMonth(y, mo) ||
      h < 0 || h > 23 || mi < 0 || mi > 59 || sc < 0 || sc > 59) {
    errReason = "invalid_timestamp";
    return false;
  }

  // Skip optional fractional seconds (e.g. .123456)
  const char* p = ts + 19;
  if (*p == '.') {
    p++;
    if (!isdigit((unsigned char)*p)) {
      errReason = "invalid_timestamp";
      return false;
    }
    while (isdigit((unsigned char)*p)) p++;
  }

  // Must end with 'Z' or '+00:00'
  bool validTz = (strcmp(p, "Z") == 0) || (strcmp(p, "+00:00") == 0);
  if (!validTz) {
    errReason = "invalid_timestamp";
    return false;
  }

  // Enforce staleness once NTP clock has synced
  time_t now = time(nullptr);
  if (now > 1700000000) {
    struct tm t = {};
    t.tm_year = y - 1900;
    t.tm_mon  = mo - 1;
    t.tm_mday = d;
    t.tm_hour = h;
    t.tm_min  = mi;
    t.tm_sec  = sc;
    time_t msgTime = mktime(&t); // UTC because configTime(0, 0, ...) sets TZ to UTC
    long age = (long)(now - msgTime);
    if (age > 3600 || age < -300) {
      errReason = "stale_timestamp";
      return false;
    }
  }
  return true;
}

bool actionMatchesTier(const char* risk, const char* action) {
  if (strcmp(risk, "LOW") == 0)      return strcmp(action, "NORMAL_MONITORING") == 0;
  if (strcmp(risk, "MODERATE") == 0) return strcmp(action, "INCREASE_MONITORING") == 0;
  if (strcmp(risk, "HIGH") == 0)     return strcmp(action, "PRIORITIZE_FIELD_ASSESSMENT") == 0;
  if (strcmp(risk, "UNKNOWN") == 0) {
    return strcmp(action, "HOLD_NO_SIGNAL") == 0 || strcmp(action, "VERIFY_PASS_QUALITY") == 0;
  }
  return false;
}

void handleStatus() {
  JsonDocument doc;
  doc["system"] = "FLOODLENS_ESP8266";
  doc["status"] = "online";
  doc["mode"]   = "hardware_esp8266";
  doc["ip"]     = WiFi.localIP().toString();
  doc["risk_level"] = currentRisk;
  doc["alarm_acknowledged"] = alarmAcknowledged;
  sendJson(200, doc);
}

void handleRisk() {
  if (!server.hasArg("plain")) {
    JsonDocument err;
    err["status"] = "rejected";
    err["reason"] = "empty_body";
    sendJson(400, err);
    return;
  }

  String body = server.arg("plain");
  if (body.length() == 0 || body.length() > MAX_BODY_BYTES) {
    JsonDocument err;
    err["status"] = "rejected";
    err["reason"] = (body.length() == 0) ? "empty_body" : "payload_too_large";
    sendJson(400, err);
    return;
  }

  JsonDocument doc;
  DeserializationError parseErr = deserializeJson(doc, body);
  if (parseErr || !doc.is<JsonObject>()) {
    Serial.printf("[REJECTED] Invalid JSON: %s\n", parseErr.c_str());
    JsonDocument err;
    err["status"] = "rejected";
    err["reason"] = "invalid_json";
    sendJson(400, err);
    return;
  }

  const char* requiredKeys[] = {
    "system", "location", "obs_date", "risk_level",
    "water_area_km2", "valid_coverage_pct", "action"
  };
  for (const char* k : requiredKeys) {
    if (!doc[k].is<const char*>() && !doc[k].is<double>() && !doc[k].is<float>() && !doc[k].is<int>()) {
      Serial.printf("[REJECTED] Missing key: %s\n", k);
      JsonDocument err;
      err["status"] = "rejected";
      err["reason"] = "missing_fields";
      err["missing"] = k;
      sendJson(400, err);
      return;
    }
  }

  const char* systemId = doc["system"] | "";
  const char* location = doc["location"] | "";
  const char* obsDate  = doc["obs_date"] | "";
  const char* risk     = doc["risk_level"] | "";
  const char* action   = doc["action"] | "";

  if (strcmp(systemId, "FLOODLENS") != 0 || strlen(location) == 0 || !isValidObsDate(obsDate)) {
    Serial.printf("[REJECTED] Invalid metadata or obs_date: %s\n", obsDate);
    JsonDocument err;
    err["status"] = "rejected";
    err["reason"] = "invalid_metadata";
    sendJson(400, err);
    return;
  }

  if (!doc["water_area_km2"].is<float>() && !doc["water_area_km2"].is<double>() && !doc["water_area_km2"].is<int>()) {
    JsonDocument err;
    err["status"] = "rejected";
    err["reason"] = "invalid_water_area";
    sendJson(400, err);
    return;
  }
  double areaKm2 = doc["water_area_km2"].as<double>();
  if (!isfinite(areaKm2) || areaKm2 < 0.0) {
    JsonDocument err;
    err["status"] = "rejected";
    err["reason"] = "invalid_water_area";
    sendJson(400, err);
    return;
  }

  if (!doc["valid_coverage_pct"].is<float>() && !doc["valid_coverage_pct"].is<double>() && !doc["valid_coverage_pct"].is<int>()) {
    JsonDocument err;
    err["status"] = "rejected";
    err["reason"] = "invalid_coverage";
    sendJson(400, err);
    return;
  }
  double covPct = doc["valid_coverage_pct"].as<double>();
  if (!isfinite(covPct) || covPct < 0.0 || covPct > 100.0) {
    JsonDocument err;
    err["status"] = "rejected";
    err["reason"] = "invalid_coverage";
    sendJson(400, err);
    return;
  }

  if (!actionMatchesTier(risk, action)) {
    Serial.printf("[REJECTED] Tier/action mismatch: %s / %s\n", risk, action);
    JsonDocument err;
    err["status"] = "rejected";
    err["reason"] = "invalid_risk_or_action";
    sendJson(400, err);
    return;
  }

  if (!doc["generated_at_utc"].isNull()) {
    const char* ts = doc["generated_at_utc"].as<const char*>();
    const char* tsErr = "invalid_timestamp";
    if (!isValidFreshTimestamp(ts, tsErr)) {
      Serial.printf("[REJECTED] Timestamp check failed: %s\n", tsErr);
      JsonDocument err;
      err["status"] = "rejected";
      err["reason"] = tsErr;
      sendJson(400, err);
      return;
    }
  }

  if (strcmp(risk, "HIGH") == 0) {
    alarmAcknowledged = false;
  }
  currentRisk = String(risk);
  applyOutputs();

  Serial.println("\n=== ESP8266 RECEIVED FLOODLENS MESSAGE ===");
  Serial.printf("Location : %s | Date: %s\n", location, obsDate);
  Serial.printf("Water    : %.2f km2 | Coverage: %.2f%%\n", areaKm2, covPct);
  Serial.printf("Risk     : %s | Action: %s\n", risk, action);
  Serial.printf("Outputs  : %s\n", indicatorStateText());

  JsonDocument resp;
  resp["status"]          = "received";
  resp["risk_level"]      = risk;
  resp["action"]          = action;
  resp["indicator_state"] = indicatorStateText();
  if (!doc["message_id"].isNull()) {
    resp["message_id"] = doc["message_id"];
  }
  sendJson(200, resp);
}

void handleNotFound() {
  JsonDocument err;
  err["status"] = "error";
  err["reason"] = "not_found";
  sendJson(404, err);
}

void setup() {
  Serial.begin(115200);
  delay(300);

  pinMode(PIN_LED_RED,   OUTPUT);
  pinMode(PIN_LED_GREEN, OUTPUT);
  pinMode(PIN_LED_BLUE,  OUTPUT);
  pinMode(PIN_BUZZER,    OUTPUT);
  pinMode(PIN_BTN_ACK,   INPUT_PULLUP);

  currentRisk = "UNKNOWN";
  applyOutputs();

  // Quick boot self-test: Green -> Blue -> Red -> Off
  writeLed(PIN_LED_GREEN, true); delay(250); writeLed(PIN_LED_GREEN, false);
  writeLed(PIN_LED_BLUE,  true); delay(250); writeLed(PIN_LED_BLUE,  false);
  writeLed(PIN_LED_RED,   true); delay(250); writeLed(PIN_LED_RED,   false);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.printf("Connecting to Wi-Fi '%s'", WIFI_SSID);
  while (WiFi.status() != WL_CONNECTED) {
    delay(400);
    Serial.print(".");
  }
  Serial.println("\nWi-Fi connected!");

  configTime(0, 0, "pool.ntp.org", "time.nist.gov");
  Serial.print("Syncing NTP time");
  int tries = 0;
  while (time(nullptr) < 1700000000 && tries < 20) {
    delay(250);
    Serial.print(".");
    tries++;
  }
  Serial.println(time(nullptr) > 1700000000 ? " synced!" : " (skipped, offline)");

  Serial.print("ESP8266 IP Address: http://");
  Serial.print(WiFi.localIP());
  Serial.printf(":%d\n", HTTP_PORT);

  server.on("/status", HTTP_GET, handleStatus);
  server.on("/api/risk", HTTP_POST, handleRisk);
  server.onNotFound(handleNotFound);
  server.begin();
  Serial.println("HTTP server started (/status, /api/risk).");
}

void loop() {
  server.handleClient();

  if (digitalRead(PIN_BTN_ACK) == LOW && (millis() - lastBtnMs > 250)) {
    lastBtnMs = millis();
    if (currentRisk == "HIGH" && !alarmAcknowledged) {
      alarmAcknowledged = true;
      applyOutputs();
      Serial.println("[ACK] Alarm acknowledged via push button — buzzer silenced, Red LED remains ON.");
    }
  }
}