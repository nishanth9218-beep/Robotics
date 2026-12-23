// esp32c3_safety.ino : independent fail-safe kill receiver. Only this board can energise the motor relay.
// Relay energised = motors connected. De-energised = motor leads shorted through 2.2 ohm (dynamic brake).
// Arduino-ESP32 core 3.x (ESP-NOW receive callback signature changed from 2.x).
#include <Arduino.h>
#include <string.h>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>

#define PIN_RELAY 4      // MOSFET gate -> relay coil
#define PIN_RUN_OK 5     // to motion ESP32 pin 4 (mirror of relay state)
const uint32_t KEY = 0xC0FFEE42;      // change to your own value in BOTH sketches (other teams share 2.4 GHz)
const uint32_t HB_TIMEOUT_MS = 100;
const int ARM_COUNT = 10;             // consecutive good heartbeats (~200 ms) needed to energise after boot or STOP

struct __attribute__((packed)) Packet { uint32_t key; uint8_t cmd; uint32_t seq; };  // cmd: 1 = ARMED, 0 = STOP
volatile uint32_t lastHbMs = 0;
volatile int goodCount = 0;

void onRecv(const esp_now_recv_info_t* info, const uint8_t* data, int len) {
  if (len != (int)sizeof(Packet)) return;
  Packet p; memcpy(&p, data, sizeof(p));
  if (p.key != KEY) return;
  if (p.cmd == 1) { lastHbMs = millis(); if (goodCount < 1000) goodCount++; }
  else { goodCount = 0; lastHbMs = 0; }               // STOP: drop immediately, require re-arming
}

void setup() {
  pinMode(PIN_RELAY, OUTPUT); pinMode(PIN_RUN_OK, OUTPUT);
  digitalWrite(PIN_RELAY, LOW); digitalWrite(PIN_RUN_OK, LOW);   // fail-safe default
  WiFi.mode(WIFI_STA); WiFi.disconnect();
  esp_wifi_set_channel(1, WIFI_SECOND_CHAN_NONE);
  if (esp_now_init() != ESP_OK) { while (true) delay(1000); }     // relay stays open
  esp_now_register_recv_cb(onRecv);
}

void loop() {
  bool fresh = (millis() - lastHbMs) < HB_TIMEOUT_MS && lastHbMs != 0;
  if (!fresh) goodCount = 0;
  bool on = fresh && goodCount >= ARM_COUNT;
  digitalWrite(PIN_RELAY, on ? HIGH : LOW);
  digitalWrite(PIN_RUN_OK, on ? HIGH : LOW);
  delay(1);
}
