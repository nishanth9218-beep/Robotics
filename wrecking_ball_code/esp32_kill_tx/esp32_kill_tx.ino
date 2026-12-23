// esp32_kill_tx.ino : handheld kill transmitter. Latching mushroom E-stop, NC contact between PIN_ESTOP and GND.
// Released = contact closed = LOW = ARMED heartbeat every 20 ms. Pressed / wire broken = HIGH = STOP burst then silence.
#include <Arduino.h>
#include <string.h>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <string.h>

#define PIN_ESTOP 4
#define PIN_LED 2
const uint32_t KEY = 0xC0FFEE42;      // must match the receiver
struct __attribute__((packed)) Packet { uint32_t key; uint8_t cmd; uint32_t seq; };
uint32_t seq = 0, lastSend = 0; bool stopSent = false;
const uint8_t BCAST[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

void sendPkt(uint8_t cmd) { Packet p = {KEY, cmd, seq++}; esp_now_send(BCAST, (uint8_t*)&p, sizeof(p)); }

void setup() {
  pinMode(PIN_ESTOP, INPUT_PULLUP); pinMode(PIN_LED, OUTPUT);
  WiFi.mode(WIFI_STA); WiFi.disconnect();
  esp_wifi_set_channel(1, WIFI_SECOND_CHAN_NONE);
  if (esp_now_init() != ESP_OK) { while (true) delay(1000); }
  esp_now_peer_info_t peer = {}; memcpy(peer.peer_addr, BCAST, 6); peer.channel = 1; peer.encrypt = false;
  esp_now_add_peer(&peer);
}
void loop() {
  bool armed = digitalRead(PIN_ESTOP) == LOW;
  digitalWrite(PIN_LED, armed ? HIGH : LOW);
  if (armed) {
    stopSent = false;
    if (millis() - lastSend >= 20) { lastSend = millis(); sendPkt(1); }
  } else if (!stopSent) {
    for (int i = 0; i < 5; i++) { sendPkt(0); delay(2); }
    stopSent = true;                                   // then silence: receiver times out in 100 ms anyway
  }
}
