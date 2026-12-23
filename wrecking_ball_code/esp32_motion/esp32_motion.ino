// esp32_motion.ino : motors, encoders, IMU, cascade control, serial link to the Pi.
// Board: ESP32 DevKit, Arduino-ESP32 core 3.x. The relay/kill path is NOT here (see esp32c3_safety).
// Bring-up order: (1) open-loop duty test 'D' frames, (2) encoder signs, (3) IMU sign, (4) closed loop 'C' frames.
#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

// ---------- pins ----------
#define PIN_PWM_L 25
#define PIN_DIR_L 26
#define PIN_PWM_R 27
#define PIN_DIR_R 14
#define PIN_ENC_L_A 32
#define PIN_ENC_L_B 33
#define PIN_ENC_R_A 34
#define PIN_ENC_R_B 35
#define PIN_RUN_OK 4      // from ESP32-C3: HIGH = motor relay energised
#define PIN_SDA 21
#define PIN_SCL 22

// ---------- robot constants (later paper version; ASSUMED until bench-measured) ----------
const float R_SHELL = 0.325f, G = 9.81f;
const float M_B = 5.22f, L_B = 0.1945f;
const float K_PEND = M_B * G * L_B;                      // max pendulum moment, N.m
const float PACK_RATIO = 10.8f / 12.0f;                  // pack nominal / motor rated voltage
const float TAU_STALL_SIDE = 9.34f * PACK_RATIO;         // N.m at the shell, per side
const float OMEGA0_SHELL = (34.56f / 8.0f) * PACK_RATIO; // no-load shell speed, rad/s
const float B_EFF = 0.10f;                               // ASSUMED effective track (m): identify with bringup.py beff
const float COUNTS_PER_SHELL_REV = 64.0f * 30.0f * 8.0f; // enc CPR * motor gearbox * ring gear
const int ENC_L_SIGN = 1, ENC_R_SIGN = -1;               // flip so forward = positive counts
const int MOT_L_SIGN = 1, MOT_R_SIGN = -1;               // flip so positive duty = forward
const float PITCH_SIGN = 1.0f;                           // IMU X fwd, Y left, Z up. Forward swing of pendulum must read +phi; else set -1
// ---------- controller gains (SIM values from the paper; retune on hardware) ----------
const float KV = 0.25f, KI = 0.15f, KP = 12.0f, KD = 2.30f;
const float KH = 0.5f, KHI = 1.0f;                       // heading PI on wheel-speed difference (starting values)
const float ACC_LIM = 1.0f;                              // m/s^2, must match config.ACC_LIM on the Pi
const float PHI_MAX_DEG = 60.0f, PHI_RATE_DEG = 60.0f, PHI_FAULT_DEG = 75.0f;
const float V_MAX = 1.3f, W_MAX = 1.0f, TEST_DUTY_MAX = 0.35f;
const uint32_t CMD_TIMEOUT_MS = 200, CTL_US = 5000;      // 200 Hz control loop
const int TEL_DIV = 4;                                   // telemetry at 50 Hz

// ---------- encoders ----------
volatile int32_t encL = 0, encR = 0;
volatile uint8_t prevL = 0, prevR = 0;
static const int8_t QDEC[16] = {0,-1,1,0, 1,0,0,-1, -1,0,0,1, 0,1,-1,0};
void IRAM_ATTR isrL() { uint8_t s = (digitalRead(PIN_ENC_L_A) << 1) | digitalRead(PIN_ENC_L_B); encL += ENC_L_SIGN * QDEC[(prevL << 2) | s]; prevL = s; }
void IRAM_ATTR isrR() { uint8_t s = (digitalRead(PIN_ENC_R_A) << 1) | digitalRead(PIN_ENC_R_B); encR += ENC_R_SIGN * QDEC[(prevR << 2) | s]; prevR = s; }

// ---------- IMU (MPU-6050) ----------
const uint8_t MPU = 0x68;
float gyBias = 0, gzBias = 0, phi = 0, phidot = 0, yawDps = 0;
bool imuOk = false;
bool imuRead(int16_t* v) {
  Wire.beginTransmission(MPU); Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)MPU, 14) != 14) return false;
  for (int i = 0; i < 7; i++) { int16_t hi = Wire.read(); int16_t lo = Wire.read(); v[i] = (int16_t)((hi << 8) | (lo & 0xFF)); }
  return true;
}
void imuInit() {
  Wire.begin(PIN_SDA, PIN_SCL); Wire.setClock(400000);
  const uint8_t cfg[4][2] = {{0x6B, 0x00}, {0x1A, 0x03}, {0x1B, 0x08}, {0x1C, 0x08}};  // wake, DLPF 44 Hz, +-500 dps, +-4 g
  for (int i = 0; i < 4; i++) { Wire.beginTransmission(MPU); Wire.write(cfg[i][0]); Wire.write(cfg[i][1]); if (Wire.endTransmission() != 0) return; }
  delay(100);
  float sy = 0, sz = 0, ax = 0, az = 0; int16_t v[7]; int n = 0;                       // robot must be at rest here
  for (int i = 0; i < 400; i++) { if (imuRead(v)) { ax += v[0]; az += v[2]; sy += v[5]; sz += v[6]; n++; } delay(2); }
  if (n < 300) return;
  gyBias = sy / n; gzBias = sz / n;
  phi = PITCH_SIGN * atan2f(ax / n, az / n); imuOk = true;
}
void imuUpdate(float dt) {
  int16_t v[7]; if (!imuRead(v)) { imuOk = false; return; }
  float ax = v[0] / 8192.0f, az = v[2] / 8192.0f;
  float gy = (v[5] - gyBias) / 65.5f, gz = (v[6] - gzBias) / 65.5f;                   // deg/s
  float phiAcc = PITCH_SIGN * atan2f(ax, az);                                         // forward swing -> +phi
  phidot = -PITCH_SIGN * gy * (float)DEG_TO_RAD;                                      // forward swing = negative rotation about +Y
  phi = 0.99f * (phi + phidot * dt) + 0.01f * phiAcc;                                 // complementary filter
  yawDps = gz;
}

// ---------- motors ----------
void setMotor(int pwmPin, int dirPin, float u, int sign) {
  u *= sign; if (u > 1) u = 1; if (u < -1) u = -1;
  digitalWrite(dirPin, u < 0 ? LOW : HIGH);
  ledcWrite(pwmPin, (uint32_t)(fabsf(u) * 1023.0f));
}
inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

// ---------- command state ----------
float cmdV = 0, cmdW = 0, testL = 0, testR = 0; int cmdEn = 0; bool testMode = false;
uint32_t lastCmdMs = 0; int fault = 0;
float vRef = 0, integ = 0, phiRef = 0, dIntegral = 0, vMeas = 0, wlF = 0, wrF = 0;
int32_t lastL = 0, lastR = 0; float odo = 0; int telCount = 0;

uint8_t xorsum(const char* s, size_t n) { uint8_t c = 0; for (size_t i = 0; i < n; i++) c ^= (uint8_t)s[i]; return c; }

void handleLine(char* line) {                         // $C,v,w,en*XX   or   $D,dutyL,dutyR*XX
  if (line[0] != '$') return;
  char* star = strrchr(line, '*'); if (!star) return;
  if (xorsum(line + 1, star - line - 1) != (uint8_t)strtoul(star + 1, NULL, 16)) return;
  *star = 0;
  if (line[1] == 'C') {
    float v, w; int en;
    if (sscanf(line + 3, "%f,%f,%d", &v, &w, &en) == 3) { cmdV = clampf(v, -V_MAX, V_MAX); cmdW = clampf(w, -W_MAX, W_MAX); cmdEn = en; testMode = false; lastCmdMs = millis(); if (!en) fault = 0; }
  } else if (line[1] == 'D') {
    float a, b;
    if (sscanf(line + 3, "%f,%f", &a, &b) == 2) { testL = clampf(a, -TEST_DUTY_MAX, TEST_DUTY_MAX); testR = clampf(b, -TEST_DUTY_MAX, TEST_DUTY_MAX); testMode = true; cmdEn = 1; lastCmdMs = millis(); }
  }
}
void pollSerial() {
  static char buf[80]; static int n = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') { buf[n] = 0; handleLine(buf); n = 0; }
    else if (c != '\r') { if (n < (int)sizeof(buf) - 1) buf[n++] = c; else n = 0; }
  }
}
void resetCtl() { vRef = 0; integ = 0; phiRef = 0; dIntegral = 0; }

void control(float dt) {
  imuUpdate(dt);
  int32_t l, r; noInterrupts(); l = encL; r = encR; interrupts();
  const float k = 2.0f * (float)M_PI / COUNTS_PER_SHELL_REV;
  float wl = (l - lastL) * k / dt, wr = (r - lastR) * k / dt; lastL = l; lastR = r;
  wlF += 0.3f * (wl - wlF); wrF += 0.3f * (wr - wrF);
  vMeas = R_SHELL * (wlF + wrF) * 0.5f; odo = R_SHELL * k * (l + r) * 0.5f;

  bool timedOut = (millis() - lastCmdMs) > CMD_TIMEOUT_MS;
  bool runOk = digitalRead(PIN_RUN_OK) == HIGH;
  if (!testMode) { if (!imuOk) fault = 2; else if (fabsf(phi) > PHI_FAULT_DEG * (float)DEG_TO_RAD) fault = 1; }
  bool active = cmdEn && runOk && !fault;
  float uL = 0, uR = 0;

  if (!active) { resetCtl(); }
  else if (testMode) { if (timedOut) { testL = 0; testR = 0; } uL = testL; uR = testR; }
  else {
    float vCmd = timedOut ? 0 : cmdV, wCmd = timedOut ? 0 : cmdW;                      // Pi silent -> brings the ball to rest
    float step = ACC_LIM * dt; vRef += clampf(vCmd - vRef, -step, step);
    float ev = vRef - vMeas, s = KV * ev + KI * integ;
    float sMax = sinf(PHI_MAX_DEG * (float)DEG_TO_RAD);
    if (fabsf(s) < sMax) integ = clampf(integ + ev * dt, -2.0f, 2.0f);                // anti-windup
    s = clampf(s, -sMax, sMax);
    float phiT = asinf(s), dphi = PHI_RATE_DEG * (float)DEG_TO_RAD * dt;
    phiRef += clampf(phiT - phiRef, -dphi, dphi);                                      // rate-limited angle reference
    float tau = K_PEND * sinf(phiRef) + KP * (phiRef - phi) - KD * phidot;             // total shell torque
    float wMean = 0.5f * (wlF + wrF);
    float base = (tau * 0.5f) / TAU_STALL_SIDE + wMean / OMEGA0_SHELL;                 // motor model: tau = tau_stall*(u - w/w0)
    float eD = wCmd * B_EFF / R_SHELL - (wrF - wlF);                                   // wheel-speed-difference error
    dIntegral = clampf(dIntegral + eD * dt, -0.5f, 0.5f);
    float uD = KH * eD + KHI * dIntegral;
    uR = base + 0.5f * uD; uL = base - 0.5f * uD;
  }
  setMotor(PIN_PWM_L, PIN_DIR_L, uL, MOT_L_SIGN);
  setMotor(PIN_PWM_R, PIN_DIR_R, uR, MOT_R_SIGN);

  if (++telCount >= TEL_DIV) {
    telCount = 0; char body[120], out[140];
    int n = snprintf(body, sizeof(body), "T,%lu,%.3f,%.3f,%.2f,%.1f,%.1f,%ld,%ld,%d,%d",
                     (unsigned long)millis(), odo, vMeas, phi * (float)RAD_TO_DEG, phidot * (float)RAD_TO_DEG, yawDps,
                     (long)l, (long)r, runOk ? 1 : 0, fault);
    snprintf(out, sizeof(out), "$%s*%02X\n", body, xorsum(body, n));
    Serial.print(out);
  }
}

void setup() {
  pinMode(PIN_DIR_L, OUTPUT); pinMode(PIN_DIR_R, OUTPUT); pinMode(PIN_RUN_OK, INPUT_PULLDOWN);
  ledcAttach(PIN_PWM_L, 20000, 10); ledcAttach(PIN_PWM_R, 20000, 10);
  ledcWrite(PIN_PWM_L, 0); ledcWrite(PIN_PWM_R, 0);                                    // motors off first
  Serial.begin(115200);
  pinMode(PIN_ENC_L_A, INPUT); pinMode(PIN_ENC_L_B, INPUT); pinMode(PIN_ENC_R_A, INPUT); pinMode(PIN_ENC_R_B, INPUT);
  prevL = (digitalRead(PIN_ENC_L_A) << 1) | digitalRead(PIN_ENC_L_B);
  prevR = (digitalRead(PIN_ENC_R_A) << 1) | digitalRead(PIN_ENC_R_B);
  attachInterrupt(PIN_ENC_L_A, isrL, CHANGE); attachInterrupt(PIN_ENC_L_B, isrL, CHANGE);
  attachInterrupt(PIN_ENC_R_A, isrR, CHANGE); attachInterrupt(PIN_ENC_R_B, isrR, CHANGE);
  imuInit();
}
void loop() {
  static uint32_t last = micros();
  pollSerial();
  uint32_t now = micros();
  if (now - last >= CTL_US) { float dt = (now - last) * 1e-6f; last = now; if (dt > 0.02f) dt = 0.02f; control(dt); }
}
