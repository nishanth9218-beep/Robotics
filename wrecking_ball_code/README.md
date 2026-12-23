# Wrecking Ball: autonomy code (Pi 5 + ESP32 + ESP32-C3)

Course (official page, ultraviolette.com/thewreckingball): S1 gates 0-15 m, S2 ramps 0.2/0.4/0.8 ft 15-35 m,
S3 plowing zone 35-55 m (follow only the cones, smash obstacles), S4 pendulum gauntlet 55-75 m.
Finals Dec 17; Dec 16 = safety audit, kill-switch test, practice slots.
The page does NOT publish ramp length, cone size, lane width, pendulum geometry, or a cone-penalty rule.
Those are ASSUMED values in `pi/config.py` (marked). Measure them in the Dec 16 practice slots.

## The mission as the code runs it
1. **Go fast** (S1, 1.0 m/s; the ball's no-load top speed is ~1.26 m/s at 10.8 V, so there is little headroom).
2. **Yellow cone dead ahead with no red partner -> TURN** (`S1_TURN`: slow to 0.6 m/s, yaw 0.6 rad/s, once). Direction/size are ASSUMED in `config.py` (`TURN_*`).
3. **Ramps** (S2, 0.6 m/s, pendulum angle limited to 60 degrees).
4. **Plow the obstacles** (S3): follow only red/yellow cones; non-cone shapes are rejected; if obstacles hide the cones, keep plowing straight at full S3 speed for up to 3 m.
5. **Pendulum**: stop at the stand-off, fit the swing, launch so the whole crossing fits in the safe window, finish.

## Who does what
| Board | Job | Never does |
|---|---|---|
| ESP32-C3 (`esp32c3_safety`) | Only board that can energise the motor relay. Heartbeat from handheld, 100 ms timeout | Anything else |
| ESP32 (`esp32_motion`) | 200 Hz control: encoders, IMU, speed -> pendulum-angle cascade, heading, per-motor PWM. Brings the ball to rest if the Pi goes silent for 200 ms | Vision, mission |
| Pi 5 (`pi/`) | Camera, cone detection, lane centre, sector state machine, pendulum timing. Sends `(v, w)` at 50 Hz | Power; it cannot override the relay |
| Handheld (`esp32_kill_tx`) | Mushroom E-stop, ARMED heartbeat every 20 ms | |

Wiring: Pi <-> ESP32 by USB (`/dev/ttyUSB0`, 115200). Common ground everywhere. ESP32 pin 4 <- C3 pin 5 (run-OK).
Motor relay: NO contacts to driver->motors, NC contacts short each motor through 2.2 ohm (dynamic brake).

## Build order (do not skip steps; each has a pass criterion)
1. **Safety first.** Flash `esp32c3_safety` + `esp32_kill_tx` (same KEY in both: change it). Pass: relay closes only after ~200 ms of heartbeat, opens <= 150 ms after switching the transmitter off, opens instantly on E-stop, stays open at power-on. Scope it, 20 trials.
2. **Motors (shell off the ground).** Flash `esp32_motion`. `python3 bringup.py motors`. Pass: LEFT and RIGHT each give positive encoder counts when driven forward. If not, flip `MOT_*_SIGN` / `ENC_*_SIGN` in the .ino.
3. **IMU + link.** `python3 bringup.py telemetry`. Swing the pendulum forward by hand: `phi` must go positive. If not, set `PITCH_SIGN = -1`. Pass: phi reads ~0 at rest, `run_ok` = 1 only when armed.
4. **Closed loop on blocks, then on the floor flat.** Gains in the .ino are the paper's simulation values: start with `KP`/`KD` halved. Pass: holds still at v=0 without oscillating; tracks 0.3 -> 0.6 -> 1.0 m/s; the pendulum angle stays well under 60 degrees.
5. **b_eff.** `python3 bringup.py beff`, put the result in `B_EFF`. Then tune `KH/KHI` until a yaw command gives a smooth turn.
6. **Camera.** `python3 bringup.py calib` with a cone in the centre box, set HSV bands in `config.py`; `python3 bringup.py camera` and check `/tmp/cam_*.jpg`. Do this THROUGH the real shell, in venue lighting, with dust. Set `SEAM_X0/X1`.
7. **Odometry check.** Roll 10 m on tape; compare with `odo`. Correct `COUNTS_PER_SHELL_REV` or `SHELL_R` (slip makes odometry drift, so the sectors also rely on vision).
8. **S1 only**, then S1+S2 (ramps) at low speed, then S3, then S4 alone with a pendulum. Only then a full run with `python3 main.py`. Logs go to `config.LOG_DIR`.

## What is verified and what is not
Verified here (no hardware): all three sketches pass a C++ syntax check against stub headers; `pi/test_offline.py` passes
(serial framing + checksum; cone detection on a synthetic frame incl. rejecting a yellow box; lane centre and steering sign; pendulum
period/phase fit within 0.001 s; a full simulated run S1->STOP). A sweep of simulated pendulums (T = 2.5 to 5 s, random phase, 5 px noise)
crossed safely in 32 of 32 runs; a 2.0 s pendulum is refused because its safe window (~1 s) is shorter than the 1.05 s transit.
The sweep also caught and fixed two bugs (launch time sliding forever; transit time computed from the wrong stop distance).

NOT verified (needs hardware): everything in the firmware at run time; real camera frames; moving-bob detection on real video;
the cascade gains (they come from the paper's simulation); HSV bands; IMU axis orientation (`PITCH_SIGN`); relay and radio timing.
Nothing here is "perfect" until it has run on the real robot. Expect to retune gains and thresholds.

## Behaviour you should know about
- Lane lost: creeps straight at 0.3 m/s for up to 2 m, then stops and keeps looking.
- Pendulum: robot stops at the stand-off, watches the bob >= 2 periods (about 6-8 s with the 3 s warm-up), then launches so the 1.05 s transit is centred in the safe window. This costs time; the simulated full run is ~110 s versus the paper's 92 s estimate. Shorten `BOB_WARMUP_S` once the tracker is proven.
- If the real pendulum's safe window is shorter than the transit, the robot never launches. Decide in practice whether to raise `V_CROSS` (firmware cap `V_MAX` 1.3 m/s) or change the lane offset.
- The bob is found by motion (background difference), not colour, so people walking behind the track can confuse it. Keep `BOB_MIN_AREA` high enough and test with spectators.
- Kill switch: the Pi's `main.py` also stops if telemetry reports the relay open, but the real protection is the C3 + relay path.
- Install on the Pi: `sudo apt install python3-picamera2 python3-opencv python3-serial python3-gpiozero`. ESP32 sketches need Arduino-ESP32 core 3.x.
