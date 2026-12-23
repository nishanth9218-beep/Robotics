#!/usr/bin/env python3
"""Bring-up tool, run in this order (shell lifted off the ground for the motor steps):
  python3 bringup.py telemetry   # 1. link + IMU: swing the pendulum forward, phi must go positive
  python3 bringup.py motors      # 2. open-loop duty: check each wheel direction and encoder sign
  python3 bringup.py beff        # 3. effective track from encoders vs IMU yaw
  python3 bringup.py camera      # 4. detections + saved annotated frames
  python3 bringup.py calib       # 5. print HSV of the cone held in the centre box
"""
import sys, time
import config as C

def telemetry():
    from link import MotionLink
    k = MotionLink(); k.start()
    try:
        while True:
            t = k.latest()
            if t: print(f"odo {t.odo:7.3f} v {t.v:5.2f} phi {t.phi:6.1f} phidot {t.phidot:6.1f} yaw {t.yaw:6.1f} encL {t.encl:8d} encR {t.encr:8d} run_ok {t.ok} fault {t.fault}")
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        k.stop()

def motors():
    from link import MotionLink
    k = MotionLink(); k.start()
    input("Shell must be OFF the ground. Kill transmitter armed. ENTER to start ...")
    try:
        for name, (l, r) in (("LEFT", (1, 0)), ("RIGHT", (0, 1)), ("BOTH", (1, 1))):
            for d in (0.10, 0.20, 0.30):
                t0 = k.latest(); k.duty(l * d, r * d); time.sleep(1.5); t1 = k.latest(); k.duty(0, 0); time.sleep(0.8)
                print(f"{name:5s} duty {d:.2f}: dEncL {t1.encl - t0.encl:7d}  dEncR {t1.encr - t0.encr:7d}   (forward = positive)")
    finally:
        k.stop()

def beff():
    import math
    from link import MotionLink
    k = MotionLink(); k.start()
    input("Ball on the floor, clear space, kill armed. Will command a gentle yaw for 3 s. ENTER ...")
    try:
        a = k.latest(); yaw = 0.0; last = time.monotonic(); k.set(0, 0.3, 1)
        t_end = time.monotonic() + 3
        while time.monotonic() < t_end:
            time.sleep(0.02); n = time.monotonic(); yaw += k.latest().yaw * (n - last); last = n
        k.set(0, 0, 1); time.sleep(0.5); b = k.latest()
        cnt = 2 * math.pi / (64 * 30 * 8)                       # rad of shell per encoder count
        d_theta = ((b.encr - a.encr) - (b.encl - a.encl)) * cnt
        print(f"IMU yaw {yaw:.1f} deg, wheel difference {d_theta:.3f} rad -> b_eff = {C.SHELL_R * d_theta / math.radians(yaw):.3f} m (put this in B_EFF in the .ino)")
    finally:
        k.stop()

def camera():
    import cv2
    from vision import Camera, detect_cones, lane_target, annotate
    cam = Camera()
    for i in range(30):
        f, _ = cam.read(); cones, _ = detect_cones(f); lane = lane_target(cones, C.LANE_W_M)
        print(i, [(c.color, round(c.dist, 2), round(c.lat, 2)) for c in cones], "lane:", lane)
        if i % 10 == 0: cv2.imwrite(f"/tmp/cam_{i}.jpg", annotate(f, cones, lane))
        time.sleep(0.1)
    cam.close()

def calib():
    import cv2, numpy as np
    from vision import Camera
    cam = Camera(); input("Hold ONE cone in the centre of the frame, ENTER ...")
    f, _ = cam.read(); h, w = f.shape[:2]
    roi = cv2.cvtColor(f[h // 2 - 20:h // 2 + 20, w // 2 - 10:w // 2 + 10], cv2.COLOR_BGR2HSV).reshape(-1, 3)
    for n, i in (("H", 0), ("S", 1), ("V", 2)):
        print(n, "p5/median/p95:", np.percentile(roi[:, i], [5, 50, 95]))
    cam.close()

if __name__ == "__main__":
    cmds = {"telemetry": telemetry, "motors": motors, "beff": beff, "camera": camera, "calib": calib}
    if len(sys.argv) != 2 or sys.argv[1] not in cmds: sys.exit(__doc__)
    cmds[sys.argv[1]]()
