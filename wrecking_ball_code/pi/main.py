#!/usr/bin/env python3
"""Run the mission on the robot:  python3 main.py
Order of events: link up -> check kill relay energised -> wait for start -> run sectors -> stop."""
import csv, os, sys, time
import config as C
from link import MotionLink
from vision import Camera, detect_cones, lane_target
from pendulum import BobTracker
from mission import Mission, St

def wait_for_start():
    try:
        from gpiozero import Button
        b = Button(17, pull_up=True)
        print("Press the start button (GPIO17) ...")
        b.wait_for_press()
    except Exception:
        input("Press ENTER to start the run ...")

def main():
    link = MotionLink(); link.start()
    cam = Camera()
    os.makedirs(C.LOG_DIR, exist_ok=True)
    log = csv.writer(open(os.path.join(C.LOG_DIR, f"run_{int(time.time())}.csv"), "w", newline=""))
    log.writerow(["t", "state", "odo", "v_meas", "phi", "v_cmd", "w_cmd", "n_cones", "lane_x", "lane_d", "bob_x"])
    try:
        t0 = time.monotonic()
        while link.latest() is None:
            if time.monotonic() - t0 > 5: sys.exit("No telemetry from the motion ESP32 (port/baud/power?).")
            time.sleep(0.05)
        while not link.latest().ok:                       # kill relay must be energised by the C3 first
            print("Motor relay open: arm the kill transmitter (release the E-stop)."); time.sleep(1)
        if link.latest().fault:
            sys.exit(f"ESP32 fault code {link.latest().fault}")
        wait_for_start()
        odo0 = link.latest().odo
        mission, tracker = Mission(), BobTracker()
        t_start, locked = time.monotonic(), False
        while True:
            frame, t = cam.read()
            tele = link.latest()
            if link.age() > C.LINK_STALE_S or tele.fault or not tele.ok:
                print("STOP: link stale / fault / kill active"); break
            if not locked and t - t_start > C.EXPOSURE_LOCK_AFTER_S:
                cam.lock_exposure(); locked = True
            odo = tele.odo - odo0
            cones, _ = detect_cones(frame)
            lane = lane_target(cones, mission.lane_w)
            bob_x = tracker.update(frame) if mission.state in (St.S4A, St.S4O, St.S4W) else None
            v, w, state = mission.update(t, odo, lane, bob_x, cones)
            link.set(v, w, 0 if state == St.STOP else 1)
            log.writerow([f"{t - t_start:.3f}", state, f"{odo:.2f}", f"{tele.v:.2f}", f"{tele.phi:.1f}", f"{v:.2f}", f"{w:.2f}",
                          len(cones), f"{lane.x_c:.2f}" if lane else "", f"{lane.d_c:.2f}" if lane else "", f"{bob_x:.0f}" if bob_x else ""])
            if state == St.STOP:
                break
    except KeyboardInterrupt:
        pass
    finally:
        link.stop(); cam.close()

if __name__ == "__main__":
    main()
