"""Offline checks (no hardware): python3 test_offline.py
1 protocol  2 vision on a synthetic frame  3 pendulum fit  4 full mission run against a simulated bob."""
import math, random
import numpy as np, cv2
import config as C
from link import frame, parse, xor
from vision import detect_cones, lane_target
from pendulum import PendulumPredictor
from mission import Mission, St, X_ZONE, X_CLEAR

def t_protocol():
    body = "T,1234,12.345,0.812,-3.20,1.5,0.3,100,-90,1,0"
    assert parse(frame(body)) is not None and parse(frame(body)).odo == 12.345
    bad = frame(body).replace("12.345", "12.346")
    assert parse(bad) is None
    print("1 protocol ok")

def cone(img, x, base_y, h, bgr):
    pts = np.array([[x - h // 4, base_y], [x + h // 4, base_y], [x, base_y - h]])
    cv2.fillPoly(img, [pts], bgr)

def t_vision():
    img = np.zeros((480, 640, 3), np.uint8)
    cone(img, 200, 300, 60, (0, 255, 255)); cone(img, 440, 300, 60, (0, 0, 255))        # yellow left, red right
    cv2.rectangle(img, (100, 320), (160, 380), (0, 255, 255), -1)                       # yellow BOX obstacle: must be rejected
    cones, _ = detect_cones(img)
    cols = sorted(c.color for c in cones)
    assert cols == ["red", "yellow"], cols
    lane = lane_target(cones, C.LANE_W_M)
    print(f"2 vision ok: dist {cones[0].dist:.2f} m, lane centre x={lane.x_c:+.3f} d={lane.d_c:.2f} width={lane.width:.2f} both={lane.both}")
    assert abs(lane.x_c) < 0.05 and lane.both
    # shift the pair to the right of the camera axis: target must be right (x>0)
    img2 = np.zeros_like(img); cone(img2, 300, 300, 60, (0, 255, 255)); cone(img2, 540, 300, 60, (0, 0, 255))
    l2 = lane_target(detect_cones(img2)[0], C.LANE_W_M); assert l2.x_c > 0.3, l2
    one = np.zeros_like(img); cone(one, 440, 300, 60, (0, 0, 255))                       # only red visible: centre = red - W/2
    l3 = lane_target(detect_cones(one)[0], 1.35); print(f"   one-sided: x_c={l3.x_c:+.2f}"); assert l3.x_c < 0.2 and not l3.both

def bob(t, T=2.46, A=150, c=320, ph=0.7):
    return c + A * math.sin(2 * math.pi * t / T + ph)

def t_pendulum():
    p = PendulumPredictor(); random.seed(1)
    t = 100.0
    while t < 108:
        p.add(t, bob(t) + random.gauss(0, 4)); t += 1 / 30
    p.refit(); assert p.locked
    T = 2 * math.pi / p.fit[0]; print(f"3 pendulum ok: fitted T={T:.3f}s (true 2.46), A={p.fit[1]:.0f}px (true 150)")
    assert abs(T - 2.46) < 0.05

def t_mission():
    """Closed loop with a simulated robot (accel-limited speed tracking) and a simulated bob. Checks the robot is inside the danger zone only while the bob is on the far side."""
    m = Mission(); odo = 0.0; v = 0.0; t = 0.0; dt = 1 / 30
    states = []; t_in = t_out = None; random.seed(2)
    lane_true = C.LANE_W_M
    while m.state != St.STOP and t < 400:
        from vision import Lane
        lane = Lane(random.gauss(0, 0.03), 2.5, True, lane_true)
        bx = bob(t - C.CAM_LATENCY_S) + random.gauss(0, 3) if m.state in (St.S4A, St.S4O, St.S4W) else None
        cmd_v, w, st = m.update(t, odo, lane, bx)
        if not states or states[-1][1] != st: states.append((round(t, 1), st, round(odo, 1)))
        v += max(-C.ACC_LIM * dt, min(C.ACC_LIM * dt, cmd_v - v)); odo += v * dt; t += dt
        if odo >= X_ZONE and t_in is None: t_in = t
        if odo >= X_ZONE + C.DANGER_LEN_M and t_out is None: t_out = t
    for s in states: print("   ", s)
    assert m.state == St.STOP, m.state
    # bob must be on the safe side (right half, x > centre + margin*A) for the whole time the robot is in the danger zone
    ts = np.arange(t_in, t_out, 0.01)
    worst = min(math.sin(2 * math.pi * x / 2.46 + 0.7) for x in ts)
    print(f"4 mission ok: total {t:.1f}s, in danger zone {t_in:.2f}-{t_out:.2f}s ({t_out - t_in:.2f}s), min sin(bob)={worst:.3f} (must be > {C.BOB_MARGIN})")
    assert worst > C.BOB_MARGIN

def t_turn_and_plow():
    from vision import Cone, Lane
    m = Mission()
    ahead = [Cone("yellow", 320, 300, 30, 80, 2.0, 0.0), Cone("red", 520, 300, 20, 40, 4.5, 1.0)]      # yellow dead ahead, red far away
    gate = [Cone("yellow", 200, 300, 30, 60, 2.0, -0.6), Cone("red", 440, 300, 30, 60, 2.0, 0.6)]      # normal gate: must NOT trigger
    v, w, st = m.update(1.0, 5.0, Lane(0, 2, True, 1.2), None, gate); assert st == St.S1 and v == C.V_S1, (v, st)
    v, w, st = m.update(2.0, 8.0, Lane(0.4, 2, False), None, ahead)
    assert st == St.S1T and v == C.V_TURN and w < 0, (v, w, st)                                      # slows, yaws RIGHT
    v, w, st = m.update(2.6, 8.5, Lane(0, 2, True, 1.2), None, gate)
    assert st == St.S1 and m.turned, st
    v, w, st = m.update(2.7, 9.0, Lane(0, 2, True, 1.2), None, ahead); assert st == St.S1, "turn must fire only once"
    # plowing zone: lane hidden by obstacles -> keep plowing speed straight, then stop after LOST_MAX_M_S3
    m = Mission(); m.state = St.S3
    v, w, st = m.update(0, 40.0, None, None, []); assert v == C.V_S3 and w == 0, v
    v, w, st = m.update(1, 40.0 + C.LOST_MAX_M_S3 + 0.1, None, None, []); assert v == 0.0
    print("5 turn + plowing ok: gate ignored, yellow-ahead turns right once, S3 keeps plowing speed when cones are hidden")

if __name__ == "__main__":
    t_protocol(); t_vision(); t_pendulum(); t_mission(); t_turn_and_plow(); print("ALL OFFLINE TESTS PASSED")
