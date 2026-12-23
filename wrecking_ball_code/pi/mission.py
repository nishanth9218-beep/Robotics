"""Mission state machine: pure logic (no hardware) so it can be tested offline.
update() is called once per camera frame and returns the (v, w) command for the motion ESP32."""
import math, statistics
import config as C
from vision import Kalman1D
from pendulum import PendulumPredictor

class St:
    S1 = "S1_GATES"; S1T = "S1_TURN"; S2 = "S2_RAMPS"; S3 = "S3_WRECK"
    S4A = "S4_APPROACH"; S4O = "S4_OBSERVE"; S4W = "S4_WAIT"; S4C = "S4_CROSS"
    FIN = "FINISH"; STOP = "STOP"

X_ZONE = C.X_PENDULUM - C.DANGER_LEN_M / 2          # danger zone starts here
X_STANDOFF = X_ZONE - C.STANDOFF_M                  # wait here
X_CLEAR = X_ZONE + C.DANGER_LEN_M + 0.3             # safely past the bob

def travel_time(dist, v, a):
    """Time to cover `dist` starting from rest, accelerating at a up to v."""
    d_acc = v * v / (2 * a)
    return v / a + (dist - d_acc) / v if dist >= d_acc else math.sqrt(2 * dist / a)

class Mission:
    def __init__(self):
        self.state = St.S1
        self.kal = Kalman1D()
        self.lane_w = C.LANE_W_M
        self.widths = []
        self.lost_from = None
        self.pred = PendulumPredictor()
        self.go_t = None
        self.t_observe = None
        self._n = 0
        self.t_turn = None
        self._turn_w = 0.0
        self.turned = False
        self.transit_s = C.DANGER_LEN_M / C.V_CROSS

    def _yellow_ahead(self, cones):
        """A yellow cone in front of us with no red partner at the same range: the left boundary blocks the way = a corner."""
        reds = [c for c in cones if c.color == "red"]
        for y in cones:
            if y.color != "yellow" or abs(y.lat) > C.TURN_FRONT_LAT_M or y.dist > C.TURN_TRIGGER_M:
                continue
            if not any(abs(r.dist - y.dist) <= C.PAIR_DIST_TOL_M and r.lat > y.lat for r in reds):
                return y
        return None

    def _calibrate_width(self, lane):
        if lane and lane.both and C.MIN_LANE_W <= lane.width <= C.MAX_LANE_W:
            self.widths.append(lane.width)
            if len(self.widths) >= 10:
                self.lane_w = statistics.median(self.widths[-40:])

    def _steer(self, lane, offset):
        if lane is None:
            self.kal.reset()
            return 0.0
        x = self.kal.update(lane.x_c) + offset
        d = min(max(lane.d_c, C.LOOKAHEAD_MIN_M), C.LOOKAHEAD_MAX_M)
        return max(-C.W_MAX, min(C.W_MAX, -C.K_H * math.atan2(x, d)))   # x>0 (target right) -> yaw right = negative

    def _lost(self, lane, odo, v):
        """Creep straight for LOST_MAX_M when the lane disappears, then stop and keep looking."""
        if lane is not None:
            self.lost_from = None
            return v
        if self.lost_from is None:
            self.lost_from = odo
        if self.state == St.S3:                                  # plowing zone: obstacles hide the cones, keep pushing straight
            return v if odo - self.lost_from <= C.LOST_MAX_M_S3 else 0.0
        return min(v, C.V_LOST) if odo - self.lost_from <= C.LOST_MAX_M else 0.0

    def update(self, t, odo, lane, bob_x, cones=()):
        s = self.state
        if s == St.S1:
            self._calibrate_width(lane)
        v, offset = 0.0, 0.0
        steer_active = True

        if s == St.S1:
            v = C.V_S2 if odo >= C.X_S2 - C.PRESLOW_M else C.V_S1
            if C.TURN_ENABLED and not self.turned and self._yellow_ahead(cones):     # fast until the yellow cone shows up
                self.state = St.S1T; self.t_turn = t
                v = C.V_TURN; self._turn_w = (-1.0 if C.TURN_DIR == "right" else 1.0) * C.TURN_W   # apply this very frame
            elif odo >= C.X_S2: self.state = St.S2
        elif s == St.S1T:
            v = C.V_TURN
            sign = -1.0 if C.TURN_DIR == "right" else 1.0                            # yaw right = negative
            clear = self._yellow_ahead(cones) is None
            if (clear and t - self.t_turn >= C.TURN_MIN_S) or t - self.t_turn >= C.TURN_MAX_S:
                self.state = St.S1; self.turned = True; self.kal.reset()
            if odo >= C.X_S2: self.state = St.S2
            self._turn_w = sign * C.TURN_W
        elif s == St.S2:
            v = C.V_S3 if odo >= C.X_S3 - C.PRESLOW_M else C.V_S2
            if odo >= C.X_S3: self.state = St.S3
        elif s == St.S3:
            v = C.V_APPROACH if odo >= C.X_S4 - C.PRESLOW_M else C.V_S3
            if odo >= C.X_S4: self.state = St.S4A
        elif s == St.S4A:
            offset = -C.LANE_OFFSET_M if C.SAFE_SIDE == "left" else C.LANE_OFFSET_M
            v = C.V_APPROACH if odo < X_STANDOFF - 0.5 else 0.3
            if odo >= X_STANDOFF:
                self.state = St.S4O; self.t_observe = t
        elif s in (St.S4O, St.S4W):
            offset = -C.LANE_OFFSET_M if C.SAFE_SIDE == "left" else C.LANE_OFFSET_M
            v = 0.0
            if t - self.t_observe >= C.BOB_WARMUP_S:
                self.pred.add(t - C.CAM_LATENCY_S, bob_x)
                self._n += 1
                if self._n % 3 == 0 or not self.pred.locked:      # refit every 3rd frame (cheap enough for a Pi)
                    self.pred.refit()
            if self.pred.locked:
                if self.go_t is not None and 0 <= t - self.go_t <= 0.08:      # scheduled moment reached (<= ~2 frames late): GO
                    self.state = St.S4C
                else:
                    standoff_s = travel_time(max(X_ZONE - odo, 0.2), C.V_CROSS, C.ACC_LIM)   # from where we ACTUALLY stopped
                    self.go_t = self.pred.next_launch(t, self.transit_s, standoff_s)
                    self.state = St.S4W if self.go_t is not None else St.S4O
            else:
                self.state = St.S4O; self.go_t = None
        elif s == St.S4C:
            offset = -C.LANE_OFFSET_M if C.SAFE_SIDE == "left" else C.LANE_OFFSET_M
            v = C.V_CROSS
            if odo >= X_CLEAR: self.state = St.FIN
        elif s == St.FIN:
            v = C.V_FIN
            if odo >= C.X_FINISH + C.FINISH_OVERRUN_M: self.state = St.STOP
        elif s == St.STOP:
            return 0.0, 0.0, self.state

        w = self._turn_w if self.state == St.S1T else self._steer(lane, offset)
        if self.state in (St.S1, St.S2, St.S3, St.S4A, St.FIN):    # only here is "lane lost" handled by creeping
            v = self._lost(lane, odo, v)
        if self.state in (St.S4O, St.S4W):
            w = 0.0                                                # hold still while waiting
        return v, w, self.state
