"""Pendulum-gauntlet timing: track the bob while the robot waits, fit x(t)=c+A sin(wt+p), predict a launch time."""
import math
import cv2, numpy as np
import config as C

class BobTracker:
    """Moving-object detector for a stationary camera: running-average background, largest changed blob."""
    def __init__(self):
        self.bg = None
    def update(self, bgr):
        g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (7, 7), 0).astype(np.float32)
        if self.bg is None:
            self.bg = g; return None
        diff = cv2.absdiff(g, self.bg)
        cv2.accumulateWeighted(g, self.bg, 0.01)
        m = cv2.dilate(cv2.threshold(diff, C.BOB_DIFF_THR, 255, cv2.THRESH_BINARY)[1].astype(np.uint8), None, iterations=3)
        cnts = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < C.BOB_MIN_AREA:
            return None
        x, _, w, _ = cv2.boundingRect(c)
        return x + w / 2

class PendulumPredictor:
    def __init__(self, keep_s=14.0):
        self.t, self.x, self.keep = [], [], keep_s
        self.fit = None                                   # (omega, A, p, c, rms)
    def add(self, t, x):
        if x is None:
            return
        self.t.append(t); self.x.append(x)
        while self.t and t - self.t[0] > self.keep:
            self.t.pop(0); self.x.pop(0)
    def refit(self):
        if len(self.t) < 30:
            self.fit = None; return None
        t = np.array(self.t) - self.t[0]; x = np.array(self.x)
        def solve(T):
            w = 2 * math.pi / T
            M = np.column_stack([np.sin(w * t), np.cos(w * t), np.ones_like(t)])
            sol, *_ = np.linalg.lstsq(M, x, rcond=None)
            return float(np.sqrt(np.mean((M @ sol - x) ** 2))), w, sol
        best = min((solve(T) for T in np.arange(C.BOB_T_RANGE[0], C.BOB_T_RANGE[1], 0.05)), key=lambda r: r[0])   # coarse
        T0 = 2 * math.pi / best[1]
        best = min([best] + [solve(T) for T in np.arange(T0 - 0.05, T0 + 0.051, 0.005)], key=lambda r: r[0])     # fine
        rms, w, (a, b, c0) = best
        A = math.hypot(a, b); p = math.atan2(b, a)
        span = t[-1] - t[0]
        ok = span >= 2 * (2 * math.pi / w) and A >= C.BOB_MIN_AMP_PX and rms <= 0.2 * A
        self.fit = (w, A, p, c0, rms, self.t[0]) if ok else None      # p is relative to t_ref = first sample time
        return self.fit
    @property
    def locked(self):
        return self.fit is not None
    def window_s(self):
        w = self.fit[0]
        return (math.pi - 2 * math.asin(C.BOB_MARGIN)) / w
    def next_launch(self, t_now, transit_s, standoff_travel_s):
        """Earliest launch time that keeps the whole transit inside a safe window (transit centred in it)."""
        if not self.locked:
            return None
        w, A, p, c0, rms, t_abs0 = self.fit
        win = self.window_s()
        if win < transit_s + 0.1:
            return None
        th0 = math.asin(C.BOB_MARGIN)
        if C.SAFE_SIDE == "right":
            th0 += math.pi                                  # safe when bob is in the left half: sin < -margin
        k = math.floor((w * (t_now - t_abs0) + p - th0) / (2 * math.pi)) - 1
        for _ in range(6):
            t_start = t_abs0 + (th0 + 2 * math.pi * k - p) / w
            t_go = t_start + (win - transit_s) / 2 - standoff_travel_s
            if t_go >= t_now:
                return t_go
            k += 1
        return None
    def bob_is_safe_at(self, t):
        """Predicted: is the bob in the safe half at absolute time t (for logging/tests)."""
        w, A, p, c0, rms, t_ref = self.fit
        s = math.sin(w * (t - t_ref) + p)
        return s > C.BOB_MARGIN if C.SAFE_SIDE == "left" else s < -C.BOB_MARGIN
