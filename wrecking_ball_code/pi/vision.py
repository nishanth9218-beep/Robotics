"""Camera + HSV cone detection + lane estimation."""
import math, time
from dataclasses import dataclass
import cv2, numpy as np
import config as C

@dataclass
class Cone:
    color: str; cx: float; cy: float; w: int; h: int; dist: float; lat: float   # lat: metres, + = right of the camera axis

@dataclass
class Lane:
    x_c: float; d_c: float; both: bool; width: float = None   # lane-centre point: lateral offset and range (m)

class Camera:
    """Picamera2 on the robot. Pass an ndarray as `source` to replay a fixed image in tests."""
    def __init__(self, source=None):
        self.pc = None; self.img = source
        if source is None:
            from picamera2 import Picamera2
            self.pc = Picamera2()
            cfg = self.pc.create_video_configuration(
                main={"size": (C.FRAME_W, C.FRAME_H), "format": "RGB888"},      # numpy layout is BGR, what OpenCV wants
                controls={"FrameRate": 30, "AfMode": 0, "LensPosition": 0.0})   # manual focus at infinity
            self.pc.configure(cfg); self.pc.start(); time.sleep(0.5)

    def read(self):
        if self.img is not None:
            return self.img.copy(), time.monotonic()
        return self.pc.capture_array("main"), time.monotonic()

    def lock_exposure(self):
        """Freeze exposure and white balance at what auto-exposure settled on (call a few seconds into S1)."""
        if self.pc is None:
            return
        md = self.pc.capture_metadata()
        self.pc.set_controls({"AeEnable": False, "AwbEnable": False, "ExposureTime": md["ExposureTime"],
                              "AnalogueGain": md["AnalogueGain"], "ColourGains": md["ColourGains"]})

    def close(self):
        if self.pc:
            self.pc.stop()

_K5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

def colour_masks(bgr):
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    out = {}
    for name, ranges in (("red", C.HSV_RED), ("yellow", C.HSV_YELLOW)):
        m = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        m[:, C.SEAM_X0:C.SEAM_X1] = 0
        if C.ROI_Y0:
            m[:C.ROI_Y0] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _K5)
        out[name] = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _K5)
    return out

def detect_cones(bgr):
    """Returns (cones, masks). Only red/yellow blobs of cone-like shape are kept; boxes and foam are rejected."""
    W = bgr.shape[1]
    f = (W / 2) / math.tan(math.radians(C.HFOV_DEG / 2))
    masks = colour_masks(bgr)
    cones = []
    for name, m in masks.items():
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]:
            x, y, w, h = cv2.boundingRect(c)
            if h < C.MIN_CONE_H_PX or w == 0:
                continue
            if not (C.ASPECT_MIN <= h / w <= C.ASPECT_MAX):
                continue
            if cv2.contourArea(c) / (w * h) < C.FILL_MIN:
                continue
            dist = f * C.CONE_H_M / h
            cx = x + w / 2
            cones.append(Cone(name, cx, y + h / 2, w, h, dist, (cx - W / 2) / f * dist))
    return cones, masks

def lane_target(cones, lane_w):
    """Lane-centre point from the nearest red/yellow pair; one-sided fallback uses the (calibrated) lane width."""
    reds = sorted((c for c in cones if c.color == "red"), key=lambda c: c.dist)
    yels = sorted((c for c in cones if c.color == "yellow"), key=lambda c: c.dist)
    best = None
    for r in reds[:3]:
        for y in yels[:3]:
            if abs(r.dist - y.dist) <= C.PAIR_DIST_TOL_M and r.lat > y.lat:
                score = r.dist + y.dist
                if best is None or score < best[0]:
                    best = (score, r, y)
    if best:
        _, r, y = best
        return Lane((r.lat + y.lat) / 2, (r.dist + y.dist) / 2, True, r.lat - y.lat)
    if reds and (not yels or reds[0].dist <= yels[0].dist):       # red = right boundary
        return Lane(reds[0].lat - lane_w / 2, reds[0].dist, False)
    if yels:                                                      # yellow = left boundary
        return Lane(yels[0].lat + lane_w / 2, yels[0].dist, False)
    return None

class Kalman1D:
    def __init__(self, q=0.02, r=0.05):
        self.x = None; self.p = 1.0; self.q = q; self.r = r
    def update(self, z):
        if self.x is None:
            self.x, self.p = z, self.r
            return z
        self.p += self.q
        k = self.p / (self.p + self.r)
        self.x += k * (z - self.x); self.p *= (1 - k)
        return self.x
    def reset(self):
        self.x = None

def annotate(bgr, cones, lane=None):
    out = bgr.copy()
    for c in cones:
        col = (0, 0, 255) if c.color == "red" else (0, 255, 255)
        cv2.rectangle(out, (int(c.cx - c.w / 2), int(c.cy - c.h / 2)), (int(c.cx + c.w / 2), int(c.cy + c.h / 2)), col, 2)
        cv2.putText(out, f"{c.dist:.1f}m", (int(c.cx - 20), int(c.cy - c.h / 2 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    if lane:
        f = (bgr.shape[1] / 2) / math.tan(math.radians(C.HFOV_DEG / 2))
        px = int(bgr.shape[1] / 2 + lane.x_c / lane.d_c * f)
        cv2.circle(out, (px, bgr.shape[0] // 2), 8, (0, 255, 0), -1)
    return out
