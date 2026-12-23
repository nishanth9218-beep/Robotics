"""Single-webcam upper-body & finger tracker with MediaPipe Tasks + One-Euro smoothing."""

from __future__ import annotations

import math
import pathlib
import threading
import time
import numpy as np

from humanoid_teleop.types import (
    FingerCurlState,
    HumanLimbCalibration,
    HumanPoseFrame,
    Pose3D,
)


class OneEuroFilter:
  """Low-latency adaptive smoothing filter for noisy webcam/VR keypoints."""

  def __init__(
      self,
      min_cutoff: float = 1.5,
      beta: float = 0.03,
      d_cutoff: float = 1.0,
  ) -> None:
    self.min_cutoff = min_cutoff
    self.beta = beta
    self.d_cutoff = d_cutoff
    self._x_prev: np.ndarray | None = None
    self._dx_prev: np.ndarray | None = None
    self._t_prev: float | None = None

  @staticmethod
  def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / max(dt, 1e-4))

  def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if self._x_prev is None or self._t_prev is None:
      self._x_prev = x.copy()
      self._dx_prev = np.zeros_like(x)
      self._t_prev = t
      return x.copy()

    dt = max(t - self._t_prev, 1e-4)
    dx = (x - self._x_prev) / dt
    a_d = self._alpha(self.d_cutoff, dt)
    dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
    cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
    a = self._alpha(cutoff, dt)
    x_hat = a * x + (1.0 - a) * self._x_prev

    self._x_prev = x_hat
    self._dx_prev = dx_hat
    self._t_prev = t
    return x_hat.copy()


def _compute_hand_curl(hand_landmarks: np.ndarray | None) -> FingerCurlState:
  """Computes normalized [0, 1] curls from 21x3 MediaPipe hand landmarks."""
  if hand_landmarks is None or len(hand_landmarks) < 21:
    return FingerCurlState()

  wrist = hand_landmarks[0]
  mcp_mid = hand_landmarks[9]
  palm_scale = max(float(np.linalg.norm(mcp_mid - wrist)), 1e-3)

  def curl_ratio(tip_idx: int, mcp_idx: int) -> float:
    dist_tip = float(np.linalg.norm(hand_landmarks[tip_idx] - wrist)) / palm_scale
    dist_mcp = float(np.linalg.norm(hand_landmarks[mcp_idx] - wrist)) / palm_scale
    # Extended finger tip is ~1.9x palm_scale from wrist; curled is ~0.85x
    raw = (1.90 - dist_tip) / max(1.90 - 0.85 * dist_mcp, 0.4)
    return float(np.clip(raw, 0.0, 1.0))

  # Thumb distance relative to pinky MCP (index 17)
  thumb_reach = float(np.linalg.norm(hand_landmarks[4] - hand_landmarks[17])) / palm_scale
  thumb_curl = float(np.clip((1.35 - thumb_reach) / 0.85, 0.0, 1.0))

  return FingerCurlState(
      thumb=thumb_curl,
      index=curl_ratio(8, 5),
      middle=curl_ratio(12, 9),
      ring=curl_ratio(16, 13),
      pinky=curl_ratio(20, 17),
  )


def landmarks_to_human_pose(
    pose_world_landmarks: np.ndarray,
    left_hand_landmarks: np.ndarray | None = None,
    right_hand_landmarks: np.ndarray | None = None,
    timestamp_s: float | None = None,
    standing_hip_y_ref: float | None = None,
) -> HumanPoseFrame:
  """Converts 33x3 MediaPipe world pose landmarks into a canonical HumanPoseFrame.

  MediaPipe world coordinates: +X right, +Y down, +Z away from camera (depth).
  Converted to MuJoCo human frame (+X forward toward camera, +Y left, +Z up):
    x_mj = -z_mp, y_mj = -x_mp, z_mj = -y_mp.
  """
  pts = np.asarray(pose_world_landmarks, dtype=np.float64)
  if pts.shape[0] < 25:
    raise ValueError(f"Expected >= 25 pose landmarks, got {pts.shape}")

  def mp_to_mj(p: np.ndarray) -> np.ndarray:
    return np.array([-p[2], -p[0], -p[1]], dtype=np.float64)

  nose = mp_to_mj(pts[0])
  l_sh = mp_to_mj(pts[11])
  r_sh = mp_to_mj(pts[12])
  l_el = mp_to_mj(pts[13])
  r_el = mp_to_mj(pts[14])
  l_wr = mp_to_mj(pts[15])
  r_wr = mp_to_mj(pts[16])
  l_hip = mp_to_mj(pts[23])
  r_hip = mp_to_mj(pts[24])

  pelvis_mid = 0.5 * (l_hip + r_hip)
  sh_mid = 0.5 * (l_sh + r_sh)

  # Anchor pelvis at nominal standing height 0.92 m plus vertical squat offset
  squat_dz = 0.0 if standing_hip_y_ref is None else float(np.clip(pelvis_mid[2] - standing_hip_y_ref, -0.35, 0.10))
  pelvis_origin = np.array([0.0, 0.0, 0.92 + squat_dz], dtype=np.float64)
  shift = pelvis_origin - pelvis_mid

  l_sh_mj = l_sh + shift
  r_sh_mj = r_sh + shift
  l_el_mj = l_el + shift
  r_el_mj = r_el + shift
  l_wr_mj = l_wr + shift
  r_wr_mj = r_wr + shift
  sh_mid_mj = sh_mid + shift
  head_mj = nose + shift

  # Measure operator limb lengths from landmarks
  sh_width = float(np.clip(np.linalg.norm(l_sh - r_sh), 0.28, 0.60))
  uarm_len = float(
      np.clip(
          0.5 * (np.linalg.norm(l_el - l_sh) + np.linalg.norm(r_el - r_sh)),
          0.20,
          0.42,
      )
  )
  farm_len = float(
      np.clip(
          0.5 * (np.linalg.norm(l_wr - l_el) + np.linalg.norm(r_wr - r_el)),
          0.18,
          0.38,
      )
  )
  torso_h = float(np.clip(np.linalg.norm(sh_mid - pelvis_mid), 0.32, 0.62))

  spine = sh_mid - pelvis_mid
  torso_pitch = float(np.clip(math.atan2(spine[0], max(spine[2], 0.1)), -0.45, 0.70))
  torso_roll = float(np.clip(math.atan2(-spine[1], max(spine[2], 0.1)), -0.35, 0.35))
  sh_vec = l_sh - r_sh
  torso_yaw = float(np.clip(math.atan2(-sh_vec[0], max(sh_vec[1], 0.1)), -0.70, 0.70))

  return HumanPoseFrame(
      timestamp_s=timestamp_s if timestamp_s is not None else time.monotonic(),
      head=Pose3D(head_mj),
      pelvis=Pose3D(pelvis_origin),
      chest=Pose3D(sh_mid_mj),
      left_hand=Pose3D(l_wr_mj, np.array([0.7071, 0.0, -0.7071, 0.0], dtype=np.float64)),
      right_hand=Pose3D(r_wr_mj, np.array([0.7071, 0.0, -0.7071, 0.0], dtype=np.float64)),
      left_elbow_pos=l_el_mj,
      right_elbow_pos=r_el_mj,
      left_fingers=_compute_hand_curl(left_hand_landmarks),
      right_fingers=_compute_hand_curl(right_hand_landmarks),
      calibration=HumanLimbCalibration(
          shoulder_width=sh_width,
          upper_arm_length=uarm_len,
          forearm_length=farm_len,
          torso_height=torso_h,
          standing_pelvis_height=0.92,
      ),
      source="webcam",
      squat_delta_z=squat_dz,
      torso_lean_pitch=torso_pitch,
      torso_lean_roll=torso_roll,
      torso_yaw=torso_yaw,
  )


class WebcamPoseTracker:
  """Background single-webcam RGB tracker using OpenCV + MediaPipe Tasks."""

  def __init__(
      self,
      camera_index: int = 0,
      pose_model_path: str | pathlib.Path | None = None,
      hand_model_path: str | pathlib.Path | None = None,
  ) -> None:
    self.camera_index = camera_index
    self.pose_model_path = pathlib.Path(pose_model_path) if pose_model_path else None
    self.hand_model_path = pathlib.Path(hand_model_path) if hand_model_path else None
    self._lock = threading.Lock()
    self._latest_frame: HumanPoseFrame | None = None
    self._status: str = "idle"
    self._stop_flag = threading.Event()
    self._thread: threading.Thread | None = None
    self._l_filter = OneEuroFilter(min_cutoff=1.8, beta=0.04)
    self._r_filter = OneEuroFilter(min_cutoff=1.8, beta=0.04)

  @property
  def status(self) -> str:
    with self._lock:
      return self._status

  def get_latest_frame(self) -> HumanPoseFrame | None:
    with self._lock:
      return self._latest_frame

  def start(self) -> None:
    if self._thread is not None and self._thread.is_alive():
      return
    self._stop_flag.clear()
    self._thread = threading.Thread(target=self._run, daemon=True)
    self._thread.start()

  def stop(self) -> None:
    self._stop_flag.set()
    if self._thread is not None:
      self._thread.join(timeout=2.0)
      self._thread = None

  def _run(self) -> None:
    import cv2
    import mediapipe as mp

    if not self.pose_model_path or not self.pose_model_path.exists():
      with self._lock:
        self._status = (
            "PoseLandmarker .task bundle not configured; pass pose_model_path or use synthetic/Quest3"
        )
      return

    cap = cv2.VideoCapture(self.camera_index)
    if not cap.isOpened():
      with self._lock:
        self._status = f"Camera {self.camera_index} unavailable"
      return

    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(self.pose_model_path)),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
    )

    hand_landmarker = None
    if self.hand_model_path and self.hand_model_path.exists():
      HandLandmarker = mp.tasks.vision.HandLandmarker
      HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
      hand_landmarker = HandLandmarker.create_from_options(
          HandLandmarkerOptions(
              base_options=BaseOptions(model_asset_path=str(self.hand_model_path)),
              running_mode=VisionRunningMode.VIDEO,
              num_hands=2,
          )
      )

    with PoseLandmarker.create_from_options(options) as pose_lm:
      with self._lock:
        self._status = "streaming"
      standing_ref: float | None = None
      while not self._stop_flag.is_set():
        ok, bgr = cap.read()
        if not ok:
          time.sleep(0.01)
          continue
        ts_ms = int(time.monotonic() * 1000.0)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        pose_res = pose_lm.detect_for_video(mp_img, ts_ms)
        if not pose_res.pose_world_landmarks:
          continue
        lm = np.array([[p.x, p.y, p.z] for p in pose_res.pose_world_landmarks[0]], dtype=np.float64)
        l_hand_lm = None
        r_hand_lm = None
        if hand_landmarker is not None:
          h_res = hand_landmarker.detect_for_video(mp_img, ts_ms)
          for idx, handed in enumerate(h_res.handedness):
            label = handed[0].category_name.lower()
            pts = np.array([[p.x, p.y, p.z] for p in h_res.hand_world_landmarks[idx]], dtype=np.float64)
            if "left" in label:
              l_hand_lm = pts
            else:
              r_hand_lm = pts
        if standing_ref is None:
          standing_ref = float(-0.5 * (lm[23, 1] + lm[24, 1]))
        frame = landmarks_to_human_pose(
            lm,
            left_hand_landmarks=l_hand_lm,
            right_hand_landmarks=r_hand_lm,
            timestamp_s=ts_ms / 1000.0,
            standing_hip_y_ref=standing_ref,
        )
        t_now = frame.timestamp_s
        lh_sm = self._l_filter(frame.left_hand.position, t_now)
        rh_sm = self._r_filter(frame.right_hand.position, t_now)
        frame = HumanPoseFrame(
            timestamp_s=frame.timestamp_s,
            head=frame.head,
            pelvis=frame.pelvis,
            chest=frame.chest,
            left_hand=Pose3D(lh_sm, frame.left_hand.quaternion),
            right_hand=Pose3D(rh_sm, frame.right_hand.quaternion),
            left_elbow_pos=frame.left_elbow_pos,
            right_elbow_pos=frame.right_elbow_pos,
            left_fingers=frame.left_fingers,
            right_fingers=frame.right_fingers,
            calibration=frame.calibration,
            source="webcam",
            squat_delta_z=frame.squat_delta_z,
            torso_lean_pitch=frame.torso_lean_pitch,
            torso_lean_roll=frame.torso_lean_roll,
            torso_yaw=frame.torso_yaw,
        )
        with self._lock:
          self._latest_frame = frame

    if hand_landmarker is not None:
      hand_landmarker.close()
    cap.release()
    with self._lock:
      self._status = "stopped"
