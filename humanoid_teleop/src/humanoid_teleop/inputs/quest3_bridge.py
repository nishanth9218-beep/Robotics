"""Meta Quest 3 WebXR / OpenXR WebSocket bridge for real-time teleoperation."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any
import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_teleop.types import (
    FingerCurlState,
    HumanLimbCalibration,
    HumanPoseFrame,
    Pose3D,
)

# WebXR uses right-handed Y-up (+X right, +Y up, -Z forward).
# MuJoCo uses right-handed Z-up (+X forward, +Y left, +Z up).
# Mapping: x_mj = -z_xr, y_mj = -x_xr, z_mj = y_xr.
_R_MJ_FROM_XR = np.array(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


def webxr_to_mujoco_pos(xyz_xr: list[float] | np.ndarray) -> np.ndarray:
  """Converts a WebXR [x, y, z] vector into MuJoCo [x, y, z] coordinates."""
  p = np.asarray(xyz_xr, dtype=np.float64)
  return _R_MJ_FROM_XR @ p


def webxr_to_mujoco_quat(xyzw_xr: list[float] | np.ndarray) -> np.ndarray:
  """Converts a WebXR [x, y, z, w] quaternion into MuJoCo [w, x, y, z]."""
  r_xr = Rotation.from_quat(np.asarray(xyzw_xr, dtype=np.float64))
  r_mj = Rotation.from_matrix(_R_MJ_FROM_XR @ r_xr.as_matrix() @ _R_MJ_FROM_XR.T)
  xyzw_mj = r_mj.as_quat()
  return np.array([xyzw_mj[3], xyzw_mj[0], xyzw_mj[1], xyzw_mj[2]], dtype=np.float64)


def _finger_from_dict(d: dict[str, Any] | None) -> FingerCurlState:
  if not d:
    return FingerCurlState()
  return FingerCurlState(
      thumb=float(np.clip(d.get("thumb", 0.15), 0.0, 1.0)),
      index=float(np.clip(d.get("index", 0.15), 0.0, 1.0)),
      middle=float(np.clip(d.get("middle", 0.15), 0.0, 1.0)),
      ring=float(np.clip(d.get("ring", 0.15), 0.0, 1.0)),
      pinky=float(np.clip(d.get("pinky", 0.15), 0.0, 1.0)),
  )


def parse_quest3_packet(
    payload: dict[str, Any],
    standing_height_m: float = 1.70,
) -> HumanPoseFrame:
  """Parses a Quest 3 WebXR JSON packet into a canonical HumanPoseFrame."""
  ts = float(payload.get("timestamp_s", time.monotonic()))
  head_raw = payload.get("head", {})
  head_pos = webxr_to_mujoco_pos(head_raw.get("pos", [0.0, 1.62, 0.0]))
  head_quat = webxr_to_mujoco_quat(head_raw.get("quat", [0.0, 0.0, 0.0, 1.0]))

  # Estimate squat & torso pitch/roll/yaw from HMD relative to standing height
  nominal_head_z = standing_height_m - 0.08
  squat_dz = float(np.clip(head_pos[2] - nominal_head_z, -0.40, 0.10))
  euler_xyz = Rotation.from_quat(
      [head_quat[1], head_quat[2], head_quat[3], head_quat[0]]
  ).as_euler("xyz")
  torso_pitch = float(np.clip(head_pos[0] * 0.9, -0.45, 0.70))
  torso_roll = float(np.clip(euler_xyz[0] * 0.5, -0.35, 0.35))
  torso_yaw = float(np.clip(euler_xyz[2] * 0.5, -0.70, 0.70))

  lh_raw = payload.get("left_hand", {})
  rh_raw = payload.get("right_hand", {})
  lh_pos = webxr_to_mujoco_pos(lh_raw.get("pos", [-0.21, 1.15, -0.32]))
  rh_pos = webxr_to_mujoco_pos(rh_raw.get("pos", [0.21, 1.15, -0.32]))
  lh_quat = webxr_to_mujoco_quat(lh_raw.get("quat", [0.0, 0.0, 0.0, 1.0]))
  rh_quat = webxr_to_mujoco_quat(rh_raw.get("quat", [0.0, 0.0, 0.0, 1.0]))

  pelvis_z = 0.92 + squat_dz
  pelvis_pos = np.array([0.0, 0.0, pelvis_z], dtype=np.float64)
  chest_pos = np.array([head_pos[0] * 0.5, head_pos[1] * 0.5, pelvis_z + 0.34], dtype=np.float64)

  # Estimate elbow positions slightly behind/outside wrists if not provided by body tracking
  l_elbow = (
      webxr_to_mujoco_pos(payload["left_elbow"])
      if "left_elbow" in payload
      else np.array([lh_pos[0] * 0.4, 0.24, chest_pos[2] - 0.14], dtype=np.float64)
  )
  r_elbow = (
      webxr_to_mujoco_pos(payload["right_elbow"])
      if "right_elbow" in payload
      else np.array([rh_pos[0] * 0.4, -0.24, chest_pos[2] - 0.14], dtype=np.float64)
  )

  calib_raw = payload.get("calibration", {})
  calib = HumanLimbCalibration(
      shoulder_width=float(calib_raw.get("shoulder_width", 0.43)),
      upper_arm_length=float(calib_raw.get("upper_arm_length", 0.30)),
      forearm_length=float(calib_raw.get("forearm_length", 0.27)),
      torso_height=float(calib_raw.get("torso_height", 0.45)),
      standing_pelvis_height=float(calib_raw.get("standing_pelvis_height", 0.92)),
  )

  return HumanPoseFrame(
      timestamp_s=ts,
      head=Pose3D(head_pos, head_quat),
      pelvis=Pose3D(pelvis_pos, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)),
      chest=Pose3D(chest_pos, head_quat),
      left_hand=Pose3D(lh_pos, lh_quat),
      right_hand=Pose3D(rh_pos, rh_quat),
      left_elbow_pos=l_elbow,
      right_elbow_pos=r_elbow,
      left_fingers=_finger_from_dict(payload.get("left_fingers")),
      right_fingers=_finger_from_dict(payload.get("right_fingers")),
      calibration=calib,
      source="quest3_webxr",
      squat_delta_z=squat_dz,
      torso_lean_pitch=torso_pitch,
      torso_lean_roll=torso_roll,
      torso_yaw=torso_yaw,
  )


class Quest3WebSocketBridge:
  """Non-blocking background WebSocket receiver for Meta Quest 3 WebXR streams."""

  def __init__(self, host: str = "0.0.0.0", port: int = 8765) -> None:
    self.host = host
    self.port = port
    self._lock = threading.Lock()
    self._latest_frame: HumanPoseFrame | None = None
    self._packets_received: int = 0
    self._connected_clients: int = 0
    self._thread: threading.Thread | None = None
    self._loop: asyncio.AbstractEventLoop | None = None
    self._stop_event: asyncio.Event | None = None

  def start(self) -> None:
    if self._thread is not None and self._thread.is_alive():
      return
    self._thread = threading.Thread(target=self._run_loop, daemon=True)
    self._thread.start()

  def stop(self) -> None:
    if self._loop is not None and self._stop_event is not None:
      self._loop.call_soon_threadsafe(self._stop_event.set)
    if self._thread is not None:
      self._thread.join(timeout=2.0)
      self._thread = None

  def get_latest_frame(self) -> HumanPoseFrame | None:
    with self._lock:
      return self._latest_frame

  @property
  def stats(self) -> dict[str, int]:
    with self._lock:
      return {
          "packets_received": self._packets_received,
          "connected_clients": self._connected_clients,
      }

  def _run_loop(self) -> None:
    asyncio.run(self._serve())

  async def _serve(self) -> None:
    import websockets

    self._loop = asyncio.get_running_loop()
    self._stop_event = asyncio.Event()

    async def handler(websocket: Any) -> None:
      with self._lock:
        self._connected_clients += 1
      try:
        async for raw_msg in websocket:
          data = json.loads(raw_msg)
          frame = parse_quest3_packet(data)
          with self._lock:
            self._latest_frame = frame
            self._packets_received += 1
      except Exception:
        pass
      finally:
        with self._lock:
          self._connected_clients = max(0, self._connected_clients - 1)

    async with websockets.serve(handler, self.host, self.port):
      await self._stop_event.wait()
