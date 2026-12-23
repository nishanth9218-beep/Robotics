"""Deterministic synthetic human motion generator for teleop testing and demos."""

from __future__ import annotations

import math
import numpy as np

from humanoid_teleop.types import (
    FingerCurlState,
    HumanLimbCalibration,
    HumanPoseFrame,
    Pose3D,
)

PRESET_NAMES: tuple[str, ...] = (
    "far_forward_reach",
    "squat_and_pick",
    "cross_arm_collision_test",
    "dual_arm_wave",
    "bimanual_box_carry",
)


def _quat_from_euler_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
  cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
  cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
  cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
  w = cr * cp * cy + sr * sp * sy
  x = sr * cp * cy - cr * sp * sy
  y = cr * sp * cy + sr * cp * sy
  z = cr * cp * sy - sr * sp * cy
  return np.array([w, x, y, z], dtype=np.float64)


class SyntheticHumanGenerator:
  """Generates smooth human upper-body, finger, and squat motions."""

  def __init__(
      self,
      preset: str = "far_forward_reach",
      calibration: HumanLimbCalibration | None = None,
  ) -> None:
    if preset not in PRESET_NAMES:
      raise ValueError(f"Unknown preset {preset!r}; expected one of {PRESET_NAMES}")
    self.preset = preset
    self.calibration = calibration or HumanLimbCalibration()

  def sample(self, t: float) -> HumanPoseFrame:
    c = self.calibration
    arm_reach = c.upper_arm_length + c.forearm_length
    half_sh = 0.5 * c.shoulder_width
    pelvis_z = c.standing_pelvis_height
    sh_z = pelvis_z + c.torso_height * 0.85

    squat_dz = 0.0
    torso_pitch = 0.0
    torso_roll = 0.0
    torso_yaw = 0.0
    left_finger = FingerCurlState(0.15, 0.15, 0.15, 0.15, 0.15)
    right_finger = FingerCurlState(0.15, 0.15, 0.15, 0.15, 0.15)

    # Neutral forward hands relative to pelvis
    lx = 0.25 * arm_reach
    ly = half_sh
    lz = sh_z - 0.18
    rx = 0.25 * arm_reach
    ry = -half_sh
    rz = sh_z - 0.18

    l_elbow = np.array([0.06, half_sh + 0.05, sh_z - 0.22], dtype=np.float64)
    r_elbow = np.array([0.06, -half_sh - 0.05, sh_z - 0.22], dtype=np.float64)
    l_quat = _quat_from_euler_xyz(0.0, -1.35, 0.0)
    r_quat = _quat_from_euler_xyz(0.0, -1.35, 0.0)

    if self.preset == "far_forward_reach":
      # Ramp smoothly from neutral to extreme forward reach (>0.62 m forward + torso lean)
      phase = 0.5 - 0.5 * math.cos(min(t, 3.0) * math.pi / 3.0)
      if t > 3.0:
        phase = 0.78 + 0.22 * math.cos((t - 3.0) * 1.1)
      torso_pitch = 0.30 * phase
      lx = 0.22 + 0.44 * phase
      rx = 0.22 + 0.44 * phase
      ly = half_sh * (1.0 - 0.20 * phase)
      ry = -half_sh * (1.0 - 0.20 * phase)
      lz = sh_z - 0.14 + 0.06 * math.sin(t * 1.4)
      rz = sh_z - 0.14 + 0.06 * math.sin(t * 1.4)
      l_elbow = np.array([0.22 * phase, half_sh + 0.02, sh_z - 0.16], dtype=np.float64)
      r_elbow = np.array([0.22 * phase, -half_sh - 0.02, sh_z - 0.16], dtype=np.float64)
      curl = 0.2 + 0.6 * phase
      left_finger = FingerCurlState(curl, curl, curl, curl, curl)
      right_finger = FingerCurlState(curl, curl, curl, curl, curl)

    elif self.preset == "squat_and_pick":
      cycle = (t % 6.0) / 6.0
      squat_phase = math.sin(math.pi * min(1.0, max(0.0, cycle * 1.25)))
      squat_dz = -0.24 * squat_phase
      torso_pitch = 0.18 * squat_phase
      reach = 0.34 + 0.16 * squat_phase
      lx, rx = reach, reach
      ly = 0.12
      ry = -0.12
      lz = pelvis_z + squat_dz + 0.18 - 0.18 * squat_phase
      rz = lz
      grasp = 0.90 if 0.30 < cycle < 0.75 else 0.10
      left_finger = FingerCurlState(grasp, grasp, grasp * 0.85, grasp * 0.85, grasp * 0.85)
      right_finger = FingerCurlState(grasp, grasp, grasp * 0.85, grasp * 0.85, grasp * 0.85)

    elif self.preset == "cross_arm_collision_test":
      # Deliberately commands arms to cross through torso & each other to test CBF self-collision
      s = math.sin(t * 1.6)
      lx = 0.20 + 0.05 * math.cos(t * 1.6)
      rx = 0.20 - 0.05 * math.cos(t * 1.6)
      ly = -0.12 * s
      ry = 0.12 * s
      lz = sh_z - 0.12
      rz = sh_z - 0.12
      l_elbow = np.array([0.08, 0.15, sh_z - 0.20], dtype=np.float64)
      r_elbow = np.array([0.08, -0.15, sh_z - 0.20], dtype=np.float64)

    elif self.preset == "dual_arm_wave":
      w = math.sin(t * 2.4)
      lx = 0.32
      rx = 0.32
      ly = half_sh + 0.10 * w
      ry = -half_sh - 0.10 * w
      lz = sh_z + 0.12 + 0.16 * w
      rz = sh_z + 0.12 - 0.16 * w
      torso_yaw = 0.18 * math.sin(t * 1.2)
      finger_wave = 0.5 + 0.45 * math.sin(t * 4.0)
      left_finger = FingerCurlState(
          0.3,
          0.5 + 0.4 * math.sin(t * 4.0),
          0.5 + 0.4 * math.sin(t * 4.0 + 0.5),
          0.5 + 0.4 * math.sin(t * 4.0 + 1.0),
          finger_wave,
      )
      right_finger = left_finger

    elif self.preset == "bimanual_box_carry":
      lat = 0.12 * math.sin(t * 1.5)
      torso_roll = 0.08 * math.sin(t * 1.5)
      lx, rx = 0.36, 0.36
      ly = 0.14 + lat
      ry = -0.14 + lat
      lz = pelvis_z + 0.28 + 0.06 * math.cos(t * 1.5)
      rz = lz
      left_finger = FingerCurlState(0.55, 0.60, 0.60, 0.60, 0.55)
      right_finger = FingerCurlState(0.55, 0.60, 0.60, 0.60, 0.55)

    pelvis_pos = np.array([0.0, 0.0, pelvis_z + squat_dz], dtype=np.float64)
    chest_pos = np.array(
        [0.12 * math.sin(torso_pitch), 0.0, pelvis_z + squat_dz + c.torso_height * 0.7],
        dtype=np.float64,
    )
    head_pos = chest_pos + np.array([0.05 * math.sin(torso_pitch), 0.0, 0.25], dtype=np.float64)

    return HumanPoseFrame(
        timestamp_s=t,
        head=Pose3D(head_pos, _quat_from_euler_xyz(torso_roll, torso_pitch, torso_yaw)),
        pelvis=Pose3D(pelvis_pos, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)),
        chest=Pose3D(chest_pos, _quat_from_euler_xyz(torso_roll, torso_pitch, torso_yaw)),
        left_hand=Pose3D(np.array([lx, ly, lz], dtype=np.float64), l_quat),
        right_hand=Pose3D(np.array([rx, ry, rz], dtype=np.float64), r_quat),
        left_elbow_pos=l_elbow,
        right_elbow_pos=r_elbow,
        left_fingers=left_finger,
        right_fingers=right_finger,
        calibration=c,
        source="synthetic",
        squat_delta_z=squat_dz,
        torso_lean_pitch=torso_pitch,
        torso_lean_roll=torso_roll,
        torso_yaw=torso_yaw,
    )
