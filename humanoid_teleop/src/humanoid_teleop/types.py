"""Canonical data contracts for the Humanoid Teleoperation Pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal
import numpy as np


@dataclass(frozen=True)
class Pose3D:
  """6-DoF rigid body pose in meters and wxyz unit quaternion."""

  position: np.ndarray  # shape (3,) float64
  quaternion: np.ndarray = field(
      default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
  )  # wxyz

  @staticmethod
  def identity() -> "Pose3D":
    return Pose3D(
        position=np.zeros(3, dtype=np.float64),
        quaternion=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
    )


@dataclass(frozen=True)
class FingerCurlState:
  """Normalized [0.0=open, 1.0=closed] finger curl targets per hand."""

  thumb: float = 0.15
  index: float = 0.15
  middle: float = 0.15
  ring: float = 0.15
  pinky: float = 0.15

  def as_array(self) -> np.ndarray:
    return np.array(
        [self.thumb, self.index, self.middle, self.ring, self.pinky],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class HumanLimbCalibration:
  """Measured operator segment lengths (meters) for morphology-aware scaling."""

  shoulder_width: float = 0.43
  upper_arm_length: float = 0.30
  forearm_length: float = 0.27
  torso_height: float = 0.45
  standing_pelvis_height: float = 0.92


@dataclass(frozen=True)
class HumanPoseFrame:
  """Unified human teleoperation observation across Quest 3, Webcam, and Synthetic."""

  timestamp_s: float
  head: Pose3D
  pelvis: Pose3D
  chest: Pose3D
  left_hand: Pose3D
  right_hand: Pose3D
  left_elbow_pos: np.ndarray  # shape (3,)
  right_elbow_pos: np.ndarray  # shape (3,)
  left_fingers: FingerCurlState = field(default_factory=FingerCurlState)
  right_fingers: FingerCurlState = field(default_factory=FingerCurlState)
  calibration: HumanLimbCalibration = field(default_factory=HumanLimbCalibration)
  source: Literal["synthetic", "quest3_webxr", "webcam"] = "synthetic"
  squat_delta_z: float = 0.0
  torso_lean_pitch: float = 0.0
  torso_lean_roll: float = 0.0
  torso_yaw: float = 0.0


@dataclass(frozen=True)
class RetargetedTargets:
  """Output of kinematic retargeter before/after Whole-Body QP balance."""

  q_des_joints: np.ndarray  # shape (51,) joint targets
  left_wrist_target: np.ndarray  # shape (3,)
  right_wrist_target: np.ndarray  # shape (3,)
  desired_com_z: float
  min_self_collision_dist_m: float
  retarget_latency_ms: float
  self_collision_active: bool = False


@dataclass(frozen=True)
class PipelineTelemetry:
  """Real-time control loop & stability diagnostics (< 25 ms SLA)."""

  timestamp_s: float
  total_latency_ms: float
  retarget_latency_ms: float
  balance_qp_latency_ms: float
  physics_step_ms: float
  com_xy: np.ndarray  # shape (2,)
  zmp_xy: np.ndarray  # shape (2,)
  capture_point_xy: np.ndarray  # shape (2,)
  support_margin_m: float
  min_self_collision_dist_m: float
  left_wrist_err_m: float
  right_wrist_err_m: float
  is_balanced: bool
  balance_qp_enabled: bool
  self_collision_enabled: bool
