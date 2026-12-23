"""Shared message definitions between sim_plugin.py and viewer_plugin.py."""

from __future__ import annotations

import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class TeleopConfig(messages.Snapshot):
  """UI -> sim: live teleoperation mode, preset, and QP settings."""

  input_source: str = "synthetic"  # synthetic | quest3_webxr | webcam
  preset: str = "far_forward_reach"
  enable_balance_qp: bool = True
  enable_self_collision: bool = True
  operator_arm_scale: float = 1.0
  teleop_active: bool = True
  quest3_port: int = 8765


@dataclasses.dataclass(frozen=True)
class TeleopActionEvent(messages.Event):
  """UI -> sim: discrete actions (reset, recording, dataset export)."""

  action: str  # reset_pose | start_record | stop_record | export_datasets


@dataclasses.dataclass(frozen=True)
class TeleopTelemetrySnapshot(messages.Snapshot):
  """sim -> UI: latest-wins real-time teleoperation & stability telemetry."""

  sim_time_s: float = 0.0
  total_latency_ms: float = 0.0
  retarget_latency_ms: float = 0.0
  balance_qp_latency_ms: float = 0.0
  support_margin_m: float = 0.0
  min_self_dist_m: float = 0.0
  left_wrist_err_m: float = 0.0
  right_wrist_err_m: float = 0.0
  is_balanced: bool = True
  com_xy: tuple[float, float] = (0.0, 0.0)
  zmp_xy: tuple[float, float] = (0.0, 0.0)
  capture_point_xy: tuple[float, float] = (0.0, 0.0)
  left_wrist_target: tuple[float, float, float] = (0.25, 0.21, 1.05)
  right_wrist_target: tuple[float, float, float] = (0.25, -0.21, 1.05)
  is_recording: bool = False
  active_frames: int = 0
  saved_episodes: int = 0
  quest3_clients: int = 0
  quest3_packets: int = 0
  webcam_status: str = "idle"
  last_export_msg: str = ""
