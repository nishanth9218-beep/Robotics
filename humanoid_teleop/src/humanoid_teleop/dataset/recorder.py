"""Synchronized 50 Hz episode recorder for teleoperation demonstrations."""

from __future__ import annotations

from dataclasses import dataclass, field
import mujoco
import numpy as np

from humanoid_teleop.retargeting.retargeter import ALL_51_JOINTS
from humanoid_teleop.scene import detect_robot_prefix
from humanoid_teleop.types import PipelineTelemetry


@dataclass
class RecordedEpisode:
  """In-memory buffer for one teleoperation demonstration episode."""

  task_name: str
  source: str
  fps: int = 50
  joint_pos: list[np.ndarray] = field(default_factory=list)
  joint_vel: list[np.ndarray] = field(default_factory=list)
  actions: list[np.ndarray] = field(default_factory=list)
  left_wrist_pos: list[np.ndarray] = field(default_factory=list)
  right_wrist_pos: list[np.ndarray] = field(default_factory=list)
  com_xy: list[np.ndarray] = field(default_factory=list)
  zmp_xy: list[np.ndarray] = field(default_factory=list)
  support_margin_m: list[float] = field(default_factory=list)
  min_self_dist_m: list[float] = field(default_factory=list)
  latency_ms: list[float] = field(default_factory=list)
  timestamps_s: list[float] = field(default_factory=list)
  balanced_flags: list[bool] = field(default_factory=list)
  head_rgb: list[np.ndarray] = field(default_factory=list)

  @property
  def num_frames(self) -> int:
    return len(self.actions)

  @property
  def is_clean(self) -> bool:
    if not self.actions:
      return False
    return all(self.balanced_flags) and min(self.min_self_dist_m) >= -0.005


class DatasetRecorder:
  """Records clean humanoid teleoperation episodes from MuJoCo state + telemetry."""

  def __init__(
      self,
      model: mujoco.MjModel,
      fps: int = 50,
      record_head_rgb: bool = False,
      rgb_size: tuple[int, int] = (128, 128),
  ) -> None:
    self.model = model
    self.fps = fps
    self.record_head_rgb = record_head_rgb
    self.rgb_size = rgb_size
    self.prefix = detect_robot_prefix(model)

    self.qpos_idx = np.array(
        [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.prefix}{j}")] for j in ALL_51_JOINTS],
        dtype=np.int32,
    )
    self.dof_idx = np.array(
        [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.prefix}{j}")] for j in ALL_51_JOINTS],
        dtype=np.int32,
    )
    self.act_idx = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{self.prefix}{j}_act") for j in ALL_51_JOINTS],
        dtype=np.int32,
    )
    self.sid_lw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{self.prefix}left_wrist_site")
    self.sid_rw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{self.prefix}right_wrist_site")

    self._renderer: mujoco.Renderer | None = None
    if record_head_rgb:
      self._renderer = mujoco.Renderer(model, height=rgb_size[0], width=rgb_size[1])

    self._active: RecordedEpisode | None = None
    self.episodes: list[RecordedEpisode] = []

  def start_episode(self, task_name: str, source: str = "synthetic") -> None:
    self._active = RecordedEpisode(task_name=task_name, source=source, fps=self.fps)

  def record_step(self, data: mujoco.MjData, telemetry: PipelineTelemetry) -> None:
    if self._active is None:
      return
    ep = self._active
    ep.joint_pos.append(data.qpos[self.qpos_idx].copy())
    ep.joint_vel.append(data.qvel[self.dof_idx].copy())
    ep.actions.append(data.ctrl[self.act_idx].copy())
    ep.left_wrist_pos.append(data.site_xpos[self.sid_lw].copy())
    ep.right_wrist_pos.append(data.site_xpos[self.sid_rw].copy())
    ep.com_xy.append(telemetry.com_xy.copy())
    ep.zmp_xy.append(telemetry.zmp_xy.copy())
    ep.support_margin_m.append(float(telemetry.support_margin_m))
    ep.min_self_dist_m.append(float(telemetry.min_self_collision_dist_m))
    ep.latency_ms.append(float(telemetry.total_latency_ms))
    ep.timestamps_s.append(float(telemetry.timestamp_s))
    ep.balanced_flags.append(bool(telemetry.is_balanced))

    if self._renderer is not None:
      self._renderer.update_scene(data, camera=f"{self.prefix}head_cam")
      ep.head_rgb.append(self._renderer.render().copy())

  def finish_episode(self, keep_only_clean: bool = False) -> RecordedEpisode | None:
    if self._active is None:
      return None
    ep = self._active
    self._active = None
    if ep.num_frames == 0:
      return None
    if keep_only_clean and not ep.is_clean:
      return None
    self.episodes.append(ep)
    return ep

  @property
  def is_recording(self) -> bool:
    return self._active is not None

  @property
  def active_frames(self) -> int:
    return 0 if self._active is None else self._active.num_frames

  def close(self) -> None:
    if self._renderer is not None:
      self._renderer.close()
      self._renderer = None
