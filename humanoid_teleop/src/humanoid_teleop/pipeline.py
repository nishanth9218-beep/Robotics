"""End-to-end real-time (< 25 ms) humanoid teleoperation pipeline."""

from __future__ import annotations

import time
import mujoco
import numpy as np

from humanoid_teleop.control.balance_qp import WholeBodyBalanceQP
from humanoid_teleop.retargeting.retargeter import ALL_51_JOINTS, KinematicRetargeter
from humanoid_teleop.scene import build_teleop_scene_spec, detect_robot_prefix, reset_to_standing_pose
from humanoid_teleop.types import HumanPoseFrame, PipelineTelemetry


class HumanoidTeleopPipeline:
  """Orchestrates retargeting, Whole-Body QP balance, physics, and latency SLA."""

  def __init__(
      self,
      model: mujoco.MjModel | None = None,
      data: mujoco.MjData | None = None,
      control_dt: float = 0.02,
      enable_balance_qp: bool = True,
      enable_self_collision: bool = True,
  ) -> None:
    if model is None:
      spec, _ = build_teleop_scene_spec(include_workbench=True)
      model = spec.compile()
    self.model = model
    self.data = data if data is not None else mujoco.MjData(model)
    self.control_dt = control_dt
    self.enable_balance_qp = enable_balance_qp
    self.enable_self_collision = enable_self_collision
    self.prefix = detect_robot_prefix(model)

    self.retargeter = KinematicRetargeter(model, robot_prefix=self.prefix, dt=control_dt)
    self.balance_qp = WholeBodyBalanceQP(model, robot_prefix=self.prefix, dt=control_dt)
    self.act_ids_51 = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{self.prefix}{j}_act") for j in ALL_51_JOINTS],
        dtype=np.int32,
    )
    self.sid_l_wrist = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{self.prefix}left_wrist_site")
    self.sid_r_wrist = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{self.prefix}right_wrist_site")
    self.reset()

  def reset(self) -> None:
    reset_to_standing_pose(self.model, self.data)
    self.balance_qp.reset(self.data)

  def step(self, frame: HumanPoseFrame, step_physics: bool = True) -> PipelineTelemetry:
    """Runs one 50 Hz control tick: retarget + balance QP + MuJoCo sub-steps."""
    t_start = time.perf_counter()

    retargeted = self.retargeter.solve(
        frame,
        self.data,
        enable_self_collision=self.enable_self_collision,
    )
    ctrl, qp_ms, bal_info = self.balance_qp.solve(
        self.data,
        retargeted,
        enable_balance_qp=self.enable_balance_qp,
    )

    self.data.ctrl[self.act_ids_51] = ctrl

    t_phys = time.perf_counter()
    if step_physics:
      n_substeps = max(1, int(round(self.control_dt / self.model.opt.timestep)))
      for _ in range(n_substeps):
        mujoco.mj_step(self.model, self.data)
    phys_ms = (time.perf_counter() - t_phys) * 1000.0
    total_ms = (time.perf_counter() - t_start) * 1000.0

    # Measure actual end-effector tracking error and true self-collision clearance
    l_err = float(np.linalg.norm(retargeted.left_wrist_target - self.data.site_xpos[self.sid_l_wrist]))
    r_err = float(np.linalg.norm(retargeted.right_wrist_target - self.data.site_xpos[self.sid_r_wrist]))
    min_self_dist, _ = self.retargeter.compute_min_self_distance(self.data)

    return PipelineTelemetry(
        timestamp_s=float(self.data.time),
        total_latency_ms=total_ms,
        retarget_latency_ms=retargeted.retarget_latency_ms,
        balance_qp_latency_ms=qp_ms,
        physics_step_ms=phys_ms,
        com_xy=bal_info["com_xy"],
        zmp_xy=bal_info["zmp_xy"],
        capture_point_xy=bal_info["capture_point_xy"],
        support_margin_m=float(bal_info["support_margin_m"]),
        min_self_collision_dist_m=float(min_self_dist),
        left_wrist_err_m=l_err,
        right_wrist_err_m=r_err,
        is_balanced=bool(bal_info["is_balanced"]),
        balance_qp_enabled=self.enable_balance_qp,
        self_collision_enabled=self.enable_self_collision,
    )
