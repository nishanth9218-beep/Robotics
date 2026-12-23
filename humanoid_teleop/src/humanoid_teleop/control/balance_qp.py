"""Whole-Body QP balance optimization with LIPM Capture-Point & ZMP constraints."""

from __future__ import annotations

import math
import time
import mujoco
import numpy as np
import osqp
from scipy import sparse

from humanoid_teleop.retargeting.retargeter import (
    ALL_51_JOINTS,
    LEFT_ARM_JOINTS,
    LEG_JOINTS,
    RIGHT_ARM_JOINTS,
    WAIST_NECK_JOINTS,
)
from humanoid_teleop.types import RetargetedTargets

BODY_31_JOINTS = LEG_JOINTS + WAIST_NECK_JOINTS + LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS

FOOT_CORNER_SITES = (
    "left_foot_toe_in",
    "left_foot_toe_out",
    "left_foot_heel_in",
    "left_foot_heel_out",
    "right_foot_toe_in",
    "right_foot_toe_out",
    "right_foot_heel_in",
    "right_foot_heel_out",
)


def _prefixed(prefix: str, name: str) -> str:
  return f"{prefix}{name}" if prefix else name


def _mat_to_rotvec(r_err: np.ndarray) -> np.ndarray:
  """Small-angle SO(3) log-map from 3x3 rotation matrix error."""
  return 0.5 * np.array(
      [
          r_err[2, 1] - r_err[1, 2],
          r_err[0, 2] - r_err[2, 0],
          r_err[1, 0] - r_err[0, 1],
      ],
      dtype=np.float64,
  )


class WholeBodyBalanceQP:
  """Real-time floating-base Whole-Body QP for bipedal balance & wrist tracking.

  Solves over [dq_base(6), dq_body(31), slack_x, slack_y] (~39 vars) in ~0.5-1.5 ms:
  - Enforces LIPM Capture-Point / ZMP inside the stance support polygon
  - Anchors stance feet flat on ground via floating-base foot Jacobians
  - Preserves 6-DoF left/right wrist reach targets while counter-balancing pelvis
  - Outputs joint targets + gravity-compensation bias trim for position actuators
  """

  def __init__(
      self,
      model: mujoco.MjModel,
      robot_prefix: str = "",
      dt: float = 0.02,
      support_margin_x: float = 0.035,
      support_margin_y: float = 0.030,
  ) -> None:
    self.model = model
    self.prefix = robot_prefix
    self.dt = dt
    self.margin_x = support_margin_x
    self.margin_y = support_margin_y

    self.pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, _prefixed(robot_prefix, "pelvis"))
    self.sid_l_foot = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, _prefixed(robot_prefix, "left_foot_sole_site"))
    self.sid_r_foot = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, _prefixed(robot_prefix, "right_foot_sole_site"))
    self.sid_l_wrist = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, _prefixed(robot_prefix, "left_wrist_site"))
    self.sid_r_wrist = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, _prefixed(robot_prefix, "right_wrist_site"))
    self.foot_corner_sids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, _prefixed(robot_prefix, s))
        for s in FOOT_CORNER_SITES
    ]

    # Check if pelvis has a freejoint (floating base)
    self.has_freejoint = model.body_jntnum[self.pelvis_bid] > 0 and (
        model.jnt_type[model.body_jntadr[self.pelvis_bid]] == mujoco.mjtJoint.mjJNT_FREE
    )
    if self.has_freejoint:
      fj_id = model.body_jntadr[self.pelvis_bid]
      self.base_dof_idx = np.arange(model.jnt_dofadr[fj_id], model.jnt_dofadr[fj_id] + 6, dtype=np.int32)
    else:
      self.base_dof_idx = np.zeros(0, dtype=np.int32)

    self.body31_qpos_idx = np.array(
        [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, _prefixed(robot_prefix, j))] for j in BODY_31_JOINTS],
        dtype=np.int32,
    )
    self.body31_dof_idx = np.array(
        [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, _prefixed(robot_prefix, j))] for j in BODY_31_JOINTS],
        dtype=np.int32,
    )
    # Mapping from ALL_51_JOINTS into BODY_31_JOINTS
    name_to_51 = {name: i for i, name in enumerate(ALL_51_JOINTS)}
    self.idx_31_in_51 = np.array([name_to_51[n] for n in BODY_31_JOINTS], dtype=np.int32)

    j_ids_31 = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, _prefixed(robot_prefix, j))
        for j in BODY_31_JOINTS
    ]
    self.q_min_31 = model.jnt_range[j_ids_31, 0].copy()
    self.q_max_31 = model.jnt_range[j_ids_31, 1].copy()

    # Actuator IDs and kp gains for all 51 joints (for gravity-compensation bias trim)
    self.act_ids_51 = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, _prefixed(robot_prefix, f"{j}_act")) for j in ALL_51_JOINTS],
        dtype=np.int32,
    )
    self.all51_qpos_idx = np.array(
        [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, _prefixed(robot_prefix, j))] for j in ALL_51_JOINTS],
        dtype=np.int32,
    )
    self.all51_dof_idx = np.array(
        [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, _prefixed(robot_prefix, j))] for j in ALL_51_JOINTS],
        dtype=np.int32,
    )
    self.act_kp_51 = np.array(
        [max(float(model.actuator_gainprm[aid, 0]), 1.0) for aid in self.act_ids_51],
        dtype=np.float64,
    )

    # Combined optimization DoF indices in model.nv: [base(6), body31(31)]
    self.opt_dof_idx = np.concatenate([self.base_dof_idx, self.body31_dof_idx])
    self.n_base = len(self.base_dof_idx)
    self.n_body = len(self.body31_dof_idx)
    self.n_q = self.n_base + self.n_body

    self._init_l_foot_xy: np.ndarray | None = None
    self._init_r_foot_xy: np.ndarray | None = None
    self._q_cmd_31: np.ndarray | None = None
    self._total_weight_n = float(np.sum(model.body_mass[self.pelvis_bid :])) * 9.81
    self._jacp = np.zeros((3, model.nv), dtype=np.float64)
    self._jacr = np.zeros((3, model.nv), dtype=np.float64)
    self._jac_com = np.zeros((3, model.nv), dtype=np.float64)
    self._data_plan = mujoco.MjData(model)
    self._n_vars = self.n_q + 2
    self._n_rows = self.n_body + 2

  def reset(self, data: mujoco.MjData) -> None:
    self._init_l_foot_xy = data.site_xpos[self.sid_l_foot, :2].copy()
    self._init_r_foot_xy = data.site_xpos[self.sid_r_foot, :2].copy()
    self._q_cmd_31 = data.qpos[self.body31_qpos_idx].copy()

  def compute_balance_metrics(
      self, data: mujoco.MjData
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Returns (com_xy, zmp_xy, capture_point_xy, support_bounds_xyxy, support_margin_m)."""
    com = data.subtree_com[self.pelvis_bid].copy()
    mujoco.mj_jacSubtreeCom(self.model, data, self._jac_com, self.pelvis_bid)
    com_vel = self._jac_com @ data.qvel
    z_c = max(float(com[2]), 0.35)
    omega0 = math.sqrt(9.81 / z_c)
    cp_xy = com[:2] + com_vel[:2] / omega0

    # Approximate ZMP from inverted pendulum model: x_zmp = x_com - z_c/g * a_com
    # Use Capture Point / CoM blend as instantaneous stability indicator
    zmp_xy = com[:2] + 0.35 * (cp_xy - com[:2])

    corners = np.array([data.site_xpos[sid, :2] for sid in self.foot_corner_sids], dtype=np.float64)
    x_min, y_min = np.min(corners, axis=0)
    x_max, y_max = np.max(corners, axis=0)
    bounds = np.array([x_min, x_max, y_min, y_max], dtype=np.float64)

    margin_x = min(float(cp_xy[0] - x_min), float(x_max - cp_xy[0]))
    margin_y = min(float(cp_xy[1] - y_min), float(y_max - cp_xy[1]))
    margin = min(margin_x, margin_y)
    return com[:2].copy(), zmp_xy, cp_xy, bounds, margin

  def solve(
      self,
      data: mujoco.MjData,
      retargeted: RetargetedTargets,
      enable_balance_qp: bool = True,
  ) -> tuple[np.ndarray, float, dict[str, np.ndarray | float | bool]]:
    """Computes actuator ctrl targets (51,) with Whole-Body QP balance optimization."""
    t0 = time.perf_counter()
    if self._init_l_foot_xy is None or self._init_r_foot_xy is None:
      self.reset(data)

    com_xy, zmp_xy, cp_xy, bounds, margin = self.compute_balance_metrics(data)
    x_min, x_max, y_min, y_max = bounds
    foot_center_xy = np.array([0.5 * (x_min + x_max), 0.5 * (y_min + y_max)], dtype=np.float64)
    pelvis_z = float(data.xpos[self.pelvis_bid, 2])
    pelvis_rot = data.xmat[self.pelvis_bid].reshape(3, 3)
    is_balanced = bool(pelvis_z > 0.50 and margin > -0.025 and pelvis_rot[2, 2] > 0.70)

    if not enable_balance_qp:
      # Naive teleop without Whole-Body Balance QP: sends retargeted upper-body + nominal leg pose
      q_cmd = retargeted.q_des_joints.copy()
      ctrl = q_cmd.copy()
      qp_ms = (time.perf_counter() - t0) * 1000.0
      return ctrl, qp_ms, {
          "com_xy": com_xy,
          "zmp_xy": zmp_xy,
          "capture_point_xy": cp_xy,
          "support_margin_m": margin,
          "is_balanced": is_balanced,
      }

    # Build Whole-Body QP around current state (with desired joints anchored to smooth _q_cmd_31)
    if self._q_cmd_31 is None:
      self._q_cmd_31 = data.qpos[self.body31_qpos_idx].copy()
    self._data_plan.qpos[:] = data.qpos
    self._data_plan.qpos[self.body31_qpos_idx] = 0.25 * data.qpos[self.body31_qpos_idx] + 0.75 * self._q_cmd_31
    self._data_plan.qvel[:] = data.qvel
    mujoco.mj_forward(self.model, self._data_plan)

    n_vars = self.n_q + 2  # +2 slack variables (s_x, s_y) for guaranteed feasibility
    H = np.zeros((n_vars, n_vars), dtype=np.float64)
    g = np.zeros(n_vars, dtype=np.float64)

    def add_task(J: np.ndarray, e: np.ndarray, weight: float) -> None:
      H[: self.n_q, : self.n_q] += weight * (J.T @ J)
      g[: self.n_q] -= weight * (J.T @ e)

    # 1. Foot anchoring (position + horizontal flatness)
    for sid, xy_ref in ((self.sid_l_foot, self._init_l_foot_xy), (self.sid_r_foot, self._init_r_foot_xy)):
      mujoco.mj_jacSite(self.model, self._data_plan, self._jacp, self._jacr, sid)
      J_fp = self._jacp[:, self.opt_dof_idx]
      p_cur = self._data_plan.site_xpos[sid]
      e_fp = np.array([xy_ref[0] - p_cur[0], xy_ref[1] - p_cur[1], 0.0 - p_cur[2]], dtype=np.float64)
      add_task(J_fp, e_fp, weight=3200.0)

      # Keep foot sole horizontal (desired z-axis of site = [0, 0, 1])
      R_foot = self._data_plan.site_xmat[sid].reshape(3, 3)
      e_rot = np.cross(R_foot[:, 2], np.array([0.0, 0.0, 1.0], dtype=np.float64))
      J_fr = self._jacr[:2, self.opt_dof_idx]
      add_task(J_fr, e_rot[:2], weight=1600.0)

    # 2. Left & right wrist reach tracking (soften Cartesian pull when CBF self-collision is active)
    w_wrist = 10.0 if retargeted.self_collision_active else 260.0
    mujoco.mj_jacSite(self.model, self._data_plan, self._jacp, None, self.sid_l_wrist)
    add_task(
        self._jacp[:, self.opt_dof_idx],
        retargeted.left_wrist_target - self._data_plan.site_xpos[self.sid_l_wrist],
        weight=w_wrist,
    )
    mujoco.mj_jacSite(self.model, self._data_plan, self._jacp, None, self.sid_r_wrist)
    add_task(
        self._jacp[:, self.opt_dof_idx],
        retargeted.right_wrist_target - self._data_plan.site_xpos[self.sid_r_wrist],
        weight=w_wrist,
    )

    # 3. Pelvis height & upright orientation (roll/pitch)
    pelvis_z_plan = float(self._data_plan.xpos[self.pelvis_bid, 2])
    pelvis_rot_plan = self._data_plan.xmat[self.pelvis_bid].reshape(3, 3)
    if self.has_freejoint:
      J_pelvis_z = np.zeros((1, self.n_q), dtype=np.float64)
      J_pelvis_z[0, 2] = 1.0
      add_task(J_pelvis_z, np.array([retargeted.desired_com_z - pelvis_z_plan]), weight=420.0)

      R_err = np.eye(3) @ pelvis_rot_plan.T
      pelvis_rotvec = _mat_to_rotvec(R_err)
      J_pelvis_rp = np.zeros((2, self.n_q), dtype=np.float64)
      J_pelvis_rp[0, 3] = 1.0
      J_pelvis_rp[1, 4] = 1.0
      add_task(J_pelvis_rp, pelvis_rotvec[:2], weight=380.0)

    # 4. CoM / Capture Point centering over stance support center
    mujoco.mj_jacSubtreeCom(self.model, self._data_plan, self._jac_com, self.pelvis_bid)
    J_com_xy = self._jac_com[:2, self.opt_dof_idx]
    com_cur = self._data_plan.subtree_com[self.pelvis_bid, :2]
    com_vel = self._jac_com[:2, :] @ self._data_plan.qvel
    omega0 = math.sqrt(9.81 / max(pelvis_z_plan, 0.40))
    cp_cur = com_cur + com_vel / omega0
    e_cp = foot_center_xy - cp_cur
    add_task(J_com_xy, e_cp, weight=650.0)

    # 5. Soft joint reference tracking (waist, arms, legs)
    q_cur_31 = self._data_plan.qpos[self.body31_qpos_idx]
    q_ref_31 = retargeted.q_des_joints[self.idx_31_in_51]
    J_ref = np.zeros((self.n_body, self.n_q), dtype=np.float64)
    J_ref[:, self.n_base :] = np.eye(self.n_body)
    w_joints = np.ones(self.n_body, dtype=np.float64)
    w_joints[:12] = 4.0     # legs: flexible for balance compensation
    w_joints[12:17] = 18.0  # waist/neck
    w_joints[17:] = 65.0 if retargeted.self_collision_active else 10.0
    W_diag = np.diag(w_joints)
    H[: self.n_q, : self.n_q] += J_ref.T @ W_diag @ J_ref
    g[: self.n_q] -= J_ref.T @ (w_joints * (q_ref_31 - q_cur_31))

    # Regularization & slack penalty
    H[: self.n_q, : self.n_q] += 3.5 * np.eye(self.n_q)
    H[self.n_q :, self.n_q :] = 1.0e4 * np.eye(2)
    H = 0.5 * (H + H.T)

    # Inequality constraints:
    # A) Joint limits & step limits on body31
    q_cur_clamped = np.clip(q_cur_31, self.q_min_31, self.q_max_31)
    dq_step = 3.5 * self.dt
    lb_31 = np.minimum(0.0, np.maximum(self.q_min_31 - q_cur_clamped, -dq_step))
    ub_31 = np.maximum(0.0, np.minimum(self.q_max_31 - q_cur_clamped, dq_step))
    x_safe_min = min(x_min + self.margin_x, foot_center_xy[0] - 0.01)
    x_safe_max = max(x_max - self.margin_x, foot_center_xy[0] + 0.01)
    y_safe_min = min(y_min + self.margin_y, foot_center_xy[1] - 0.01)
    y_safe_max = max(y_max - self.margin_y, foot_center_xy[1] + 0.01)
    l_cp = np.array([x_safe_min - cp_cur[0], y_safe_min - cp_cur[1]], dtype=np.float64)
    u_cp = np.array([x_safe_max - cp_cur[0], y_safe_max - cp_cur[1]], dtype=np.float64)

    # Fast-path: solve unconstrained SPD system via Cholesky/LAPACK (~0.04 ms).
    # If solution already satisfies joint & Capture-Point bounds, it is exact KKT optimal.
    dq_unc = np.linalg.solve(H[: self.n_q, : self.n_q], -g[: self.n_q])
    dq_body_unc = dq_unc[self.n_base : self.n_q]
    cp_delta_unc = J_com_xy @ dq_unc
    if (
        np.all(dq_body_unc >= lb_31)
        and np.all(dq_body_unc <= ub_31)
        and np.all(cp_delta_unc >= l_cp)
        and np.all(cp_delta_unc <= u_cp)
    ):
      dq_31 = dq_body_unc
    else:
      A_all = np.zeros((self._n_rows, self._n_vars), dtype=np.float64)
      A_all[: self.n_body, self.n_base : self.n_q] = np.eye(self.n_body)
      A_all[self.n_body :, : self.n_q] = J_com_xy
      A_all[self.n_body, self.n_q] = 1.0
      A_all[self.n_body + 1, self.n_q + 1] = 1.0
      l_all = np.concatenate([lb_31, l_cp])
      u_all = np.concatenate([ub_31, u_cp])

      prob = osqp.OSQP()
      prob.setup(
          P=sparse.csc_matrix(np.triu(H)),
          q=g,
          A=sparse.csc_matrix(A_all),
          l=l_all,
          u=u_all,
          verbose=False,
          eps_abs=2e-4,
          eps_rel=2e-4,
          max_iter=80,
      )
      res = prob.solve()
      if res.x is not None and not np.any(np.isnan(res.x)):
        dq_31 = np.clip(res.x[self.n_base : self.n_q], lb_31, ub_31)
      else:
        dq_31 = np.zeros(self.n_body, dtype=np.float64)

    q_opt_31 = np.clip(q_cur_31 + dq_31, self.q_min_31, self.q_max_31)
    self._q_cmd_31 = q_opt_31.copy()

    # Assemble full 51-DoF command (31 body + 20 fingers)
    q_cmd_51 = retargeted.q_des_joints.copy()
    q_cmd_51[self.idx_31_in_51] = q_opt_31

    # Exact floating-base stance-GRF gravity compensation:
    # tau_eq = qfrc_bias - J_lfoot^T * f_L - J_rfoot^T * f_R
    f_foot = np.array([0.0, 0.0, 0.5 * self._total_weight_n], dtype=np.float64)
    mujoco.mj_jacSite(self.model, data, self._jacp, None, self.sid_l_foot)
    tau_grf = self._jacp[:, self.all51_dof_idx].T @ f_foot
    mujoco.mj_jacSite(self.model, data, self._jacp, None, self.sid_r_foot)
    tau_grf += self._jacp[:, self.all51_dof_idx].T @ f_foot

    tau_eq = data.qfrc_bias[self.all51_dof_idx] - tau_grf
    bias_trim = np.clip(0.85 * tau_eq / self.act_kp_51, -0.22, 0.22)
    # Zero bias trim on fingers (negligible weight)
    bias_trim[24:34] = 0.0
    bias_trim[41:51] = 0.0

    # Ankle pitch/roll Capture-Point damping feedback for crisp dynamic disturbance rejection
    cp_err_xy = foot_center_xy - cp_xy
    # left_ankle_pitch=4, left_ankle_roll=5, right_ankle_pitch=10, right_ankle_roll=11
    bias_trim[4] -= float(np.clip(1.40 * cp_err_xy[0], -0.18, 0.18))
    bias_trim[10] -= float(np.clip(1.40 * cp_err_xy[0], -0.18, 0.18))
    bias_trim[5] -= float(np.clip(1.10 * cp_err_xy[1], -0.12, 0.12))
    bias_trim[11] -= float(np.clip(1.10 * cp_err_xy[1], -0.12, 0.12))

    ctrl_min = self.model.actuator_ctrlrange[self.act_ids_51, 0]
    ctrl_max = self.model.actuator_ctrlrange[self.act_ids_51, 1]
    ctrl = np.clip(q_cmd_51 + bias_trim, ctrl_min, ctrl_max)

    qp_ms = (time.perf_counter() - t0) * 1000.0
    return ctrl, qp_ms, {
        "com_xy": com_xy,
        "zmp_xy": zmp_xy,
        "capture_point_xy": cp_xy,
        "support_margin_m": margin,
        "is_balanced": is_balanced,
    }
