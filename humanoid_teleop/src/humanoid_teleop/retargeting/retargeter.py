"""Morphology-aware upper-body kinematic retargeting with CBF self-collision QP."""

from __future__ import annotations

import pathlib
import time
import mujoco
import numpy as np
import osqp
from scipy import sparse

from humanoid_teleop.retargeting.hand_retargeter import HandRetargeter
from humanoid_teleop.types import HumanPoseFrame, RetargetedTargets

_ASSET_XML = pathlib.Path(__file__).resolve().parents[3] / "assets" / "humanoid_dex" / "model.xml"

# Joint groups matching humanoid_dex/model.xml
WAIST_NECK_JOINTS = (
    "waist_yaw",
    "waist_pitch",
    "waist_roll",
    "neck_yaw",
    "neck_pitch",
)
LEFT_ARM_JOINTS = (
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow_pitch",
    "left_wrist_yaw",
    "left_wrist_pitch",
    "left_wrist_roll",
)
RIGHT_ARM_JOINTS = (
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow_pitch",
    "right_wrist_yaw",
    "right_wrist_pitch",
    "right_wrist_roll",
)
LEFT_HAND_JOINTS = (
    "left_thumb_cmc_flex",
    "left_thumb_mcp_flex",
    "left_index_mcp_flex",
    "left_index_pip_flex",
    "left_middle_mcp_flex",
    "left_middle_pip_flex",
    "left_ring_mcp_flex",
    "left_ring_pip_flex",
    "left_pinky_mcp_flex",
    "left_pinky_pip_flex",
)
RIGHT_HAND_JOINTS = (
    "right_thumb_cmc_flex",
    "right_thumb_mcp_flex",
    "right_index_mcp_flex",
    "right_index_pip_flex",
    "right_middle_mcp_flex",
    "right_middle_pip_flex",
    "right_ring_mcp_flex",
    "right_ring_pip_flex",
    "right_pinky_mcp_flex",
    "right_pinky_pip_flex",
)
LEG_JOINTS = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee_pitch",
    "left_ankle_pitch",
    "left_ankle_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee_pitch",
    "right_ankle_pitch",
    "right_ankle_roll",
)

ALL_51_JOINTS = (
    LEG_JOINTS
    + WAIST_NECK_JOINTS
    + LEFT_ARM_JOINTS
    + LEFT_HAND_JOINTS
    + RIGHT_ARM_JOINTS
    + RIGHT_HAND_JOINTS
)

# Self-collision geom pairs guarded by CBF velocity damper
SELF_COLLISION_PAIRS: tuple[tuple[str, str], ...] = (
    ("left_forearm_col", "chest_col"),
    ("left_forearm_col", "abdomen_col"),
    ("left_forearm_col", "pelvis_col"),
    ("left_forearm_col", "head_col"),
    ("left_forearm_col", "left_thigh_col"),
    ("left_palm_col", "chest_col"),
    ("left_palm_col", "abdomen_col"),
    ("left_palm_col", "pelvis_col"),
    ("left_palm_col", "head_col"),
    ("left_palm_col", "left_thigh_col"),
    ("right_forearm_col", "chest_col"),
    ("right_forearm_col", "abdomen_col"),
    ("right_forearm_col", "pelvis_col"),
    ("right_forearm_col", "head_col"),
    ("right_forearm_col", "right_thigh_col"),
    ("right_palm_col", "chest_col"),
    ("right_palm_col", "abdomen_col"),
    ("right_palm_col", "pelvis_col"),
    ("right_palm_col", "head_col"),
    ("right_palm_col", "right_thigh_col"),
    ("left_forearm_col", "right_forearm_col"),
    ("left_palm_col", "right_palm_col"),
    ("left_palm_col", "right_forearm_col"),
    ("right_palm_col", "left_forearm_col"),
)


def _prefixed_name(prefix: str, name: str) -> str:
  return f"{prefix}{name}" if prefix else name


class KinematicRetargeter:
  """Real-time human-to-humanoid kinematic retargeter (< 2 ms per tick)."""

  ROBOT_ARM_LENGTH = 0.575  # 0.280 upper + 0.250 forearm + 0.045 palm center
  ROBOT_SHOULDER_WIDTH = 0.430
  ROBOT_TORSO_HEIGHT = 0.445

  def __init__(
      self,
      model: mujoco.MjModel,
      robot_prefix: str = "",
      self_collision_margin_m: float = 0.036,
      self_collision_activate_m: float = 0.110,
      dt: float = 0.02,
  ) -> None:
    self.model = model
    self.prefix = robot_prefix
    self.dt = dt
    self.d_safe = self_collision_margin_m
    self.d_act = self_collision_activate_m
    self.data_ik = mujoco.MjData(model)
    self.hand_retargeter = HandRetargeter(alpha=0.50)

    # Resolve joint qpos/dof indices
    self.joint_qpos_idx = np.array(
        [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, _prefixed_name(robot_prefix, j))] for j in ALL_51_JOINTS],
        dtype=np.int32,
    )
    self.joint_dof_idx = np.array(
        [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, _prefixed_name(robot_prefix, j))] for j in ALL_51_JOINTS],
        dtype=np.int32,
    )
    j_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, _prefixed_name(robot_prefix, j))
        for j in ALL_51_JOINTS
    ]
    self.q_min = model.jnt_range[j_ids, 0].copy()
    self.q_max = model.jnt_range[j_ids, 1].copy()

    # Upper body indices within ALL_51_JOINTS: waist+neck (12..17), l_arm (17..24), r_arm (34..41)
    self.upper_idx = np.array(
        list(range(12, 17)) + list(range(17, 24)) + list(range(34, 41)),
        dtype=np.int32,
    )
    self.upper_dof_idx = self.joint_dof_idx[self.upper_idx]
    self.upper_qpos_idx = self.joint_qpos_idx[self.upper_idx]

    # Home pose reference for posture regularization loaded cleanly from standalone asset
    if _ASSET_XML.exists():
      m_ref = mujoco.MjModel.from_xml_path(str(_ASSET_XML))
      self.q_home_51 = np.clip(m_ref.key_qpos[0].copy(), self.q_min, self.q_max)
    else:
      self.q_home_51 = np.clip(self.data_ik.qpos[self.joint_qpos_idx].copy(), self.q_min, self.q_max)
    self.data_ik.qpos[self.joint_qpos_idx] = self.q_home_51
    mujoco.mj_forward(model, self.data_ik)

    # Resolve sites & geoms
    self.sid_l_wrist = self._site_id("left_wrist_site")
    self.sid_r_wrist = self._site_id("right_wrist_site")
    self.sid_l_elbow = self._site_id("left_elbow_site")
    self.sid_r_elbow = self._site_id("right_elbow_site")
    self.sid_l_shoulder = self._site_id("left_shoulder_site")
    self.sid_r_shoulder = self._site_id("right_shoulder_site")
    self.sid_pelvis = self._site_id("pelvis_site")

    self.col_pairs: list[tuple[int, int, int, int]] = []
    for g1_name, g2_name in SELF_COLLISION_PAIRS:
      g1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, _prefixed_name(robot_prefix, g1_name))
      g2 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, _prefixed_name(robot_prefix, g2_name))
      if g1 >= 0 and g2 >= 0:
        self.col_pairs.append((g1, g2, int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])))

    self._q_upper_state = self.q_home_51[self.upper_idx].copy()
    self._jacp_tmp = np.zeros((3, model.nv), dtype=np.float64)
    self._jacr_tmp = np.zeros((3, model.nv), dtype=np.float64)
    self._n_u = len(self.upper_idx)

  def _site_id(self, name: str) -> int:
    sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, _prefixed_name(self.prefix, name))
    if sid < 0:
      raise KeyError(f"Site {_prefixed_name(self.prefix, name)!r} not found in model")
    return sid

  def compute_morphology_targets(
      self,
      frame: HumanPoseFrame,
      robot_data: mujoco.MjData,
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Maps human wrist and elbow coordinates into the robot's scaled reachable frame."""
    c = frame.calibration
    human_arm = max(c.upper_arm_length + c.forearm_length, 0.25)
    arm_scale = self.ROBOT_ARM_LENGTH / human_arm

    # Human shoulder origins relative to human chest
    h_chest = frame.chest.position
    h_l_sh = h_chest + np.array([0.0, 0.5 * c.shoulder_width, 0.0], dtype=np.float64)
    h_r_sh = h_chest + np.array([0.0, -0.5 * c.shoulder_width, 0.0], dtype=np.float64)

    # Robot shoulder world positions from current robot pose
    r_l_sh = robot_data.site_xpos[self.sid_l_shoulder].copy()
    r_r_sh = robot_data.site_xpos[self.sid_r_shoulder].copy()

    def scale_and_clamp(vec: np.ndarray, origin: np.ndarray, max_reach: float) -> np.ndarray:
      scaled = vec * arm_scale
      norm = float(np.linalg.norm(scaled))
      if norm > max_reach:
        scaled = scaled * (max_reach / norm)
      return origin + scaled

    max_wrist_reach = 0.96 * self.ROBOT_ARM_LENGTH
    max_elbow_reach = 0.96 * 0.280

    l_wrist_des = scale_and_clamp(frame.left_hand.position - h_l_sh, r_l_sh, max_wrist_reach)
    r_wrist_des = scale_and_clamp(frame.right_hand.position - h_r_sh, r_r_sh, max_wrist_reach)
    l_elbow_des = scale_and_clamp(frame.left_elbow_pos - h_l_sh, r_l_sh, max_elbow_reach)
    r_elbow_des = scale_and_clamp(frame.right_elbow_pos - h_r_sh, r_r_sh, max_elbow_reach)
    return l_wrist_des, r_wrist_des, l_elbow_des, r_elbow_des

  def compute_min_self_distance(self, data: mujoco.MjData) -> tuple[float, list[tuple[int, int, int, int, float, np.ndarray]]]:
    """Computes minimum pairwise self-collision distance across guarded limb pairs."""
    min_dist = 1.0
    active: list[tuple[int, int, int, int, float, np.ndarray]] = []
    ft = np.zeros(6, dtype=np.float64)
    for g1, g2, b1, b2 in self.col_pairs:
      d = float(mujoco.mj_geomDistance(self.model, data, g1, g2, 0.50, ft))
      if d < min_dist:
        min_dist = d
      if d < self.d_act:
        active.append((g1, g2, b1, b2, d, ft.copy()))
    return min_dist, active

  def solve(
      self,
      frame: HumanPoseFrame,
      robot_data: mujoco.MjData,
      enable_self_collision: bool = True,
  ) -> RetargetedTargets:
    """Computes self-collision-free upper-body & finger targets for the current frame."""
    t0 = time.perf_counter()

    # Copy current floating-base & lower-body state into scratch IK data,
    # keeping our smooth upper-body IK state as warm start
    self.data_ik.qpos[:] = robot_data.qpos
    self.data_ik.qpos[self.upper_qpos_idx] = self._q_upper_state
    mujoco.mj_forward(self.model, self.data_ik)

    l_wrist_des, r_wrist_des, l_elbow_des, r_elbow_des = self.compute_morphology_targets(
        frame, self.data_ik
    )

    n_u = len(self.upper_idx)
    q_u = self._q_upper_state.copy()

    # Perform 1 fast linearized QP step per 50 Hz tick (warm-started from previous frame)
    min_dist = 1.0
    self_col_active = False

    for _ in range(1):
      # Task Jacobians restricted to upper-body DoFs
      mujoco.mj_jacSite(self.model, self.data_ik, self._jacp_tmp, None, self.sid_l_wrist)
      J_lw = self._jacp_tmp[:, self.upper_dof_idx].copy()
      e_lw = l_wrist_des - self.data_ik.site_xpos[self.sid_l_wrist]

      mujoco.mj_jacSite(self.model, self.data_ik, self._jacp_tmp, None, self.sid_r_wrist)
      J_rw = self._jacp_tmp[:, self.upper_dof_idx].copy()
      e_rw = r_wrist_des - self.data_ik.site_xpos[self.sid_r_wrist]

      mujoco.mj_jacSite(self.model, self.data_ik, self._jacp_tmp, None, self.sid_l_elbow)
      J_le = self._jacp_tmp[:, self.upper_dof_idx].copy()
      e_le = l_elbow_des - self.data_ik.site_xpos[self.sid_l_elbow]

      mujoco.mj_jacSite(self.model, self.data_ik, self._jacp_tmp, None, self.sid_r_elbow)
      J_re = self._jacp_tmp[:, self.upper_dof_idx].copy()
      e_re = r_elbow_des - self.data_ik.site_xpos[self.sid_r_elbow]

      # Torso & head reference tracking (indices 0..4 in upper_idx: waist yaw/pitch/roll, neck yaw/pitch)
      q_torso_des = np.array(
          [
              frame.torso_yaw,
              frame.torso_lean_pitch,
              frame.torso_lean_roll,
              0.4 * frame.torso_yaw,
              0.3 * frame.torso_lean_pitch,
          ],
          dtype=np.float64,
      )
      J_torso = np.zeros((5, n_u), dtype=np.float64)
      J_torso[np.arange(5), np.arange(5)] = 1.0
      e_torso = q_torso_des - q_u[:5]

      # Posture damping toward home upper pose
      e_posture = self.q_home_51[self.upper_idx] - q_u

      w_wrist = 180.0
      w_elbow = 18.0
      w_torso = 22.0
      w_posture = 1.8
      w_reg = 1.2

      H = (
          w_wrist * (J_lw.T @ J_lw + J_rw.T @ J_rw)
          + w_elbow * (J_le.T @ J_le + J_re.T @ J_re)
          + w_torso * (J_torso.T @ J_torso)
          + (w_posture + w_reg) * np.eye(n_u)
      )
      H = 0.5 * (H + H.T)
      g = -(
          w_wrist * (J_lw.T @ e_lw + J_rw.T @ e_rw)
          + w_elbow * (J_le.T @ e_le + J_re.T @ e_re)
          + w_torso * (J_torso.T @ e_torso)
          + w_posture * e_posture
      )

      # Box bounds on dq: joint limits + velocity limits (5.5 rad/s max)
      q_u_clamped = np.clip(q_u, self.q_min[self.upper_idx], self.q_max[self.upper_idx])
      dq_max_step = 5.5 * self.dt
      lb = np.minimum(0.0, np.maximum(self.q_min[self.upper_idx] - q_u_clamped, -dq_max_step))
      ub = np.maximum(0.0, np.minimum(self.q_max[self.upper_idx] - q_u_clamped, dq_max_step))

      min_dist, active_cols = self.compute_min_self_distance(self.data_ik)
      if not (enable_self_collision and active_cols):
        # Fast unconstrained Cholesky + box clip (exact when inside limits, < 0.05 ms)
        dq = np.linalg.solve(H, -g)
        if np.any(dq < lb) or np.any(dq > ub):
          dq = np.clip(dq, lb, ub)
      else:
        self_col_active = True
        n_vars = n_u + 1
        H_aug = np.zeros((n_vars, n_vars), dtype=np.float64)
        H_aug[:n_u, :n_u] = H
        H_aug[n_u, n_u] = 8.0e3
        g_aug = np.zeros(n_vars, dtype=np.float64)
        g_aug[:n_u] = g

        A_rows = [np.hstack([np.eye(n_u), np.zeros((n_u, 1))])]
        l_rows = [lb]
        u_rows = [ub]
        for _, _, b1, b2, d, ft in active_cols:
          p1 = ft[:3]
          p2 = ft[3:]
          diff = p1 - p2
          nrm = float(np.linalg.norm(diff))
          if nrm < 1e-6:
            continue
          normal = diff / nrm
          mujoco.mj_jac(self.model, self.data_ik, self._jacp_tmp, None, p1, b1)
          j1 = self._jacp_tmp[:, self.upper_dof_idx]
          mujoco.mj_jac(self.model, self.data_ik, self._jacp_tmp, None, p2, b2)
          j2 = self._jacp_tmp[:, self.upper_dof_idx]
          row = np.zeros((1, n_vars), dtype=np.float64)
          row[0, :n_u] = normal @ (j1 - j2)
          row[0, n_u] = 1.0
          A_rows.append(row)
          l_rows.append(np.array([-0.65 * (d - self.d_safe)], dtype=np.float64))
          u_rows.append(np.array([1e6], dtype=np.float64))

        prob = osqp.OSQP()
        prob.setup(
            P=sparse.csc_matrix(np.triu(H_aug)),
            q=g_aug,
            A=sparse.csc_matrix(np.vstack(A_rows)),
            l=np.concatenate(l_rows),
            u=np.concatenate(u_rows),
            verbose=False,
            eps_abs=2e-4,
            eps_rel=2e-4,
            max_iter=80,
        )
        res = prob.solve()
        if res.x is not None and not np.any(np.isnan(res.x)):
          dq = np.clip(res.x[:n_u], lb, ub)
        else:
          dq = np.zeros(n_u, dtype=np.float64)

      q_u = np.clip(q_u + dq, self.q_min[self.upper_idx], self.q_max[self.upper_idx])
      self.data_ik.qpos[self.upper_qpos_idx] = q_u
      mujoco.mj_forward(self.model, self.data_ik)

    self._q_upper_state = q_u.copy()
    l_hand_q, r_hand_q = self.hand_retargeter.retarget(frame.left_fingers, frame.right_fingers)

    # Use actual collision-free IK wrist sites as targets for downstream balance QP
    l_wrist_safe = self.data_ik.site_xpos[self.sid_l_wrist].copy()
    r_wrist_safe = self.data_ik.site_xpos[self.sid_r_wrist].copy()

    q_des_51 = self.q_home_51.copy()
    q_des_51[self.upper_idx] = q_u
    # Fingers: left (24..34), right (41..51)
    q_des_51[24:34] = l_hand_q
    q_des_51[41:51] = r_hand_q

    # Adjust leg knee/hip squat when human squats
    squat = float(np.clip(-frame.squat_delta_z, -0.05, 0.30))
    if abs(squat) > 1e-3:
      # Approximate knee flexion delta for squat depth
      dk = squat * 2.2
      q_des_51[2] = np.clip(self.q_home_51[2] - 0.5 * dk, self.q_min[2], self.q_max[2])
      q_des_51[3] = np.clip(self.q_home_51[3] + dk, self.q_min[3], self.q_max[3])
      q_des_51[4] = np.clip(self.q_home_51[4] - 0.5 * dk, self.q_min[4], self.q_max[4])
      q_des_51[8] = np.clip(self.q_home_51[8] - 0.5 * dk, self.q_min[8], self.q_max[8])
      q_des_51[9] = np.clip(self.q_home_51[9] + dk, self.q_min[9], self.q_max[9])
      q_des_51[10] = np.clip(self.q_home_51[10] - 0.5 * dk, self.q_min[10], self.q_max[10])

    min_dist_final, _ = self.compute_min_self_distance(self.data_ik)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    desired_com_z = max(0.58, 0.885 + frame.squat_delta_z)

    return RetargetedTargets(
        q_des_joints=q_des_51,
        left_wrist_target=l_wrist_safe,
        right_wrist_target=r_wrist_safe,
        desired_com_z=desired_com_z,
        min_self_collision_dist_m=float(min_dist_final),
        retarget_latency_ms=dt_ms,
        self_collision_active=self_col_active,
    )
