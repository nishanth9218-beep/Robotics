"""6-DOF Damped Least-Squares Inverse Kinematics solver using MuJoCo Jacobians.

Operates on an independent internal MjData buffer so IK solves never mutate the
live simulation state, enforces joint limits, applies nullspace posture
regularization toward Q_HOME, and performs mandatory FK verification.
"""

from __future__ import annotations

import dataclasses
from typing import Optional, Sequence, Tuple

import mujoco
import numpy as np

from .scene_builder import ARM_JOINT_NAMES, Q_HOME


@dataclasses.dataclass
class IkResult:
    """Result of a 6-DOF inverse kinematics solve."""

    q: np.ndarray
    pos_err_m: float
    rot_err_rad: float
    converged: bool
    iterations: int


def make_topdown_pose(
    x: float,
    y: float,
    z: float,
    jaw_yaw_rad: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct a top-down SE(3) target (pos, rot_mat) for grasp_site.

    At jaw_yaw_rad=0 and arm pointing forward (+X), grasp_site has:
    - +Z_site pointing straight down [0, 0, -1]
    - +Y_site (jaw opening/closing axis) along [0, 1, 0]
    Rotating by jaw_yaw_rad around world Z rotates both X_site and Y_site.
    """
    pos = np.array([x, y, z], dtype=np.float64)
    c, s = np.cos(jaw_yaw_rad), np.sin(jaw_yaw_rad)
    # R = R_z(jaw_yaw) @ diag([-1, 1, -1])
    rot = np.array(
        [
            [-c, -s, 0.0],
            [-s, c, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    return pos, rot


def _rotation_error_vec(r_cur: np.ndarray, r_des: np.ndarray) -> np.ndarray:
    """Compute 3D orientation error vector in world frame (axis * angle)."""
    r_err = r_des @ r_cur.T
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, r_err.flatten())
    # Ensure shortest path (w >= 0)
    if quat[0] < 0.0:
        quat = -quat
    sin_half = float(np.linalg.norm(quat[1:]))
    if sin_half < 1e-8:
        return 2.0 * quat[1:]
    angle = 2.0 * float(np.arctan2(sin_half, quat[0]))
    return (angle / sin_half) * quat[1:]


class ArmIKSolver:
    """6-DOF MuJoCo Jacobian Damped Least-Squares IK with FK verification."""

    def __init__(
        self,
        model: mujoco.MjModel,
        site_name: str = "grasp_site",
        joint_names: Sequence[str] = ARM_JOINT_NAMES,
    ) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site_id < 0:
            raise ValueError(f"Site {site_name!r} not found in MjModel")

        self.joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            for jn in joint_names
        ]
        if any(jid < 0 for jid in self.joint_ids):
            missing = [jn for jn, jid in zip(joint_names, self.joint_ids) if jid < 0]
            raise ValueError(f"Missing joints in MjModel: {missing}")

        self.qpos_idx = np.array([model.jnt_qposadr[jid] for jid in self.joint_ids], dtype=np.int32)
        self.dof_idx = np.array([model.jnt_dofadr[jid] for jid in self.joint_ids], dtype=np.int32)
        self.q_min = np.array([model.jnt_range[jid, 0] for jid in self.joint_ids], dtype=np.float64)
        self.q_max = np.array([model.jnt_range[jid, 1] for jid in self.joint_ids], dtype=np.float64)

        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)

    def fk(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute forward kinematics (pos, rot_mat) of grasp_site for joint vector q."""
        self.data.qpos[self.qpos_idx] = q
        mujoco.mj_fwdPosition(self.model, self.data)
        pos = self.data.site_xpos[self.site_id].copy()
        rot = self.data.site_xmat[self.site_id].reshape(3, 3).copy()
        return pos, rot

    def solve(
        self,
        target_pos: np.ndarray,
        target_rot: Optional[np.ndarray] = None,
        q_seed: Optional[np.ndarray] = None,
        pos_tol_m: float = 1.5e-3,
        rot_tol_rad: float = 2.0e-2,
        max_iters: int = 120,
        damping: float = 1e-2,
        nullspace_gain: float = 0.05,
        step_scale: float = 0.7,
    ) -> IkResult:
        """Solve 6-DOF IK with damped least squares + nullspace posture regularization."""
        target_pos = np.asarray(target_pos, dtype=np.float64)
        if target_rot is None:
            _, target_rot = make_topdown_pose(
                float(target_pos[0]), float(target_pos[1]), float(target_pos[2]), 0.0
            )
        else:
            target_rot = np.asarray(target_rot, dtype=np.float64)

        seeds = [Q_HOME.copy() if q_seed is None else np.asarray(q_seed, dtype=np.float64).copy()]
        if q_seed is not None:
            # Fallback seed aligned with target azimuth if local seed gets stuck near a limit
            az_seed = Q_HOME.copy()
            az_seed[0] = float(np.arctan2(target_pos[1], target_pos[0]))
            seeds.append(az_seed)

        best_result: Optional[IkResult] = None
        for seed in seeds:
            res = self._solve_from_seed(
                target_pos=target_pos,
                target_rot=target_rot,
                q_init=seed,
                pos_tol_m=pos_tol_m,
                rot_tol_rad=rot_tol_rad,
                max_iters=max_iters,
                damping=damping,
                nullspace_gain=nullspace_gain,
                step_scale=step_scale,
            )
            if res.converged:
                return res
            if best_result is None or (res.pos_err_m + 0.1 * res.rot_err_rad) < (
                best_result.pos_err_m + 0.1 * best_result.rot_err_rad
            ):
                best_result = res

        assert best_result is not None
        return best_result

    def _solve_from_seed(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_init: np.ndarray,
        pos_tol_m: float,
        rot_tol_rad: float,
        max_iters: int,
        damping: float,
        nullspace_gain: float,
        step_scale: float,
    ) -> IkResult:
        q = np.clip(q_init.copy(), self.q_min, self.q_max)
        # Align J1 waist azimuth on initial guess if far from target
        if np.hypot(target_pos[0], target_pos[1]) > 0.05 and np.linalg.norm(q_init - Q_HOME) < 0.2:
            q[0] = float(np.clip(np.arctan2(target_pos[1], target_pos[0]), self.q_min[0], self.q_max[0]))

        eye6 = np.eye(6, dtype=np.float64)
        pos_err_m = float("inf")
        rot_err_rad = float("inf")
        it = 0

        for it in range(1, max_iters + 1):
            self.data.qpos[self.qpos_idx] = q
            mujoco.mj_fwdPosition(self.model, self.data)
            cur_pos = self.data.site_xpos[self.site_id]
            cur_rot = self.data.site_xmat[self.site_id].reshape(3, 3)

            ep = target_pos - cur_pos
            er = _rotation_error_vec(cur_rot, target_rot)
            pos_err_m = float(np.linalg.norm(ep))
            rot_err_rad = float(np.linalg.norm(er))

            if pos_err_m <= pos_tol_m and rot_err_rad <= rot_tol_rad:
                return IkResult(
                    q=q,
                    pos_err_m=pos_err_m,
                    rot_err_rad=rot_err_rad,
                    converged=True,
                    iterations=it,
                )

            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site_id)
            J = np.vstack([self._jacp[:, self.dof_idx], self._jacr[:, self.dof_idx]])  # (6, 6)
            err = np.concatenate([ep, 0.65 * er])

            # Damped least-squares pseudoinverse J_pinv = J^T (J J^T + lambda^2 I)^-1
            jjt = J @ J.T + (damping ** 2) * eye6
            dq_task = J.T @ np.linalg.solve(jjt, err)

            # Nullspace posture term keeping joints away from hard limits
            j_pinv = J.T @ np.linalg.inv(jjt)
            null_proj = eye6 - j_pinv @ J
            dq_null = nullspace_gain * (Q_HOME - q)

            dq = step_scale * (dq_task + null_proj @ dq_null)
            # Clamp max per-iteration joint step for numerical stability
            max_step = float(np.max(np.abs(dq)))
            if max_step > 0.25:
                dq *= 0.25 / max_step

            q = np.clip(q + dq, self.q_min, self.q_max)

        # Final FK check
        self.data.qpos[self.qpos_idx] = q
        mujoco.mj_fwdPosition(self.model, self.data)
        cur_pos = self.data.site_xpos[self.site_id]
        cur_rot = self.data.site_xmat[self.site_id].reshape(3, 3)
        pos_err_m = float(np.linalg.norm(target_pos - cur_pos))
        rot_err_rad = float(np.linalg.norm(_rotation_error_vec(cur_rot, target_rot)))
        converged = pos_err_m <= pos_tol_m and rot_err_rad <= rot_tol_rad
        return IkResult(
            q=q,
            pos_err_m=pos_err_m,
            rot_err_rad=rot_err_rad,
            converged=converged,
            iterations=it,
        )
