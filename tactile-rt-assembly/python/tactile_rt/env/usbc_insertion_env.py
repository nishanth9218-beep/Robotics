"""Contact-rich MuJoCo environment for 0.02 mm blind USB-C assembly (64D F/T-history obs)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from tactile_rt.cpp_bridge import ACT_DIM, CppPipelineConfig, CppTactileRtController, OBS_DIM
from tactile_rt.env.mjcf_usbc import build_usbc_mjcf


def _rotvec_to_quat_wxyz(rotvec: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-10:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    axis = rotvec / angle
    half = 0.5 * angle
    s = math.sin(half)
    return np.array([math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def _quat_log_err(q_cur: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    q_ref_conj = np.array([q_ref[0], -q_ref[1], -q_ref[2], -q_ref[3]], dtype=np.float64)
    q_err = _quat_mul(q_cur, q_ref_conj)
    if q_err[0] < 0.0:
        q_err = -q_err
    v = q_err[1:]
    v_norm = float(np.linalg.norm(v))
    if v_norm < 1e-9:
        return 2.0 * v
    angle = 2.0 * math.atan2(v_norm, float(np.clip(q_err[0], -1.0, 1.0)))
    return (angle / v_norm) * v


@dataclass
class UsbcEnvConfig:
    clearance_m: float = 0.00002            # 0.02 mm radial clearance
    control_rate_hz: int = 1000
    policy_rate_hz: int = 50
    max_episode_s: float = 1.2              # target < 1.2 s insertion
    max_misalign_xy_m: float = 0.00060      # +-0.60 mm blind initial offset
    max_misalign_yaw_rad: float = 0.010472  # +-0.60 deg yaw offset
    max_misalign_tilt_rad: float = 0.010472 # +-0.60 deg roll/pitch offset
    friction_range: tuple[float, float] = (0.15, 0.45)
    max_residual_pos_m: float = 0.00105
    max_residual_rot_rad: float = 0.025
    ft_noise_std_n: float = 0.03
    tactile_noise_std_n: float = 0.015
    use_cpp_impedance: bool = True
    enable_spiral_search: bool = True
    cpp_weights_path: str | None = None


class UsbcInsertionEnv:
    """Blind 0.02 mm USB-C insertion environment with 1 kHz C++ impedance inner loop.

    Observation (64D, identical to C++ InsertionPipeline::BuildObservation):
      [0:3]   relative EE position from reset origin (m)
      [3:6]   relative EE orientation log-map from reset origin (rad)
      [6:12]  EE spatial twist (vx, vy, vz, wx, wy, wz)
      [12:18] EMA-filtered 6-axis wrist F/T wrench (N, Nm)
      [18:34] 16-taxel tactile normal pressure distribution on plug faces (N)
      [34:64] 5-step x 100 Hz temporal window of F/T derivatives (dF/dt, dTau/dt)
    """

    OBS_DIM = OBS_DIM
    ACT_DIM = ACT_DIM

    def __init__(self, cfg: UsbcEnvConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or UsbcEnvConfig()
        self.rng = np.random.default_rng(seed)

        xml = build_usbc_mjcf(clearance_m=self.cfg.clearance_m)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        self._substeps_per_ms = max(1, int(round(0.001 / self.model.opt.timestep)))
        self._ms_per_policy_step = max(1, self.cfg.control_rate_hz // self.cfg.policy_rate_hz)
        self._max_policy_steps = int(round(self.cfg.max_episode_s * self.cfg.policy_rate_hz))

        self._receptacle_id = self.model.body("receptacle").id
        self._wrist_id = self.model.body("ee_wrist").id
        self._plug_tip_site_id = self.model.site("plug_tip_site").id
        self._socket_center_site_id = self.model.site("socket_center_site").id
        self._plug_col_geom_ids = {
            self.model.geom("plug_shell_col").id,
            self.model.geom("plug_chamfer_mid1").id,
            self.model.geom("plug_chamfer_mid2").id,
            self.model.geom("plug_tip_chamfer").id,
        }
        self._contact_geom_ids = [
            i for i in range(self.model.ngeom) if self.model.geom_contype[i] > 0
        ]

        self._force_adr = self.model.sensor("wrist_force").adr[0]
        self._torque_adr = self.model.sensor("wrist_torque").adr[0]

        z_levels = [-0.0064, -0.0048, -0.0030, -0.0012]
        taxels = []
        for z in z_levels:
            taxels.append([0.00417, 0.0, z])
            taxels.append([-0.00417, 0.0, z])
            taxels.append([0.0, 0.00128, z])
            taxels.append([0.0, -0.00128, z])
        self._taxel_local_pos = np.array(taxels, dtype=np.float64)

        self._cpp_ctrl: CppTactileRtController | None = None
        self._cpp_weights_loaded = False
        if self.cfg.use_cpp_impedance:
            self._cpp_ctrl = CppTactileRtController(
                CppPipelineConfig(
                    task_mode=0,
                    kp_trans=(2800.0, 2800.0, 700.0),
                    kp_rot=(20.0, 20.0, 16.0),
                    max_force_n=35.0,
                    max_torque_nm=3.5,
                    max_residual_pos_m=self.cfg.max_residual_pos_m,
                    max_residual_rot_rad=self.cfg.max_residual_rot_rad,
                    nominal_preload_n=-2.2,
                    dt_s=1.0 / self.cfg.control_rate_hz,
                    policy_decimation=self._ms_per_policy_step,
                    enable_residual_policy=self.cfg.cpp_weights_path is not None,
                    enable_spiral_search=self.cfg.enable_spiral_search,
                )
            )
            if self.cfg.cpp_weights_path is not None:
                ok = self._cpp_ctrl.load_weights(Path(self.cfg.cpp_weights_path))
                if not ok:
                    raise RuntimeError(f"Failed to load C++ TRT1 weights: {self.cfg.cpp_weights_path}")
                self._cpp_weights_loaded = True

        self._start_pos = np.zeros(3, dtype=np.float64)
        self._start_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._filtered_ft = np.zeros(6, dtype=np.float64)
        self._filtered_tactile = np.zeros(16, dtype=np.float64)
        self._prev_10ms_ft = np.zeros(6, dtype=np.float64)
        self._ft_deriv_hist: deque[np.ndarray] = deque(
            [np.zeros(6, dtype=np.float64) for _ in range(5)], maxlen=5
        )
        self._last_cpp_obs = np.zeros(self.OBS_DIM, dtype=np.float64)
        self._prev_residual = np.zeros(6, dtype=np.float64)
        self._prev_depth = 0.0
        self._step_idx = 0
        self._ms_idx = 0
        self._peak_force_n = 0.0
        self._socket_true_xy = np.zeros(2, dtype=np.float64)

    def reset(
        self,
        fixed_offset: np.ndarray | None = None,
        misalign_scale: float = 1.0,
        friction_mu: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        mujoco.mj_resetData(self.model, self.data)

        # Domain randomize contact friction mu in [0.15, 0.45]
        mu = float(
            friction_mu
            if friction_mu is not None
            else self.rng.uniform(self.cfg.friction_range[0], self.cfg.friction_range[1])
        )
        for gid in self._contact_geom_ids:
            self.model.geom_friction[gid, 0] = mu

        if fixed_offset is None:
            s = float(np.clip(misalign_scale, 0.0, 1.5))
            dx = float(self.rng.uniform(-self.cfg.max_misalign_xy_m * s, self.cfg.max_misalign_xy_m * s))
            dy = float(self.rng.uniform(-self.cfg.max_misalign_xy_m * s, self.cfg.max_misalign_xy_m * s))
            drx = float(self.rng.uniform(-self.cfg.max_misalign_tilt_rad * s, self.cfg.max_misalign_tilt_rad * s))
            dry = float(self.rng.uniform(-self.cfg.max_misalign_tilt_rad * s, self.cfg.max_misalign_tilt_rad * s))
            drz = float(self.rng.uniform(-self.cfg.max_misalign_yaw_rad * s, self.cfg.max_misalign_yaw_rad * s))
        else:
            dx, dy, drx, dry, drz = [float(v) for v in fixed_offset]

        self.model.body_pos[self._receptacle_id] = np.array([dx, dy, 0.0], dtype=np.float64)
        self.model.body_quat[self._receptacle_id] = _rotvec_to_quat_wxyz(np.array([drx, dry, drz]))
        self._socket_true_xy = np.array([dx, dy], dtype=np.float64)

        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qpos[2] = 0.00125
        mujoco.mj_forward(self.model, self.data)

        self._start_pos = self.data.xpos[self._wrist_id].copy()
        self._start_quat = self.data.xquat[self._wrist_id].copy()
        self._filtered_ft.fill(0.0)
        self._filtered_tactile.fill(0.0)
        self._prev_10ms_ft.fill(0.0)
        self._ft_deriv_hist = deque([np.zeros(6, dtype=np.float64) for _ in range(5)], maxlen=5)
        self._last_cpp_obs.fill(0.0)
        self._prev_residual.fill(0.0)
        self._prev_depth = 0.0
        self._step_idx = 0
        self._ms_idx = 0
        self._peak_force_n = 0.0

        if self._cpp_ctrl is not None:
            self._cpp_ctrl.reset(self._start_pos, self._start_quat)

        return self._build_observation(), {"socket_offset_xy": self._socket_true_xy.copy(), "friction_mu": mu}

    def _read_sensors(self) -> tuple[np.ndarray, np.ndarray]:
        ft_raw = np.concatenate([
            self.data.sensordata[self._force_adr:self._force_adr + 3],
            self.data.sensordata[self._torque_adr:self._torque_adr + 3],
        ]).astype(np.float64)
        ft_raw[:3] += self.rng.normal(0.0, self.cfg.ft_noise_std_n, size=3)
        ft_raw[3:] += self.rng.normal(0.0, self.cfg.ft_noise_std_n * 0.02, size=3)

        tactile = np.zeros(16, dtype=np.float64)
        wrist_pos = self.data.xpos[self._wrist_id]
        wrist_mat = self.data.xmat[self._wrist_id].reshape(3, 3)

        c_force = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            if con.geom1 in self._plug_col_geom_ids or con.geom2 in self._plug_col_geom_ids:
                mujoco.mj_contactForce(self.model, self.data, i, c_force)
                fn = abs(float(c_force[0]))
                if fn > 1e-4:
                    p_local = wrist_mat.T @ (con.pos - wrist_pos)
                    d2 = np.sum((self._taxel_local_pos - p_local) ** 2, axis=1)
                    weights = np.exp(-d2 / (2.0 * (0.0018 ** 2)))
                    w_sum = float(np.sum(weights))
                    if w_sum > 1e-9:
                        tactile += fn * (weights / w_sum)

        tactile += np.abs(self.rng.normal(0.0, self.cfg.tactile_noise_std_n, size=16))
        return ft_raw, tactile

    def _build_observation(self) -> np.ndarray:
        if self._cpp_ctrl is not None and self._ms_idx > 0:
            return self._last_cpp_obs.copy()
        pos = self.data.xpos[self._wrist_id]
        quat = self.data.xquat[self._wrist_id]
        vel = self.data.qvel[:6]
        obs = np.zeros(self.OBS_DIM, dtype=np.float64)
        obs[0:3] = pos - self._start_pos
        obs[3:6] = _quat_log_err(quat, self._start_quat)
        obs[6:12] = vel
        obs[12:18] = self._filtered_ft
        obs[18:34] = self._filtered_tactile
        for k, dft in enumerate(self._ft_deriv_hist):
            obs[34 + k * 6:34 + (k + 1) * 6] = dft
        return obs

    def _compute_impedance_wrench_py(self, action: np.ndarray, sim_time_s: float) -> np.ndarray:
        pos = self.data.xpos[self._wrist_id]
        quat = self.data.xquat[self._wrist_id]
        vel = self.data.qvel[:6]

        target_pos = self._start_pos.copy()
        free_z = self._start_pos[2] + max(-0.0095 * sim_time_s, -0.012)
        target_pos[2] = max(free_z, pos[2] - 0.0025)
        if self.cfg.enable_spiral_search:
            depth = self._start_pos[2] - pos[2]
            env = float(np.clip(1.0 - (depth - 0.00025) / 0.00080, 0.0, 1.0))
            phase = 2.0 * math.pi * 2.8 * sim_time_s
            r = 0.00075 * min(1.0, sim_time_s / 0.35) * env
            target_pos[0] += r * math.cos(phase)
            target_pos[1] += r * math.sin(phase)

        res_pos = np.clip(action[:3], -1.0, 1.0) * self.cfg.max_residual_pos_m
        res_rot = np.clip(action[3:6], -1.0, 1.0) * self.cfg.max_residual_rot_rad
        target_pos += res_pos
        target_quat = _quat_mul(_rotvec_to_quat_wxyz(res_rot), self._start_quat)

        kp_t = np.array([1600.0, 1600.0, 600.0])
        kp_r = np.array([10.0, 10.0, 8.0])
        dt_t = 2.0 * np.sqrt(kp_t * 1.5)
        dt_r = 2.0 * np.sqrt(kp_r * 0.04)

        force = kp_t * (target_pos - pos) - dt_t * vel[:3] + np.array([0.0, 0.0, -3.0])
        torque = kp_r * _quat_log_err(target_quat, quat) - dt_r * vel[3:]
        f_norm = float(np.linalg.norm(force))
        if f_norm > 35.0:
            force *= 35.0 / f_norm
        t_norm = float(np.linalg.norm(torque))
        if t_norm > 3.5:
            torque *= 3.5 / t_norm
        return np.concatenate([force, torque])

    def step(self, action: np.ndarray | None = None) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if action is None:
            action = np.zeros(self.ACT_DIM, dtype=np.float64)
            use_cpp_autonomous = self._cpp_ctrl is not None and self._cpp_weights_loaded
        else:
            action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
            use_cpp_autonomous = False

        for _ in range(self._ms_per_policy_step):
            sim_time_s = self._ms_idx * 0.001
            ft_raw, tactile_raw = self._read_sensors()
            alpha = 0.35
            if self._ms_idx == 0:
                self._filtered_ft = ft_raw
                self._filtered_tactile = tactile_raw
                self._prev_10ms_ft = self._filtered_ft.copy()
            else:
                self._filtered_ft = alpha * ft_raw + (1.0 - alpha) * self._filtered_ft
                self._filtered_tactile = alpha * tactile_raw + (1.0 - alpha) * self._filtered_tactile
                if self._ms_idx % 10 == 0:
                    dft = (self._filtered_ft - self._prev_10ms_ft) / 0.010
                    self._prev_10ms_ft = self._filtered_ft.copy()
                    self._ft_deriv_hist.appendleft(dft)

            if use_cpp_autonomous:
                cpp_out = self._cpp_ctrl.step(
                    self.data.xpos[self._wrist_id],
                    self.data.xquat[self._wrist_id],
                    self.data.qvel[:3],
                    self.data.qvel[3:6],
                    ft_raw[:3],
                    ft_raw[3:6],
                    tactile_raw,
                    sim_time_s,
                )
                self._last_cpp_obs = cpp_out["obs"]
                wrench = np.concatenate([cpp_out["cmd_force"], cpp_out["cmd_torque"]])
            elif self._cpp_ctrl is not None:
                cpp_out = self._cpp_ctrl.step(
                    self.data.xpos[self._wrist_id],
                    self.data.xquat[self._wrist_id],
                    self.data.qvel[:3],
                    self.data.qvel[3:6],
                    ft_raw[:3],
                    ft_raw[3:6],
                    tactile_raw,
                    sim_time_s,
                    external_residual=action,
                )
                self._last_cpp_obs = cpp_out["obs"]
                wrench = np.concatenate([cpp_out["cmd_force"], cpp_out["cmd_torque"]])
            else:
                wrench = self._compute_impedance_wrench_py(action, sim_time_s)

            self.data.ctrl[:6] = wrench
            for _sub in range(self._substeps_per_ms):
                mujoco.mj_step(self.model, self.data)

            self._peak_force_n = max(self._peak_force_n, float(np.linalg.norm(self._filtered_ft[:3])))
            self._ms_idx += 1

        self._step_idx += 1

        tip_pos = self.data.site_xpos[self._plug_tip_site_id]
        socket_floor_pos = self.data.site_xpos[self._socket_center_site_id]
        z_above_floor = float(tip_pos[2] - socket_floor_pos[2])
        xy_err = float(np.linalg.norm(tip_pos[:2] - socket_floor_pos[:2]))
        insertion_depth = max(0.0, 0.0065 - z_above_floor)
        delta_depth = insertion_depth - self._prev_depth
        self._prev_depth = insertion_depth

        rot_err = float(np.linalg.norm(
            _quat_log_err(self.data.xquat[self._wrist_id], self.model.body_quat[self._receptacle_id])
        ))
        success = (z_above_floor <= 0.0013) and (xy_err <= 0.00015)

        force_mag = float(np.linalg.norm(self._filtered_ft[:3]))
        act_smooth = float(np.linalg.norm(action - self._prev_residual))
        self._prev_residual = action.copy()

        centering_reward = (
            0.22 * math.exp(- (xy_err / 0.00045) ** 2)
            + 0.25 * max(0.0, 1.0 - xy_err / 0.0015)
        )
        rot_penalty = -0.20 * rot_err
        depth_progress = 850.0 * delta_depth
        depth_level = 0.8 * (insertion_depth / 0.0065)
        force_pen = -0.025 * max(0.0, force_mag - 12.0)
        smooth_pen = -0.015 * act_smooth
        time_pen = -0.025

        reward = centering_reward + rot_penalty + depth_progress + depth_level + force_pen + smooth_pen + time_pen
        if success:
            elapsed_s = self._ms_idx * 0.001
            reward += 25.0 + 12.0 * max(0.0, 1.0 - elapsed_s / self.cfg.max_episode_s)

        terminated = bool(success)
        truncated = bool(self._step_idx >= self._max_policy_steps)
        obs = self._build_observation()
        info = {
            "success": success,
            "insertion_depth_mm": insertion_depth * 1e3,
            "xy_err_mm": xy_err * 1e3,
            "z_above_floor_mm": z_above_floor * 1e3,
            "elapsed_s": self._ms_idx * 0.001,
            "peak_force_n": self._peak_force_n,
        }
        return obs, float(reward), terminated, truncated, info
