"""MuJoCo environment for Snap-Fit DDR5 RAM insertion with <= 2 ms C++ latch cutoff."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from tactile_rt.cpp_bridge import CppPipelineConfig, CppTactileRtController, OBS_DIM
from tactile_rt.env.mjcf_ddr5 import build_ddr5_mjcf


@dataclass
class Ddr5EnvConfig:
    control_rate_hz: int = 1000
    policy_rate_hz: int = 50
    max_episode_s: float = 1.5
    max_misalign_y_m: float = 0.00018
    max_misalign_x_m: float = 0.00025
    nominal_preload_n: float = 4.4   # gravity compensation; kp_z * z_lead drives smooth pressing
    latch_peak_min_n: float = 30.0
    latch_drop_delta_n: float = 12.0


class Ddr5InsertionEnv:
    """Snap-fit DDR5 RAM DIMM insertion with C++20 force-signature latch detector."""

    def __init__(self, cfg: Ddr5EnvConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or Ddr5EnvConfig()
        self.rng = np.random.default_rng(seed)

        self.model = mujoco.MjModel.from_xml_string(build_ddr5_mjcf())
        self.data = mujoco.MjData(self.model)

        self._substeps_per_ms = max(1, int(round(0.001 / self.model.opt.timestep)))
        self._ms_per_policy_step = max(1, self.cfg.control_rate_hz // self.cfg.policy_rate_hz)
        self._max_policy_steps = int(round(self.cfg.max_episode_s * self.cfg.policy_rate_hz))

        self._slot_id = self.model.body("ddr5_slot").id
        self._wrist_id = self.model.body("ee_wrist").id
        self._dimm_bottom_site_id = self.model.site("dimm_bottom_site").id
        self._slot_seated_site_id = self.model.site("slot_seated_site").id
        self._force_adr = self.model.sensor("wrist_force").adr[0]
        self._torque_adr = self.model.sensor("wrist_torque").adr[0]

        self._wrist_joint_names = ["wx", "wy", "wz", "wrx", "wry", "wrz"]
        self._wrist_qpos_adr = [self.model.jnt_qposadr[self.model.joint(n).id] for n in self._wrist_joint_names]
        self._wrist_dof_adr = [self.model.jnt_dofadr[self.model.joint(n).id] for n in self._wrist_joint_names]
        self._wz_qpos_adr = self._wrist_qpos_adr[2]
        self._latch_left_qpos_adr = self.model.jnt_qposadr[self.model.joint("j_latch_left").id]
        self._latch_right_qpos_adr = self.model.jnt_qposadr[self.model.joint("j_latch_right").id]

        self._cpp_ctrl = CppTactileRtController(
            CppPipelineConfig(
                task_mode=1,  # kDdr5SnapFit
                kp_trans=(2400.0, 2400.0, 2600.0),
                kp_rot=(25.0, 25.0, 15.0),
                virtual_mass=(0.5, 0.5, 0.5),
                max_force_n=60.0,
                max_torque_nm=4.5,
                nominal_preload_n=self.cfg.nominal_preload_n,
                latch_peak_min_n=self.cfg.latch_peak_min_n,
                latch_drop_delta_n=self.cfg.latch_drop_delta_n,
                dt_s=1.0 / self.cfg.control_rate_hz,
                policy_decimation=self._ms_per_policy_step,
                enable_residual_policy=False,
                enable_spiral_search=False,
            )
        )

        self._ms_idx = 0
        self._step_idx = 0
        self._peak_force_n = 0.0
        self._post_latch_max_fz_n = 0.0
        self._latch_time_s: float | None = None

    def reset(self, fixed_offset: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        mujoco.mj_resetData(self.model, self.data)
        if fixed_offset is None:
            dx = float(self.rng.uniform(-self.cfg.max_misalign_x_m, self.cfg.max_misalign_x_m))
            dy = float(self.rng.uniform(-self.cfg.max_misalign_y_m, self.cfg.max_misalign_y_m))
        else:
            dx, dy = float(fixed_offset[0]), float(fixed_offset[1])

        self.model.body_pos[self._slot_id] = np.array([dx, dy, 0.0], dtype=np.float64)
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        # Start DIMM shoulders just above latch teeth (wz = -0.0110 -> bottom at 0.0062 m)
        self.data.qpos[self._wz_qpos_adr] = -0.0110
        mujoco.mj_forward(self.model, self.data)

        start_pos = self.data.xpos[self._wrist_id].copy()
        start_quat = self.data.xquat[self._wrist_id].copy()
        self._cpp_ctrl.reset(start_pos, start_quat)

        self._ms_idx = 0
        self._step_idx = 0
        self._peak_force_n = 0.0
        self._post_latch_max_fz_n = 0.0
        self._latch_time_s = None
        return np.zeros(OBS_DIM, dtype=np.float64), {}

    def step(self, action: np.ndarray | None = None) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        res = np.zeros(6, dtype=np.float64) if action is None else np.clip(action, -1.0, 1.0)
        last_obs = np.zeros(OBS_DIM, dtype=np.float64)
        latch_detected = False

        for _ in range(self._ms_per_policy_step):
            sim_time_s = self._ms_idx * 0.001
            ft_raw = np.concatenate([
                self.data.sensordata[self._force_adr:self._force_adr + 3],
                self.data.sensordata[self._torque_adr:self._torque_adr + 3],
            ]).astype(np.float64)
            tactile = np.zeros(16, dtype=np.float64)
            wrist_vel = self.data.qvel[self._wrist_dof_adr]

            cpp_out = self._cpp_ctrl.step(
                self.data.xpos[self._wrist_id],
                self.data.xquat[self._wrist_id],
                wrist_vel[:3],
                wrist_vel[3:6],
                ft_raw[:3],
                ft_raw[3:6],
                tactile,
                sim_time_s,
                external_residual=res if action is not None else None,
            )
            last_obs = cpp_out["obs"]
            latch_detected = bool(cpp_out["latch_detected"])
            if latch_detected and self._latch_time_s is None:
                self._latch_time_s = sim_time_s

            axial_n = abs(float(ft_raw[2]))
            self._peak_force_n = max(self._peak_force_n, axial_n)
            if self._latch_time_s is not None and (sim_time_s - self._latch_time_s) >= 0.002:
                self._post_latch_max_fz_n = max(self._post_latch_max_fz_n, abs(float(cpp_out["cmd_force"][2])))

            self.data.ctrl[:6] = np.concatenate([cpp_out["cmd_force"], cpp_out["cmd_torque"]])
            for _sub in range(self._substeps_per_ms):
                mujoco.mj_step(self.model, self.data)
            self._ms_idx += 1

        self._step_idx += 1
        bottom_z = float(self.data.site_xpos[self._dimm_bottom_site_id][2])
        floor_z = float(self.data.site_xpos[self._slot_seated_site_id][2])
        seated = (bottom_z <= floor_z + 0.0030) and latch_detected
        truncated = self._step_idx >= self._max_policy_steps

        return (
            last_obs,
            1.0 if seated else 0.0,
            bool(seated),
            bool(truncated),
            {
                "success": bool(seated),
                "latch_detected": latch_detected,
                "latch_time_s": self._latch_time_s,
                "peak_axial_force_n": self._peak_force_n,
                "post_latch_cmd_fz_n": self._post_latch_max_fz_n,
                "elapsed_s": self._ms_idx * 0.001,
                "bottom_clearance_mm": (bottom_z - floor_z) * 1e3,
                "latch_angles_rad": (
                    float(self.data.qpos[self._latch_left_qpos_adr]),
                    float(self.data.qpos[self._latch_right_qpos_adr]),
                ),
            },
        )
