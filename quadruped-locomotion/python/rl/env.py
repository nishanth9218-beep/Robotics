"""MuJoCo 12-DOF Quadruped Sim-to-Real RL Environment with Domain Randomization."""
from __future__ import annotations

import math
import pathlib
from typing import Any

import mujoco
import numpy as np

from .constants import (
    ACTION_SCALE,
    BASE_OBS_DIM,
    DEFAULT_JOINT_POS,
    HEIGHT_MAP_DIM,
    HISTORY_LEN,
    HIST_FEAT_DIM,
    HMAP_XS,
    HMAP_YS,
    KD,
    KP,
    MAX_TORQUE_NM,
    NUM_JOINTS,
    PRIV_ENV_DIM,
    RMA_AUX_DIM,
    SIM_DT,
)
from .export_cpp import compute_kin_feat_numpy

ASSETS_DIR = pathlib.Path(__file__).resolve().parents[2] / "assets"


def _quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v from world frame to body frame given quaternion q = [w, x, y, z]."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    q_vec = np.array([x, y, z], dtype=np.float64)
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(q_vec, v) * w * 2.0
    c = q_vec * np.dot(q_vec, v) * 2.0
    return a - b + c


class TerrainQuery:
    """Fast vectorized terrain height, friction, and slope query from MuJoCo static geoms."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.boxes: list[dict[str, Any]] = []
        self.floor_friction = 0.85

        for gid in range(model.ngeom):
            if model.geom_bodyid[gid] != 0:
                continue
            gtype = model.geom_type[gid]
            fric = float(model.geom_friction[gid, 0])
            if gtype == mujoco.mjtGeom.mjGEOM_PLANE:
                self.floor_friction = fric
            elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
                pos = model.geom_pos[gid].copy()
                size = model.geom_size[gid].copy()
                quat = model.geom_quat[gid].copy()
                rmat = np.zeros(9, dtype=np.float64)
                mujoco.mju_quat2Mat(rmat, quat)
                rmat = rmat.reshape(3, 3)
                self.boxes.append(
                    {
                        "pos": pos,
                        "size": size,
                        "rmat": rmat,
                        "rmat_T": rmat.T,
                        "friction": fric,
                    }
                )

    def query_grid_and_point(
        self, robot_x: float, robot_y: float, yaw: float
    ) -> tuple[np.ndarray, float, float, float]:
        """Return (99-cell local height map, ground_z under robot, friction, slope_x, slope_y)."""
        c, s = math.cos(yaw), math.sin(yaw)
        gx, gy = np.meshgrid(HMAP_XS, HMAP_YS, indexing="ij")  # (11, 9)
        lx = gx.ravel()
        ly = gy.ravel()

        wx = robot_x + c * lx - s * ly
        wy = robot_y + s * lx + c * ly

        # Append robot center (index -1) to reuse the same vectorized loop
        all_x = np.append(wx, robot_x)
        all_y = np.append(wy, robot_y)
        n = all_x.shape[0]
        heights = np.zeros(n, dtype=np.float64)
        frictions = np.full(n, self.floor_friction, dtype=np.float64)
        normals = np.zeros((n, 3), dtype=np.float64)
        normals[:, 2] = 1.0

        for b in self.boxes:
            px, py, pz = b["pos"]
            sx, sy, sz = b["size"]
            rad = sx + sy + sz + 0.05
            # Fast scalar AABB cull against the 1.5m local patch around robot_x/robot_y
            if abs(px - robot_x) > (rad + 1.1) or abs(py - robot_y) > (rad + 0.6):
                continue
            R = b["rmat"]
            RT = b["rmat_T"]
            dx = all_x - px
            dy = all_y - py
            cand = (dx * dx + dy * dy) <= (rad * rad)
            if not np.any(cand):
                continue

            # Solve ray (all_x[cand], all_y[cand], z) = pos + R @ [u, v, sz] => find z on top face
            # Top face normal in world: n = R[:, 2]
            nz = R[2, 2]
            if abs(nz) < 0.2:
                continue
            # Local coords at z = pz + sz: iterative or exact intersection of vertical ray with plane
            # World ray p(t) = [x, y, 0] + t * [0, 0, 1]; top face plane: n . (p - (pos + R[:,2]*sz)) = 0
            top_pt = b["pos"] + R[:, 2] * sz
            t_hit = (
                R[0, 2] * (top_pt[0] - all_x[cand])
                + R[1, 2] * (top_pt[1] - all_y[cand])
                + R[2, 2] * top_pt[2]
            ) / nz
            pts_w = np.stack([all_x[cand], all_y[cand], t_hit], axis=1)
            local = (pts_w - b["pos"]) @ RT.T
            inside = (np.abs(local[:, 0]) <= sx + 1e-4) & (np.abs(local[:, 1]) <= sy + 1e-4)
            if not np.any(inside):
                continue

            cand_idx = np.flatnonzero(cand)[inside]
            hit_z = t_hit[inside]
            higher = hit_z > heights[cand_idx]
            upd_idx = cand_idx[higher]
            heights[upd_idx] = hit_z[higher]
            frictions[upd_idx] = b["friction"]
            normals[upd_idx] = R[:, 2]

        ground_z = float(heights[-1])
        point_fric = float(frictions[-1])
        n_under = normals[-1]
        # Slope projected into robot yaw frame
        nx_body = c * n_under[0] + s * n_under[1]
        ny_body = -s * n_under[0] + c * n_under[1]
        slope_x = float(-math.asin(np.clip(nx_body, -0.7, 0.7)))
        slope_y = float(-math.asin(np.clip(ny_body, -0.7, 0.7)))

        rel_hmap = (heights[:-1] - ground_z).astype(np.float32)
        return rel_hmap, ground_z, point_fric, slope_x, slope_y


class QuadrupedEnv:
    """12-DOF Quadruped Sim-to-Real Environment with 500 Hz inner loop & 100 Hz RL step."""

    def __init__(
        self,
        world: str = "mixed",
        decimation: int = 5,
        episode_seconds: float = 10.0,
        seed: int = 0,
        curriculum_level: float = 1.0,
        include_history: bool = True,
    ) -> None:
        self.world_mode = world
        self.decimation = decimation
        self.control_dt = SIM_DT * decimation
        self.max_steps = int(round(episode_seconds / self.control_dt))
        self.rng = np.random.default_rng(seed)
        self.curriculum_level = curriculum_level
        self.include_history = include_history

        self.flat_model = mujoco.MjModel.from_xml_path(str(ASSETS_DIR / "world_flat.xml"))
        self.gauntlet_model = mujoco.MjModel.from_xml_path(str(ASSETS_DIR / "world_gauntlet.xml"))
        self.flat_terrain = TerrainQuery(self.flat_model)
        self.gauntlet_terrain = TerrainQuery(self.gauntlet_model)

        self.model = self.flat_model
        self.data = mujoco.MjData(self.model)
        self.terrain = self.flat_terrain

        self._cache_ids()
        self.hist_buf = np.zeros((HIST_FEAT_DIM, HISTORY_LEN), dtype=np.float32)
        self.prev_action = np.zeros(NUM_JOINTS, dtype=np.float32)
        self.vel_cmd = np.array([0.8, 0.0, 0.0], dtype=np.float32)

        # Episode DR & hazard state
        self.step_count = 0
        self.friction_scale = 1.0
        self.slope_grav_x = 0.0
        self.slope_grav_y = 0.0
        self.payload_kg = 0.0
        self.payload_drop_step = 999999
        self.target_payload_kg = 0.0
        self.motor_strength = np.ones(NUM_JOINTS, dtype=np.float32)
        self.kick_steps_left = 0
        self.kick_force = np.zeros(3, dtype=np.float64)
        self.next_kick_step = 150

        # Foot air time tracking
        self.feet_air_time = np.zeros(4, dtype=np.float32)
        self.last_contacts = np.zeros(4, dtype=bool)
        self.prev_tau = np.zeros(NUM_JOINTS, dtype=np.float32)

    def _cache_ids(self) -> None:
        m = self.model
        self.trunk_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk")
        self.payload_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "payload_mount")
        self.payload_geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "payload_box")
        self.floor_geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.foot_geom_ids = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_foot_geom")
            for leg in ("FR", "FL", "RR", "RL")
        ]
        self.thigh_geom_ids = {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_thigh_geom")
            for leg in ("FR", "FL", "RR", "RL")
        }
        self.trunk_geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "trunk_chassis")

    def _select_world(self) -> None:
        if self.world_mode == "flat":
            use_gauntlet = False
        elif self.world_mode == "gauntlet":
            use_gauntlet = True
        else:
            use_gauntlet = bool(self.rng.random() < 0.55)

        new_model = self.gauntlet_model if use_gauntlet else self.flat_model
        if new_model is not self.model:
            self.model = new_model
            self.data = mujoco.MjData(self.model)
            self._cache_ids()
        self.terrain = self.gauntlet_terrain if use_gauntlet else self.flat_terrain
        self.is_gauntlet = use_gauntlet

    def reset(self, fixed_gauntlet_start: bool = False) -> dict[str, np.ndarray]:
        self._select_world()
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)

        lvl = self.curriculum_level
        # Domain Randomization: friction, slope, payload, motor strength
        if self.is_gauntlet:
            if fixed_gauntlet_start:
                spawn_x = 0.0
                spawn_y = 0.0
            else:
                spawn_x = float(self.rng.uniform(0.0, 14.5))
                spawn_y = float(self.rng.uniform(-0.4, 0.4))
            self.data.qpos[0] = spawn_x
            self.data.qpos[1] = spawn_y
            self.slope_grav_x = 0.0
            self.slope_grav_y = 0.0
            self.model.opt.gravity[:] = [0.0, 0.0, -9.81]
            self.model.geom_friction[self.floor_geom_id, 0] = 0.85
            self.friction_scale = 1.0
        else:
            # Flat randomized terrain: friction in [0.08, 1.25], slope via gravity vector
            fric = float(self.rng.uniform(max(0.08, 0.65 - 0.57 * lvl), 1.20))
            self.model.geom_friction[self.floor_geom_id, 0] = fric
            self.friction_scale = fric
            sx = float(self.rng.uniform(-0.24 * lvl, 0.24 * lvl))
            sy = float(self.rng.uniform(-0.16 * lvl, 0.16 * lvl))
            self.slope_grav_x = sx
            self.slope_grav_y = sy
            gx = 9.81 * math.sin(sx)
            gy = 9.81 * math.sin(sy)
            gz = -9.81 * math.cos(math.hypot(sx, sy))
            self.model.opt.gravity[:] = [gx, gy, gz]

        # Payload randomization (including mid-episode 5 kg drop)
        if fixed_gauntlet_start:
            self.payload_kg = 0.0
            self.target_payload_kg = 5.0
            self.payload_drop_step = int(3.0 / self.control_dt)
        else:
            if self.rng.random() < 0.5:
                self.payload_kg = float(self.rng.uniform(0.0, 5.5 * lvl))
                self.target_payload_kg = self.payload_kg
                self.payload_drop_step = 999999
            else:
                self.payload_kg = 0.0
                self.target_payload_kg = float(self.rng.uniform(2.5, 6.0) * lvl)
                self.payload_drop_step = int(self.rng.integers(60, max(65, self.max_steps // 2)))

        self._apply_payload(self.payload_kg)
        self.motor_strength = self.rng.uniform(0.88, 1.12, size=NUM_JOINTS).astype(np.float32)

        # Spawn above local ground height
        _, gz_ground, _, _, _ = self.terrain.query_grid_and_point(
            float(self.data.qpos[0]), float(self.data.qpos[1]), 0.0
        )
        self.data.qpos[2] = gz_ground + 0.332
        if not fixed_gauntlet_start:
            self.data.qpos[7:] += self.rng.uniform(-0.08, 0.08, size=NUM_JOINTS)
        self.data.qvel[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # Velocity command
        if fixed_gauntlet_start:
            self.vel_cmd = np.array([0.85, 0.0, 0.0], dtype=np.float32)
        else:
            vx = float(self.rng.uniform(0.35, 1.15))
            vy = float(self.rng.uniform(-0.25, 0.25))
            wz = float(self.rng.uniform(-0.45, 0.45))
            if self.is_gauntlet:
                vy = float(self.rng.uniform(-0.1, 0.1))
                wz = float(self.rng.uniform(-0.15, 0.15))
            self.vel_cmd = np.array([vx, vy, wz], dtype=np.float32)

        self.step_count = 0
        self.hist_buf.fill(0.0)
        self.prev_action.fill(0.0)
        self.prev_tau.fill(0.0)
        self.feet_air_time.fill(0.0)
        self.last_contacts.fill(True)
        self.kick_steps_left = 0
        self.next_kick_step = (
            int(6.0 / self.control_dt)
            if fixed_gauntlet_start
            else int(self.rng.integers(100, 240))
        )

        # Push initial frame
        self._push_history_tick(noise=False)
        return self._get_obs_dict()

    def _apply_payload(self, mass_kg: float) -> None:
        m = max(0.001, float(mass_kg))
        self.model.body_mass[self.payload_id] = m
        # Solid box inertia approximation for 0.18 x 0.11 x 0.064 m payload
        self.model.body_inertia[self.payload_id] = [
            m * 0.0013,
            m * 0.0030,
            m * 0.0037,
        ]
        # Visual alpha in MuJoCo: visible red weight when dropped
        if self.payload_geom_id >= 0:
            self.model.geom_rgba[self.payload_geom_id, 3] = 0.95 if mass_kg > 0.2 else 0.0
        mujoco.mj_setConst(self.model, self.data)

    def _get_foot_contacts(self) -> tuple[np.ndarray, bool]:
        contacts = np.zeros(4, dtype=bool)
        bad_contact = False
        for c_idx in range(self.data.ncon):
            con = self.data.contact[c_idx]
            g1, g2 = con.geom1, con.geom2
            for leg_i, fg in enumerate(self.foot_geom_ids):
                if g1 == fg or g2 == fg:
                    contacts[leg_i] = True
            if (
                g1 == self.trunk_geom_id
                or g2 == self.trunk_geom_id
                or g1 in self.thigh_geom_ids
                or g2 in self.thigh_geom_ids
            ):
                bad_contact = True
        return contacts, bad_contact

    def _push_history_tick(self, noise: bool = True) -> None:
        quat = self.data.qpos[3:7]
        ang_vel = _quat_rotate_inverse(quat, self.data.qvel[3:6]).astype(np.float32)
        proj_grav = _quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0])).astype(np.float32)
        # Body accelerometer sensor (includes reaction to gravity + linear accel)
        accel = self.data.sensor("imu_accel").data.astype(np.float32)
        q = self.data.qpos[7:].astype(np.float32)
        dq = self.data.qvel[6:].astype(np.float32)
        tau = self.prev_tau

        if noise:
            ang_vel += self.rng.normal(0, 0.03, size=3).astype(np.float32)
            proj_grav += self.rng.normal(0, 0.015, size=3).astype(np.float32)
            proj_grav /= max(1e-6, float(np.linalg.norm(proj_grav)))
            accel += self.rng.normal(0, 0.15, size=3).astype(np.float32)
            q += self.rng.normal(0, 0.01, size=NUM_JOINTS).astype(np.float32)
            dq += self.rng.normal(0, 0.15, size=NUM_JOINTS).astype(np.float32)

        frame = np.concatenate(
            [
                ang_vel * 0.25,
                proj_grav,
                accel * 0.10,
                q - DEFAULT_JOINT_POS,
                dq * 0.05,
                tau / 35.0,
                self.prev_action,
            ]
        ).astype(np.float32)
        self.hist_buf[:, :-1] = self.hist_buf[:, 1:]
        self.hist_buf[:, -1] = frame

    def _get_obs_dict(self) -> dict[str, np.ndarray]:
        quat = self.data.qpos[3:7]
        w, x, y, z = quat
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        ang_vel_body = _quat_rotate_inverse(quat, self.data.qvel[3:6]).astype(np.float32)
        lin_vel_body = _quat_rotate_inverse(quat, self.data.qvel[0:3]).astype(np.float32)
        proj_grav = _quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0])).astype(np.float32)
        q = self.data.qpos[7:].astype(np.float32)
        dq = self.data.qvel[6:].astype(np.float32)

        base_obs = np.concatenate(
            [
                ang_vel_body * 0.25,
                proj_grav,
                self.vel_cmd,
                q - DEFAULT_JOINT_POS,
                dq * 0.05,
                self.prev_action,
            ]
        ).astype(np.float32)

        gt_hmap, _, pt_fric, pt_sx, pt_sy = self.terrain.query_grid_and_point(
            float(self.data.qpos[0]), float(self.data.qpos[1]), yaw
        )
        eff_fric = pt_fric if self.is_gauntlet else self.friction_scale
        eff_sx = pt_sx if self.is_gauntlet else self.slope_grav_x
        eff_sy = pt_sy if self.is_gauntlet else self.slope_grav_y

        contacts, _ = self._get_foot_contacts()
        motor_mean_4 = self.motor_strength.reshape(4, 3).mean(axis=1)
        priv_env = np.array(
            [
                eff_fric,
                eff_sx,
                eff_sy,
                self.payload_kg / 5.0,
                0.0,
                0.0,
                *motor_mean_4.tolist(),
                *contacts.astype(np.float32).tolist(),
            ],
            dtype=np.float32,
        )
        out = {
            "base_obs": base_obs,
            "priv_env": priv_env,
            "gt_hmap": gt_hmap,
            "base_lin_vel": lin_vel_body,
        }
        if self.include_history:
            out["hist_window"] = self.hist_buf.copy()
            out["kin_feat"] = compute_kin_feat_numpy(q, self.prev_tau)
            out["rma_aux"] = np.array([eff_fric, eff_sx, eff_sy, self.payload_kg], dtype=np.float32)
        return out

    def step(
        self, action: np.ndarray, apply_kicks: bool = True
    ) -> tuple[dict[str, np.ndarray], float, bool, dict[str, Any]]:
        action = np.clip(action.astype(np.float32), -3.0, 3.0)
        q_target = DEFAULT_JOINT_POS + ACTION_SCALE * action

        # Check mid-episode 5 kg payload drop
        if self.step_count == self.payload_drop_step:
            self.payload_kg = self.target_payload_kg
            self._apply_payload(self.payload_kg)

        # External heavy lateral/diagonal kick
        if apply_kicks and self.step_count == self.next_kick_step and self.curriculum_level > 0.15:
            mag = float(self.rng.uniform(75.0, 145.0) * self.curriculum_level)
            ang = float(self.rng.uniform(-math.pi, math.pi))
            self.kick_force = np.array([mag * math.cos(ang), mag * math.sin(ang), -15.0])
            self.kick_steps_left = 10  # 100 ms impulse
            self.next_kick_step = self.step_count + int(self.rng.integers(150, 300))

        if self.kick_steps_left > 0:
            self.data.xfrc_applied[self.trunk_id, :3] = self.kick_force
            self.kick_steps_left -= 1
        else:
            self.data.xfrc_applied[self.trunk_id, :3] = 0.0

        # Run 500 Hz inner PD + torque-rate protection loop
        max_dtau = 650.0 * SIM_DT  # 1.3 Nm per 2 ms tick
        for _ in range(self.decimation):
            q_cur = self.data.qpos[7:].astype(np.float32)
            dq_cur = self.data.qvel[6:].astype(np.float32)
            tau_raw = (KP * (q_target - q_cur) - KD * dq_cur) * self.motor_strength
            tau_clipped = np.clip(tau_raw, -MAX_TORQUE_NM, MAX_TORQUE_NM)
            # Torque slew-rate guard
            delta = np.clip(tau_clipped - self.prev_tau, -max_dtau, max_dtau)
            tau_cmd = self.prev_tau + delta
            self.prev_tau = tau_cmd
            self.data.ctrl[:] = tau_cmd
            mujoco.mj_step(self.model, self.data)
            self._push_history_tick(noise=True)

        self.step_count += 1
        obs = self._get_obs_dict()

        # Compute reward
        quat = self.data.qpos[3:7]
        lin_vel_body = obs["base_lin_vel"]
        ang_vel_body = _quat_rotate_inverse(quat, self.data.qvel[3:6])
        proj_grav = _quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))

        err_xy = float(np.sum((lin_vel_body[:2] - self.vel_cmd[:2]) ** 2))
        err_wz = float((ang_vel_body[2] - self.vel_cmd[2]) ** 2)
        rew_lin = 4.5 * math.exp(-err_xy / 0.45)
        rew_ang = 1.8 * math.exp(-err_wz / 0.35)

        contacts, bad_contact = self._get_foot_contacts()
        first_contact = (self.feet_air_time > 0.0) & contacts
        self.feet_air_time += self.control_dt
        rew_air = 1.0 * float(
            np.sum(np.clip(self.feet_air_time - 0.08, 0.0, 0.35) * first_contact) / self.control_dt
        )
        self.feet_air_time = np.where(contacts, 0.0, self.feet_air_time)
        self.last_contacts = contacts

        _, gz_ground, _, _, _ = self.terrain.query_grid_and_point(
            float(self.data.qpos[0]), float(self.data.qpos[1]), 0.0
        )
        height_above_ground = float(self.data.qpos[2]) - gz_ground
        rew_height = -6.0 * float((height_above_ground - 0.305) ** 2)

        rew_upright = -2.5 * float(proj_grav[0] ** 2 + proj_grav[1] ** 2)
        rew_vz = -1.2 * float(lin_vel_body[2] ** 2)
        rew_wxy = -0.05 * float(ang_vel_body[0] ** 2 + ang_vel_body[1] ** 2)
        rew_action_rate = -0.015 * float(np.sum((action - self.prev_action) ** 2))
        rew_torque = -8e-5 * float(np.sum(self.prev_tau ** 2))
        rew_qvel = -3e-4 * float(np.sum(self.data.qvel[6:] ** 2))
        q_cur = self.data.qpos[7:]
        rew_hip = -0.25 * float(np.sum(q_cur[0::3] ** 2))
        rew_bad_con = -2.5 if bad_contact else 0.0
        rew_alive = 0.25

        total_rew = (
            rew_lin
            + rew_ang
            + rew_air
            + rew_height
            + rew_upright
            + rew_vz
            + rew_wxy
            + rew_action_rate
            + rew_torque
            + rew_qvel
            + rew_hip
            + rew_bad_con
            + rew_alive
        ) * self.control_dt

        self.prev_action = action.copy()

        # Termination checks: trunk upside down or collapsed below ground
        fallen = (proj_grav[2] > -0.35) or (height_above_ground < 0.14)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            fallen = True

        done = fallen or (self.step_count >= self.max_steps)
        info = {
            "x_pos": float(self.data.qpos[0]),
            "fallen": fallen,
            "vx": float(lin_vel_body[0]),
            "payload_kg": self.payload_kg,
        }
        return obs, float(total_rew), done, info
