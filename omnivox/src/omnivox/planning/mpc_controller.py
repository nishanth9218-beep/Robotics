from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.optimize import minimize

from omnivox.planning.occupancy_costmap import OccupancyESDF


@dataclass
class MPCConfig:
    wheelbase_m: float = 2.85
    max_steer_rad: float = 0.60
    max_steer_rate_rad_s: float = 0.85
    max_accel_m_s2: float = 3.5
    min_accel_m_s2: float = -6.5
    safety_radius_m: float = 1.35
    horizon_steps: int = 12
    dt: float = 0.25
    target_speed_m_s: float = 12.0
    w_progress: float = 2.5
    w_lat_error: float = 3.0
    w_heading: float = 2.0
    w_accel: float = 0.25
    w_steer: float = 0.8
    w_steer_rate: float = 3.5
    w_obstacle_barrier: float = 140.0
    min_clearance_m: float = 0.85

    @classmethod
    def from_yaml(cls, path: str | Path) -> "MPCConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f)
        v = raw.get("vehicle", {})
        m = raw.get("mpc", {})
        return cls(
            wheelbase_m=float(v.get("wheelbase_m", 2.85)),
            max_steer_rad=float(v.get("max_steer_rad", 0.60)),
            max_steer_rate_rad_s=float(v.get("max_steer_rate_rad_s", 0.85)),
            max_accel_m_s2=float(v.get("max_accel_m_s2", 3.5)),
            min_accel_m_s2=float(v.get("min_accel_m_s2", -6.5)),
            safety_radius_m=float(v.get("safety_radius_m", 1.35)),
            horizon_steps=int(m.get("horizon_steps", 12)),
            dt=float(m.get("dt", 0.25)),
            target_speed_m_s=float(m.get("target_speed_m_s", 12.0)),
            w_progress=float(m.get("w_progress", 2.5)),
            w_lat_error=float(m.get("w_lat_error", 3.0)),
            w_heading=float(m.get("w_heading", 2.0)),
            w_accel=float(m.get("w_accel", 0.25)),
            w_steer=float(m.get("w_steer", 0.8)),
            w_steer_rate=float(m.get("w_steer_rate", 3.5)),
            w_obstacle_barrier=float(m.get("w_obstacle_barrier", 140.0)),
            min_clearance_m=float(m.get("min_clearance_m", 0.85)),
        )


@dataclass
class MPCCommand:
    accel: float
    steer: float
    predicted_states: np.ndarray  # (N+1, 4) [x, y, yaw, v]
    min_predicted_clearance: float
    cost: float


class KinematicBicycleMPC:
    """
    Real-time Nonlinear Model Predictive Controller operating directly over
    live 3D Occupancy ESDF slices and multi-modal neural trajectory proposals.

    Uses multi-hypothesis seed evaluation (cruise, left-evade, right-evade, AEB-brake,
    warm-start) followed by bounded L-BFGS-B optimization so evasive lane shifts never
    trap the solver in an infeasible local minimum during sudden cut-ins.
    """

    def __init__(self, cfg: MPCConfig | None = None) -> None:
        self.cfg = cfg or MPCConfig()
        self._prev_u: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_u = None

    def _rollout(
        self, u_flat: np.ndarray, v0: float, prev_steer: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        N = self.cfg.horizon_steps
        dt = self.cfg.dt
        L = self.cfg.wheelbase_m

        u = u_flat.reshape(N, 2)
        accels = np.clip(u[:, 0], self.cfg.min_accel_m_s2, self.cfg.max_accel_m_s2)
        steers = np.clip(u[:, 1], -self.cfg.max_steer_rad, self.cfg.max_steer_rad)

        states = np.zeros((N + 1, 4), dtype=np.float64)
        states[0] = [0.0, 0.0, 0.0, max(0.0, v0)]

        max_dsteer = self.cfg.max_steer_rate_rad_s * dt
        s_curr = prev_steer
        eff_steers = np.zeros(N, dtype=np.float64)
        for k in range(N):
            s_curr = float(np.clip(steers[k], s_curr - max_dsteer, s_curr + max_dsteer))
            eff_steers[k] = s_curr
            x, y, yaw, v = states[k]
            v_next = max(0.0, v + accels[k] * dt)
            v_mid = 0.5 * (v + v_next)
            yaw_rate = (v_mid / L) * math.tan(s_curr)
            states[k + 1, 0] = x + v_mid * math.cos(yaw) * dt
            states[k + 1, 1] = y + v_mid * math.sin(yaw) * dt
            states[k + 1, 2] = yaw + yaw_rate * dt
            states[k + 1, 3] = v_next

        return states, accels, eff_steers

    def _evaluate_cost(
        self,
        u_flat: np.ndarray,
        v0: float,
        prev_steer: float,
        esdf: OccupancyESDF,
        ref_xy: np.ndarray | None,
        target_y: float,
        target_yaw: float = 0.0,
    ) -> tuple[float, float]:
        states, accels, steers = self._rollout(u_flat, v0, prev_steer)
        N = self.cfg.horizon_steps
        dt = self.cfg.dt
        safe_dist = self.cfg.safety_radius_m + self.cfg.min_clearance_m

        xs = states[1:, 0]
        ys = states[1:, 1]
        yaws = states[1:, 2]
        vs = states[1:, 3]
        ts = np.arange(1, N + 1, dtype=np.float64) * dt

        speed_err = vs - self.cfg.target_speed_m_s
        cost = float(np.sum(self.cfg.w_progress * (speed_err * speed_err) * 0.1))

        if ref_xy is not None and len(ref_xy) > 0:
            idx = np.minimum(np.arange(N), len(ref_xy) - 1)
            lat_err = ys - 0.5 * (ref_xy[idx, 1] + target_y)
        else:
            lat_err = ys - target_y

        heading_err = np.arctan2(np.sin(yaws - target_yaw), np.cos(yaws - target_yaw))
        cost += float(np.sum(self.cfg.w_lat_error * (lat_err * lat_err)))
        cost += float(np.sum(self.cfg.w_heading * (heading_err * heading_err)))

        d_steers = np.diff(np.concatenate([[prev_steer], steers]))
        cost += float(
            np.sum(
                self.cfg.w_accel * (accels * accels)
                + self.cfg.w_steer * (steers * steers)
                + self.cfg.w_steer_rate * (d_steers * d_steers)
            )
        )

        # Vectorized 3-circle ego footprint clearance check across horizon
        cos_y = np.cos(yaws)
        sin_y = np.sin(yaws)
        c_mid = esdf.query_clearance_batch(xs, ys, ts)
        c_front = esdf.query_clearance_batch(xs + 1.15 * cos_y, ys + 1.15 * sin_y, ts)
        c_rear = esdf.query_clearance_batch(xs - 1.15 * cos_y, ys - 1.15 * sin_y, ts)
        clrs = np.minimum(c_mid, np.minimum(c_front, c_rear))
        min_clr = float(np.min(clrs))

        viol = np.maximum(0.0, safe_dist - clrs)
        cost += float(np.sum(self.cfg.w_obstacle_barrier * (viol * viol + 0.5 * viol)))
        cost += float(np.sum(1.5 * esdf.query_road_edge_penalty_batch(xs, ys)))

        return cost, min_clr

    def _select_safe_reference(
        self,
        esdf: OccupancyESDF,
        traj_proposals: np.ndarray | None,
        mode_probs: np.ndarray | None,
    ) -> np.ndarray | None:
        if traj_proposals is None or len(traj_proposals) == 0:
            return None
        M = traj_proposals.shape[0]
        if mode_probs is None:
            mode_probs = np.ones(M, dtype=np.float32) / M

        safe_dist = self.cfg.safety_radius_m + 0.35
        best_score = -1e9
        best_traj = None
        for m in range(M):
            traj = traj_proposals[m]
            min_c = min(
                esdf.query_clearance(float(pt[0]), float(pt[1]), (i + 1) * 0.5)
                for i, pt in enumerate(traj)
            )
            score = float(mode_probs[m]) * 2.0 + min(min_c, 3.0) - (10.0 if min_c < safe_dist else 0.0)
            if score > best_score:
                best_score = score
                best_traj = traj
        return best_traj

    def solve(
        self,
        ego_speed: float,
        prev_steer: float,
        esdf: OccupancyESDF,
        traj_proposals: np.ndarray | None = None,
        mode_probs: np.ndarray | None = None,
        target_y: float = 0.0,
        target_yaw: float = 0.0,
    ) -> MPCCommand:
        """Computes collision-avoiding (accel, steer) control from live ESDF + NN proposals."""
        N = self.cfg.horizon_steps
        ref_xy = self._select_safe_reference(esdf, traj_proposals, mode_probs)

        # Multi-hypothesis initial guesses: cruise, hard brake, left-swerve, right-swerve, warm-start
        seeds: list[np.ndarray] = []
        u_cruise = np.zeros((N, 2), dtype=np.float64)
        u_cruise[:, 0] = np.clip((self.cfg.target_speed_m_s - ego_speed) * 0.8, -2.0, 2.0)
        u_cruise[:, 1] = np.clip(target_yaw * 0.6, -self.cfg.max_steer_rad, self.cfg.max_steer_rad)
        seeds.append(u_cruise.ravel())

        u_brake = np.zeros((N, 2), dtype=np.float64)
        u_brake[:, 0] = self.cfg.min_accel_m_s2 * 0.9
        u_brake[:, 1] = np.clip(target_yaw * 0.5, -self.cfg.max_steer_rad, self.cfg.max_steer_rad)
        seeds.append(u_brake.ravel())

        for swerve, decel in ((0.28, -1.5), (-0.28, -1.5), (0.45, -4.0), (-0.45, -4.0)):
            u_sw = np.zeros((N, 2), dtype=np.float64)
            u_sw[:, 0] = decel
            u_sw[: N // 2, 1] = swerve
            u_sw[N // 2 :, 1] = -swerve * 0.7
            seeds.append(u_sw.ravel())

        if self._prev_u is not None:
            shifted = np.vstack([self._prev_u[1:], self._prev_u[-1:]])
            seeds.append(shifted.ravel())

        best_seed = min(
            seeds,
            key=lambda s: self._evaluate_cost(
                s, ego_speed, prev_steer, esdf, ref_xy, target_y, target_yaw
            )[0],
        )

        bounds = [
            (self.cfg.min_accel_m_s2, self.cfg.max_accel_m_s2),
            (-self.cfg.max_steer_rad, self.cfg.max_steer_rad),
        ] * N

        res = minimize(
            lambda u: self._evaluate_cost(
                u, ego_speed, prev_steer, esdf, ref_xy, target_y, target_yaw
            )[0],
            best_seed,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 10, "ftol": 1e-2},
        )

        opt_u = res.x.reshape(N, 2)
        states, accels, eff_steers = self._rollout(res.x, ego_speed, prev_steer)
        cost, min_clr = self._evaluate_cost(
            res.x, ego_speed, prev_steer, esdf, ref_xy, target_y, target_yaw
        )

        # Deterministic AEB override if immediate forward step still falls inside critical radius
        immediate_clr = esdf.query_clearance(1.5, 0.0, 0.25)
        accel_cmd = float(accels[0])
        steer_cmd = float(eff_steers[0])
        if immediate_clr < self.cfg.safety_radius_m + 0.15 and ego_speed > 0.5:
            accel_cmd = self.cfg.min_accel_m_s2

        self._prev_u = opt_u
        return MPCCommand(
            accel=accel_cmd,
            steer=steer_cmd,
            predicted_states=states,
            min_predicted_clearance=min_clr,
            cost=cost,
        )
