"""Distributed Consensus Extended Kalman Filter (CEKF) for target tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

from ..math3d import (
    Matrix,
    Vec3,
    mat_add,
    mat_eye,
    mat_inv,
    mat_mul,
    mat_scale,
    mat_sub,
    mat_transpose,
    mat_vec,
)


@dataclass
class TargetEstimate:
    position: Vec3
    velocity: Vec3
    covariance_trace: float
    confidence: float
    timestamp: float


class ConsensusTargetEKF:
    """Per-drone 4D constant-velocity Kalman filter + Metropolis consensus fusion.

    State vector: [x, y, vx, vy]^T (ground target in arena plane, z=0).
    Even when only 1-2 drones have the target inside their sensor footprint,
    Metropolis-Hastings weighted consensus propagates the state estimate
    across the multi-hop drone mesh.
    """

    def __init__(
        self,
        self_id: int,
        initial_pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        process_noise_q: float = 3.8,
        meas_noise_r: float = 0.5,
        consensus_gain: float = 0.40,
    ) -> None:
        self.self_id = self_id
        self.q = process_noise_q
        self.r = meas_noise_r
        self.consensus_gain = consensus_gain
        self.x: List[float] = [initial_pos.x, initial_pos.y, 0.0, 0.0]
        self.P: Matrix = mat_eye(4, 25.0)
        self.last_update_s: float = 0.0
        self.last_direct_obs_s: float = -1e9
        self.initialized = False

    def predict(self, dt: float, now_s: float | None = None) -> None:
        if dt <= 0.0:
            return
        if now_s is not None:
            self.last_update_s = now_s
        else:
            self.last_update_s += dt
        F = [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        dt2 = dt * dt
        dt3 = dt2 * dt * 0.5
        dt4 = dt2 * dt2 * 0.25
        Q = mat_scale(
            [
                [dt4, 0.0, dt3, 0.0],
                [0.0, dt4, 0.0, dt3],
                [dt3, 0.0, dt2, 0.0],
                [0.0, dt3, 0.0, dt2],
            ],
            self.q,
        )
        self.x = mat_vec(F, self.x)
        self.P = mat_add(mat_mul(mat_mul(F, self.P), mat_transpose(F)), Q)

    def update_measurement(self, meas_xy: Vec3, now_s: float, noise_std: float | None = None) -> None:
        """Ingest local onboard sensor detection (x, y) of the target."""
        if not self.initialized:
            self.x[0] = meas_xy.x
            self.x[1] = meas_xy.y
            self.initialized = True
        r_var = (noise_std if noise_std is not None else self.r) ** 2
        H = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ]
        R = mat_eye(2, r_var)
        Hx = mat_vec(H, self.x)
        y_res = [meas_xy.x - Hx[0], meas_xy.y - Hx[1]]
        Ht = mat_transpose(H)
        S = mat_add(mat_mul(mat_mul(H, self.P), Ht), R)
        K = mat_mul(mat_mul(self.P, Ht), mat_inv(S))
        Ky = mat_vec(K, y_res)
        self.x = [self.x[i] + Ky[i] for i in range(4)]
        I_KH = mat_sub(mat_eye(4, 1.0), mat_mul(K, H))
        self.P = mat_mul(I_KH, self.P)
        self.last_direct_obs_s = now_s
        self.last_update_s = now_s

    def export_state(self) -> Dict[str, object]:
        trace = sum(self.P[i][i] for i in range(4))
        return {
            "x": list(self.x),
            "trace": trace,
            "obs_t": self.last_direct_obs_s,
            "t": self.last_update_s,
            "init": self.initialized,
        }

    def fuse_consensus(
        self,
        neighbor_states: Sequence[Dict[str, object]],
        self_degree: int,
        neighbor_degrees: Sequence[int],
        now_s: float,
    ) -> None:
        """Metropolis-Hastings + precision-biased consensus across mesh neighbors."""
        if not neighbor_states:
            return
        delta = [0.0, 0.0, 0.0, 0.0]
        self_trace = max(0.05, sum(self.P[i][i] for i in range(4)))
        self_fresh = 1.0 if (now_s - self.last_direct_obs_s) < 0.6 else 0.25

        for st, deg_j in zip(neighbor_states, neighbor_degrees):
            if not st.get("init", False):
                continue
            raw_xj = st["x"]
            dt_lag = max(0.0, min(1.5, now_s - float(st.get("t", now_s))))
            x_j = [
                float(raw_xj[0]) + float(raw_xj[2]) * dt_lag,
                float(raw_xj[1]) + float(raw_xj[3]) * dt_lag,
                float(raw_xj[2]),
                float(raw_xj[3]),
            ]
            trace_j = max(0.05, float(st["trace"]))
            obs_tj = float(st["obs_t"])
            fresh_j = 1.0 if (now_s - obs_tj) < 0.6 else 0.25

            # Metropolis weight guarantees stability on time-varying topologies
            w_ij = 1.0 / (1.0 + max(self_degree, deg_j, 1))
            # Precision ratio biases toward peers actively observing the target
            info_ratio = min(2.5, (self_trace / trace_j) * (fresh_j / self_fresh))
            eff_w = min(0.65, self.consensus_gain * w_ij * info_ratio * 2.0)

            if not self.initialized:
                self.x = list(x_j)  # bootstrap immediately from informed peer
                self.initialized = True
                return

            for k in range(4):
                delta[k] += eff_w * (x_j[k] - self.x[k])

        for k in range(4):
            self.x[k] += delta[k]

        # Slightly reduce covariance when fused with informed neighbors
        if any(float(st.get("obs_t", -1e9)) > now_s - 0.6 for st in neighbor_states):
            self.P = mat_scale(self.P, 0.96)

    def get_estimate(self, now_s: float) -> TargetEstimate:
        trace = sum(self.P[i][i] for i in range(4))
        age = max(0.0, now_s - self.last_direct_obs_s)
        conf = max(0.05, min(1.0, 1.0 / (1.0 + 0.15 * age + 0.05 * trace)))
        return TargetEstimate(
            position=Vec3(self.x[0], self.x[1], 0.0),
            velocity=Vec3(self.x[2], self.x[3], 0.0),
            covariance_trace=trace,
            confidence=conf,
            timestamp=now_s,
        )
