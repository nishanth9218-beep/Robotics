"""Pure-Python 6-state planar Extended Kalman Filter for AMR sensor fusion.

State vector x = [px, py, yaw, vx, vy, vyaw]^T in odom/base_footprint frames.
Supports:
  - Nonlinear planar motion model prediction + analytical Jacobian
  - Wheel odometry updates (vx, vyaw)
  - LiDAR scan-matching odometry updates (vx, vyaw)
  - IMU updates (yaw, vyaw)
  - Normalized Innovation Squared (NIS) Mahalanobis chi-squared outlier gating
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Sequence, Tuple


def normalize_angle(angle: float) -> float:
    """Wrap angle in radians into [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _zeros(rows: int, cols: int) -> List[List[float]]:
    return [[0.0 for _ in range(cols)] for _ in range(rows)]


def _eye(n: int) -> List[List[float]]:
    m = _zeros(n, n)
    for i in range(n):
        m[i][i] = 1.0
    return m


def _mat_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> List[List[float]]:
    rows, inner, cols = len(a), len(b), len(b[0])
    out = _zeros(rows, cols)
    for i in range(rows):
        for k in range(inner):
            aik = a[i][k]
            if aik == 0.0:
                continue
            for j in range(cols):
                out[i][j] += aik * b[k][j]
    return out


def _mat_transpose(a: Sequence[Sequence[float]]) -> List[List[float]]:
    rows, cols = len(a), len(a[0])
    return [[a[i][j] for i in range(rows)] for j in range(cols)]


def _mat_add(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> List[List[float]]:
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def _mat_sub(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> List[List[float]]:
    return [[a[i][j] - b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def _mat_inv(m: Sequence[Sequence[float]]) -> List[List[float]]:
    """Invert small square matrix using Gauss-Jordan elimination with partial pivoting."""
    n = len(m)
    aug = [list(m[i]) + _eye(n)[i] for i in range(n)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("Singular innovation covariance matrix S")
        aug[col], aug[pivot] = aug[pivot], aug[col]

        div = aug[col][col]
        for j in range(2 * n):
            aug[col][j] /= div

        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                for j in range(2 * n):
                    aug[r][j] -= factor * aug[col][j]

    return [row[n:] for row in aug]


@dataclass
class UpdateDiagnostics:
    sensor: str
    accepted: bool
    nis: float
    innovation: Tuple[float, ...]


class PlanarEKF:
    """6-DOF planar Extended Kalman Filter fusing wheel odom, LiDAR odom, and IMU."""

    def __init__(
        self,
        process_noise_diag: Sequence[float] = (1e-3, 1e-3, 5e-4, 2e-2, 2e-2, 2e-2),
        nis_gate_threshold: float = 16.27,  # chi2(df=3, p=0.001)
    ) -> None:
        if len(process_noise_diag) != 6:
            raise ValueError("process_noise_diag must have 6 elements")
        self.x: List[float] = [0.0] * 6
        self.P: List[List[float]] = _eye(6)
        for i in range(6):
            self.P[i][i] = 0.05
        self.Q_base: List[float] = list(process_noise_diag)
        self.nis_gate_threshold = nis_gate_threshold

    def predict(self, dt: float) -> None:
        if dt <= 0.0:
            return
        px, py, yaw, vx, vy, vyaw = self.x
        cos_y = math.cos(yaw)
        sin_y = math.sin(yaw)

        # Constant-velocity planar kinematics
        next_px = px + (vx * cos_y - vy * sin_y) * dt
        next_py = py + (vx * sin_y + vy * cos_y) * dt
        next_yaw = normalize_angle(yaw + vyaw * dt)
        self.x = [next_px, next_py, next_yaw, vx, vy, vyaw]

        # Analytical Jacobian F = df/dx
        F = _eye(6)
        F[0][2] = (-vx * sin_y - vy * cos_y) * dt
        F[0][3] = cos_y * dt
        F[0][4] = -sin_y * dt
        F[1][2] = (vx * cos_y - vy * sin_y) * dt
        F[1][3] = sin_y * dt
        F[1][4] = cos_y * dt
        F[2][5] = dt

        Q = _zeros(6, 6)
        for i in range(6):
            Q[i][i] = self.Q_base[i] * max(dt, 1e-3)

        FP = _mat_mul(F, self.P)
        self.P = _mat_add(_mat_mul(FP, _mat_transpose(F)), Q)

    def update_linear(
        self,
        sensor_name: str,
        z: Sequence[float],
        indices: Sequence[int],
        R_diag: Sequence[float],
        angle_indices: Sequence[int] = (),
        gate: bool = True,
    ) -> UpdateDiagnostics:
        """Generic linear measurement update for subset of state indices."""
        m = len(indices)
        H = _zeros(m, 6)
        y = [0.0] * m
        for row, idx in enumerate(indices):
            H[row][idx] = 1.0
            diff = z[row] - self.x[idx]
            if idx in angle_indices:
                diff = normalize_angle(diff)
            y[row] = diff

        R = _zeros(m, m)
        for i in range(m):
            R[i][i] = max(float(R_diag[i]), 1e-9)

        HP = _mat_mul(H, self.P)
        S = _mat_add(_mat_mul(HP, _mat_transpose(H)), R)
        S_inv = _mat_inv(S)

        # Normalized Innovation Squared: y^T * S^-1 * y
        nis = 0.0
        for i in range(m):
            for j in range(m):
                nis += y[i] * S_inv[i][j] * y[j]

        if gate and nis > self.nis_gate_threshold:
            return UpdateDiagnostics(
                sensor=sensor_name,
                accepted=False,
                nis=nis,
                innovation=tuple(y),
            )

        PHt = _mat_mul(self.P, _mat_transpose(H))
        K = _mat_mul(PHt, S_inv)

        for i in range(6):
            for j in range(m):
                self.x[i] += K[i][j] * y[j]
        self.x[2] = normalize_angle(self.x[2])

        # Joseph form covariance update for numerical stability: (I - KH)P(I - KH)^T + KRK^T
        I_KH = _mat_sub(_eye(6), _mat_mul(K, H))
        term1 = _mat_mul(_mat_mul(I_KH, self.P), _mat_transpose(I_KH))
        term2 = _mat_mul(_mat_mul(K, R), _mat_transpose(K))
        self.P = _mat_add(term1, term2)

        return UpdateDiagnostics(
            sensor=sensor_name,
            accepted=True,
            nis=nis,
            innovation=tuple(y),
        )

    def update_wheel_odom(
        self, vx: float, vyaw: float, var_vx: float = 0.01, var_vyaw: float = 0.02
    ) -> UpdateDiagnostics:
        return self.update_linear(
            "wheel_odom",
            z=(vx, 0.0, vyaw),
            indices=(3, 4, 5),
            R_diag=(var_vx, 0.005, var_vyaw),
        )

    def update_lidar_odom(
        self, vx: float, vyaw: float, var_vx: float = 0.008, var_vyaw: float = 0.015
    ) -> UpdateDiagnostics:
        return self.update_linear(
            "lidar_odom",
            z=(vx, vyaw),
            indices=(3, 5),
            R_diag=(var_vx, var_vyaw),
        )

    def update_imu(
        self, yaw: float, vyaw: float, var_yaw: float = 0.005, var_vyaw: float = 0.002
    ) -> UpdateDiagnostics:
        return self.update_linear(
            "imu",
            z=(yaw, vyaw),
            indices=(2, 5),
            R_diag=(var_yaw, var_vyaw),
            angle_indices=(2,),
        )
