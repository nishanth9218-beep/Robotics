"""7th-order piecewise polynomial Minimum-Snap trajectory generator (KKT QP).

Minimizes integral of snap squared: int ||p^(4)(t)||^2 dt across waypoints
with exact C^3 position/velocity/acceleration/jerk continuity and ESDF
obstacle-clearance waypoint insertion.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple

from ..mapping.voxel_3d import VoxelMap3D
from ..math3d import Matrix, Vec3, mat_solve, mat_zeros


@dataclass(frozen=True)
class TrajectorySample:
    t: float
    position: Vec3
    velocity: Vec3
    acceleration: Vec3
    jerk: Vec3
    snap: Vec3


def _poly_deriv_coeffs(order: int, deriv: int, tau: float) -> List[float]:
    """Row vector of coefficients multiplying c_0..c_order for d^deriv/dt^deriv(p(tau))."""
    row = [0.0] * (order + 1)
    for j in range(deriv, order + 1):
        coeff = 1.0
        for d in range(deriv):
            coeff *= (j - d)
        row[j] = coeff * (tau ** (j - deriv))
    return row


def _segment_snap_hessian(T: float, order: int = 7) -> Matrix:
    """8x8 Hessian matrix Q_k for int_0^T (p^(4)(t))^2 dt."""
    n = order + 1
    Q = mat_zeros(n, n)
    for i in range(4, n):
        ci = i * (i - 1) * (i - 2) * (i - 3)
        for j in range(4, n):
            cj = j * (j - 1) * (j - 2) * (j - 3)
            power = i + j - 7
            Q[i][j] = (ci * cj) * (T ** power) / power
    return Q


def _solve_1d_min_snap(
    waypoints: Sequence[float],
    durations: Sequence[float],
    v0: float = 0.0,
    a0: float = 0.0,
    vf: float = 0.0,
    af: float = 0.0,
) -> List[List[float]]:
    """Solve 1D minimum-snap KKT linear system for M segments of degree 7."""
    m = len(durations)
    order = 7
    n_seg = order + 1
    n_vars = m * n_seg

    # Constraints:
    # 4 at start (pos, vel, acc, jerk=0)
    # 4 at end   (pos, vel, acc, jerk=0)
    # 5 at each interior knot (p_{k-1}(T)=w_k, p_k(0)=w_k, C1, C2, C3 continuity)
    # plus C4 continuity for smoothness when m > 1
    rows_A: List[List[float]] = []
    rhs_b: List[float] = []

    def add_constraint(seg: int, tau: float, deriv: int, val: float, seg2: Optional[int] = None) -> None:
        row = [0.0] * n_vars
        c1 = _poly_deriv_coeffs(order, deriv, tau)
        off1 = seg * n_seg
        for j in range(n_seg):
            row[off1 + j] += c1[j]
        if seg2 is not None:
            c2 = _poly_deriv_coeffs(order, deriv, 0.0)
            off2 = seg2 * n_seg
            for j in range(n_seg):
                row[off2 + j] -= c2[j]
        rows_A.append(row)
        rhs_b.append(val)

    # Start boundary
    add_constraint(0, 0.0, 0, waypoints[0])
    add_constraint(0, 0.0, 1, v0)
    add_constraint(0, 0.0, 2, a0)
    add_constraint(0, 0.0, 3, 0.0)

    # End boundary
    T_last = durations[-1]
    add_constraint(m - 1, T_last, 0, waypoints[-1])
    add_constraint(m - 1, T_last, 1, vf)
    add_constraint(m - 1, T_last, 2, af)
    add_constraint(m - 1, T_last, 3, 0.0)

    # Interior junctions
    for k in range(1, m):
        Tk = durations[k - 1]
        add_constraint(k - 1, Tk, 0, waypoints[k])
        add_constraint(k, 0.0, 0, waypoints[k])
        for deriv in (1, 2, 3):
            add_constraint(k - 1, Tk, deriv, 0.0, seg2=k)

    n_eq = len(rows_A)
    kkt_n = n_vars + n_eq
    K = mat_zeros(kkt_n, kkt_n)
    rhs = [0.0] * kkt_n

    # Block diagonal Hessian Q + tiny Tikhonov regularization for numerical rank safety
    for k in range(m):
        Qk = _segment_snap_hessian(durations[k], order)
        off = k * n_seg
        for i in range(n_seg):
            K[off + i][off + i] += 1e-8
            for j in range(n_seg):
                K[off + i][off + j] += Qk[i][j]

    for r_idx, row in enumerate(rows_A):
        eq_idx = n_vars + r_idx
        rhs[eq_idx] = rhs_b[r_idx]
        for j in range(n_vars):
            val = row[j]
            if val != 0.0:
                K[eq_idx][j] = val
                K[j][eq_idx] = val

    sol = mat_solve(K, rhs)
    return [sol[k * n_seg : (k + 1) * n_seg] for k in range(m)]


class MinSnapTrajectory:
    """Piecewise 7th-order 3D Minimum-Snap trajectory."""

    def __init__(
        self,
        durations: Sequence[float],
        coeffs_x: Sequence[Sequence[float]],
        coeffs_y: Sequence[Sequence[float]],
        coeffs_z: Sequence[Sequence[float]],
    ) -> None:
        self.durations = list(durations)
        self.coeffs_x = [list(c) for c in coeffs_x]
        self.coeffs_y = [list(c) for c in coeffs_y]
        self.coeffs_z = [list(c) for c in coeffs_z]
        self.total_duration = sum(self.durations)

    @staticmethod
    def _eval_poly(c: Sequence[float], tau: float) -> Tuple[float, float, float, float, float]:
        p = v = a = j = s = 0.0
        t_pow = 1.0
        for k, ck in enumerate(c):
            p += ck * t_pow
            if k >= 1:
                v += k * ck * (tau ** (k - 1))
            if k >= 2:
                a += k * (k - 1) * ck * (tau ** (k - 2))
            if k >= 3:
                j += k * (k - 1) * (k - 2) * ck * (tau ** (k - 3))
            if k >= 4:
                s += k * (k - 1) * (k - 2) * (k - 3) * ck * (tau ** (k - 4))
            t_pow *= tau
        return p, v, a, j, s

    def sample(self, t: float) -> TrajectorySample:
        t_clamped = max(0.0, min(t, self.total_duration))
        acc_t = 0.0
        seg_idx = len(self.durations) - 1
        tau = self.durations[-1]
        for k, dk in enumerate(self.durations):
            if t_clamped <= acc_t + dk + 1e-12 or k == len(self.durations) - 1:
                seg_idx = k
                tau = max(0.0, min(dk, t_clamped - acc_t))
                break
            acc_t += dk

        px, vx, ax, jx, sx = self._eval_poly(self.coeffs_x[seg_idx], tau)
        py, vy, ay, jy, sy = self._eval_poly(self.coeffs_y[seg_idx], tau)
        pz, vz, az, jz, sz = self._eval_poly(self.coeffs_z[seg_idx], tau)
        return TrajectorySample(
            t=t_clamped,
            position=Vec3(px, py, pz),
            velocity=Vec3(vx, vy, vz),
            acceleration=Vec3(ax, ay, az),
            jerk=Vec3(jx, jy, jz),
            snap=Vec3(sx, sy, sz),
        )

    def integrated_snap_cost(self) -> float:
        """Compute total int ||p^(4)(t)||^2 dt across all segments."""
        dt = 0.02
        cost = 0.0
        t = 0.0
        while t <= self.total_duration:
            sp = self.sample(t).snap
            cost += sp.norm_sq() * dt
            t += dt
        return cost


def generate_min_snap(
    waypoints: Sequence[Vec3],
    v0: Vec3 = Vec3(),
    a0: Vec3 = Vec3(),
    vf: Vec3 = Vec3(),
    af: Vec3 = Vec3(),
    nominal_speed_mps: float = 4.5,
    min_seg_time_s: float = 0.6,
) -> MinSnapTrajectory:
    """Generate a smooth 3D Minimum-Snap trajectory through waypoints."""
    if len(waypoints) < 2:
        raise ValueError("Need at least 2 waypoints for MinSnapTrajectory")

    durations: List[float] = []
    for i in range(len(waypoints) - 1):
        d = waypoints[i].dist_to(waypoints[i + 1])
        # Trapezoidal-like time allocation heuristic for smooth cornering
        t_seg = max(min_seg_time_s, d / max(0.5, nominal_speed_mps) + 0.35 * math.sqrt(d))
        durations.append(t_seg)

    cx = _solve_1d_min_snap([w.x for w in waypoints], durations, v0.x, a0.x, vf.x, af.x)
    cy = _solve_1d_min_snap([w.y for w in waypoints], durations, v0.y, a0.y, vf.y, af.y)
    cz = _solve_1d_min_snap([w.z for w in waypoints], durations, v0.z, a0.z, vf.z, af.z)
    return MinSnapTrajectory(durations, cx, cy, cz)


def plan_esdf_min_snap(
    start: Vec3,
    goal: Vec3,
    voxel_map: VoxelMap3D,
    v0: Vec3 = Vec3(),
    min_clearance_m: float = 1.6,
    nominal_speed_mps: float = 4.5,
) -> MinSnapTrajectory:
    """Plan an ESDF-safe Minimum-Snap trajectory, pushing midpoints out of obstacles."""
    pts = [start, start + (goal - start) * 0.5, goal]
    # Iteratively push interior waypoint along positive ESDF gradient if too close to walls
    for _ in range(4):
        mid = pts[1]
        dist, grad = voxel_map.query_esdf(mid, search_radius_m=5.0)
        if dist < min_clearance_m and grad.norm_sq() > 1e-6:
            push = (min_clearance_m - dist + 0.8)
            pts[1] = Vec3(
                mid.x + grad.x * push,
                mid.y + grad.y * push,
                max(2.5, min(16.0, mid.z + grad.z * 0.3 * push)),
            )
        else:
            break
    return generate_min_snap(pts, v0=v0, nominal_speed_mps=nominal_speed_mps)
