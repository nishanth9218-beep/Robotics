"""Lightweight pure-Python 3D vector, matrix, and EKF math utilities."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class Vec3:
    """Immutable 3D Cartesian vector (ENU or NED meters / m/s)."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __add__(self, other: Vec3) -> Vec3:
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: Vec3) -> Vec3:
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __neg__(self) -> Vec3:
        return Vec3(-self.x, -self.y, -self.z)

    def __mul__(self, scalar: float) -> Vec3:
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)

    def __rmul__(self, scalar: float) -> Vec3:
        return self.__mul__(scalar)

    def __truediv__(self, scalar: float) -> Vec3:
        return Vec3(self.x / scalar, self.y / scalar, self.z / scalar)

    def dot(self, other: Vec3) -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: Vec3) -> Vec3:
        return Vec3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def norm_sq(self) -> float:
        return self.x * self.x + self.y * self.y + self.z * self.z

    def norm(self) -> float:
        return math.sqrt(self.norm_sq())

    def normalized(self, eps: float = 1e-9) -> Vec3:
        n = self.norm()
        if n < eps:
            return Vec3(0.0, 0.0, 0.0)
        return self / n

    def clamp_norm(self, max_norm: float) -> Vec3:
        n = self.norm()
        if n <= max_norm or n < 1e-12:
            return self
        return self * (max_norm / n)

    def dist_to(self, other: Vec3) -> float:
        return (self - other).norm()

    def dist_xy(self, other: Vec3) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def as_tuple(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.z)

    @classmethod
    def from_iter(cls, vals: Iterable[float]) -> Vec3:
        it = iter(vals)
        return cls(float(next(it)), float(next(it)), float(next(it)))


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def wrap_angle(rad: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def enu_to_ned(v: Vec3) -> Vec3:
    """Convert ENU (x=East, y=North, z=Up) to PX4 NED (x=North, y=East, z=Down)."""
    return Vec3(v.y, v.x, -v.z)


def ned_to_enu(v: Vec3) -> Vec3:
    """Convert PX4 NED (x=North, y=East, z=Down) to ENU (x=East, y=North, z=Up)."""
    return Vec3(v.y, v.x, -v.z)


# ---------------------------------------------------------------------------
# Small dense matrix operations (pure Python for zero-dependency portability)
# ---------------------------------------------------------------------------

Matrix = List[List[float]]


def mat_zeros(rows: int, cols: int) -> Matrix:
    return [[0.0] * cols for _ in range(rows)]


def mat_eye(n: int, scale: float = 1.0) -> Matrix:
    m = mat_zeros(n, n)
    for i in range(n):
        m[i][i] = scale
    return m


def mat_copy(a: Sequence[Sequence[float]]) -> Matrix:
    return [list(row) for row in a]


def mat_add(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def mat_sub(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    return [[a[i][j] - b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def mat_scale(a: Sequence[Sequence[float]], s: float) -> Matrix:
    return [[a[i][j] * s for j in range(len(a[0]))] for i in range(len(a))]


def mat_transpose(a: Sequence[Sequence[float]]) -> Matrix:
    rows, cols = len(a), len(a[0])
    return [[a[i][j] for i in range(rows)] for j in range(cols)]


def mat_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    rows, inner, cols = len(a), len(a[0]), len(b[0])
    out = mat_zeros(rows, cols)
    for i in range(rows):
        ai = a[i]
        oi = out[i]
        for k in range(inner):
            aik = ai[k]
            if aik == 0.0:
                continue
            bk = b[k]
            for j in range(cols):
                oi[j] += aik * bk[j]
    return out


def mat_vec(a: Sequence[Sequence[float]], v: Sequence[float]) -> List[float]:
    return [sum(row[j] * v[j] for j in range(len(v))) for row in a]


def mat_inv(a: Sequence[Sequence[float]]) -> Matrix:
    """Invert a small square matrix via Gauss-Jordan elimination with partial pivoting."""
    n = len(a)
    aug = [list(a[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            raise ValueError("Singular matrix in mat_inv")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        inv_p = 1.0 / pivot
        row_c = aug[col]
        for j in range(2 * n):
            row_c[j] *= inv_p
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            row_r = aug[r]
            for j in range(2 * n):
                row_r[j] -= factor * row_c[j]
    return [row[n:] for row in aug]


def mat_solve(a: Sequence[Sequence[float]], b: Sequence[float]) -> List[float]:
    """Solve linear system A x = b via Gaussian elimination with partial pivoting."""
    n = len(a)
    aug = [list(a[i]) + [float(b[i])] for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            raise ValueError("Singular matrix in mat_solve")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv_p = 1.0 / aug[col][col]
        row_c = aug[col]
        for j in range(col, n + 1):
            row_c[j] *= inv_p
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            row_r = aug[r]
            for j in range(col, n + 1):
                row_r[j] -= factor * row_c[j]
    return [aug[i][n] for i in range(n)]


# ---------------------------------------------------------------------------
# SO(3) rotation matrices, hat/vee maps, and quaternion utilities
# ---------------------------------------------------------------------------


def rot_from_cols(b1: Vec3, b2: Vec3, b3: Vec3) -> Matrix:
    """Build 3x3 rotation matrix R = [b1, b2, b3] from orthonormal body axes."""
    return [
        [b1.x, b2.x, b3.x],
        [b1.y, b2.y, b3.y],
        [b1.z, b2.z, b3.z],
    ]


def rot_col(r: Sequence[Sequence[float]], col: int) -> Vec3:
    return Vec3(r[0][col], r[1][col], r[2][col])


def rot_mul_vec(r: Sequence[Sequence[float]], v: Vec3) -> Vec3:
    return Vec3(
        r[0][0] * v.x + r[0][1] * v.y + r[0][2] * v.z,
        r[1][0] * v.x + r[1][1] * v.y + r[1][2] * v.z,
        r[2][0] * v.x + r[2][1] * v.y + r[2][2] * v.z,
    )


def so3_vee(skew: Sequence[Sequence[float]]) -> Vec3:
    """Inverse hat map from 3x3 skew-symmetric matrix to R^3 vector."""
    return Vec3(
        0.5 * (skew[2][1] - skew[1][2]),
        0.5 * (skew[0][2] - skew[2][0]),
        0.5 * (skew[1][0] - skew[0][1]),
    )


def so3_hat(v: Vec3) -> Matrix:
    """Hat map from R^3 vector to 3x3 skew-symmetric matrix."""
    return [
        [0.0, -v.z, v.y],
        [v.z, 0.0, -v.x],
        [-v.y, v.x, 0.0],
    ]


def rot_orthonormalize(r: Sequence[Sequence[float]]) -> Matrix:
    """Re-project 3x3 matrix onto SO(3) via polar/Gram-Schmidt normalization."""
    c0 = rot_col(r, 0).normalized()
    if c0.norm_sq() < 1e-12:
        c0 = Vec3(1.0, 0.0, 0.0)
    c2 = rot_col(r, 2)
    c1 = c2.cross(c0).normalized()
    if c1.norm_sq() < 1e-12:
        c1 = Vec3(0.0, 1.0, 0.0)
    c2 = c0.cross(c1).normalized()
    return rot_from_cols(c0, c1, c2)


def rot_to_euler(r: Sequence[Sequence[float]]) -> Tuple[float, float, float]:
    """Extract ZYX Euler angles (roll, pitch, yaw) in radians from R in SO(3)."""
    sy = clamp(-r[2][0], -1.0, 1.0)
    pitch = math.asin(sy)
    if abs(abs(sy) - 1.0) > 1e-6:
        roll = math.atan2(r[2][1], r[2][2])
        yaw = math.atan2(r[1][0], r[0][0])
    else:
        roll = math.atan2(-r[1][2], r[1][1])
        yaw = 0.0
    return (roll, pitch, yaw)


def euler_to_rot(roll: float, pitch: float, yaw: float) -> Matrix:
    """Build R = Rz(yaw) Ry(pitch) Rx(roll) in SO(3)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
