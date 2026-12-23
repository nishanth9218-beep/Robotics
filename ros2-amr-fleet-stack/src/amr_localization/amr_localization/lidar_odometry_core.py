"""High-speed 2D point-to-segment ICP scan-to-scan LiDAR odometry estimator.

Optimizations over naive O(N^2) ICP:
  1. O(N) 2D Spatial Hash Grid for constant-time nearest-neighbor lookups on ARM CPUs.
  2. Trimmed/Huber outlier rejection (drops worst residuals caused by moving warehouse
     carts/workers so dynamic obstacles do not corrupt ego-motion estimation).
  3. Adaptive RMSE-based covariance + degeneracy gating for robot_localization EKF.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple


Point2D = Tuple[float, float]


@dataclass
class ScanMatchResult:
    dx: float
    dy: float
    dtheta: float
    rmse: float
    matched_points: int
    converged: bool
    degenerate: bool
    cov_vx: float
    cov_vyaw: float


def polar_scan_to_points(
    ranges: Sequence[float],
    angle_min: float,
    angle_increment: float,
    range_min: float = 0.15,
    range_max: float = 11.5,
    stride: int = 2,
) -> List[Point2D]:
    """Convert LaserScan polar ranges to filtered 2D Cartesian points."""
    pts: List[Point2D] = []
    stride = max(1, stride)
    for i in range(0, len(ranges), stride):
        r = ranges[i]
        if not math.isfinite(r) or r < range_min or r > range_max:
            continue
        ang = angle_min + i * angle_increment
        pts.append((r * math.cos(ang), r * math.sin(ang)))
    return pts


def _transform_points(points: Sequence[Point2D], dx: float, dy: float, dtheta: float) -> List[Point2D]:
    c = math.cos(dtheta)
    s = math.sin(dtheta)
    return [(c * x - s * y + dx, s * x + c * y + dy) for x, y in points]


def _project_point_to_segment(p: Point2D, a: Point2D, b: Point2D) -> Point2D:
    abx = b[0] - a[0]
    aby = b[1] - a[1]
    len2 = abx * abx + aby * aby
    if len2 < 1e-8 or len2 > 0.25:
        return a
    u = ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len2
    u = max(0.0, min(1.0, u))
    return (a[0] + u * abx, a[1] + u * aby)


class _SpatialGrid2D:
    """O(1)-average spatial hash grid for 2D target scan points."""

    def __init__(self, points: Sequence[Point2D], cell_size: float) -> None:
        self.points = points
        self.inv_cell = 1.0 / max(1e-3, cell_size)
        self.buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for idx, (x, y) in enumerate(points):
            self.buckets[(math.floor(x * self.inv_cell), math.floor(y * self.inv_cell))].append(idx)

    def nearest_segment_point(
        self, sx: float, sy: float, max_d2: float
    ) -> Tuple[Point2D | None, float]:
        cx = math.floor(sx * self.inv_cell)
        cy = math.floor(sy * self.inv_cell)
        best_d2 = max_d2
        best_idx = -1

        for gx in (cx - 1, cx, cx + 1):
            for gy in (cy - 1, cy, cy + 1):
                for j in self.buckets.get((gx, gy), ()):
                    tx, ty = self.points[j]
                    dx = sx - tx
                    dy = sy - ty
                    d2 = dx * dx + dy * dy
                    if d2 < best_d2:
                        best_d2 = d2
                        best_idx = j

        if best_idx < 0:
            return None, max_d2

        best_pt = self.points[best_idx]
        n_tgt = len(self.points)
        for nb in (best_idx - 1, best_idx + 1):
            if 0 <= nb < n_tgt:
                proj = _project_point_to_segment((sx, sy), self.points[best_idx], self.points[nb])
                pd2 = (sx - proj[0]) ** 2 + (sy - proj[1]) ** 2
                if pd2 < best_d2:
                    best_d2 = pd2
                    best_pt = proj
        return best_pt, best_d2


def _solve_procrustes_2d(src: Sequence[Point2D], tgt: Sequence[Point2D]) -> Tuple[float, float, float]:
    """Closed-form 2D rigid alignment finding R(theta), t minimizing ||R(theta)*src + t - tgt||^2."""
    n = len(src)
    if n < 3:
        return 0.0, 0.0, 0.0

    sx_mean = sum(p[0] for p in src) / n
    sy_mean = sum(p[1] for p in src) / n
    tx_mean = sum(q[0] for q in tgt) / n
    ty_mean = sum(q[1] for q in tgt) / n

    a = 0.0
    b = 0.0
    for (sx, sy), (tx, ty) in zip(src, tgt):
        px = sx - sx_mean
        py = sy - sy_mean
        qx = tx - tx_mean
        qy = ty - ty_mean
        a += qx * px + qy * py
        b += qy * px - qx * py

    theta = math.atan2(b, a) if (abs(a) + abs(b)) > 1e-12 else 0.0
    c = math.cos(theta)
    s = math.sin(theta)
    dx = tx_mean - (c * sx_mean - s * sy_mean)
    dy = ty_mean - (s * sx_mean + c * sy_mean)
    return dx, dy, theta


def estimate_scan_motion(
    prev_pts: Sequence[Point2D],
    curr_pts: Sequence[Point2D],
    init_dx: float = 0.0,
    init_dy: float = 0.0,
    init_dtheta: float = 0.0,
    max_iterations: int = 20,
    max_corr_dist: float = 0.45,
    trim_fraction: float = 0.15,
    tol: float = 1e-4,
    min_matches: int = 20,
) -> ScanMatchResult:
    """Estimate robot motion from prev_pts frame to curr_pts frame via Trimmed PL-ICP."""
    if len(prev_pts) < min_matches or len(curr_pts) < min_matches:
        return ScanMatchResult(0.0, 0.0, 0.0, 9.99, 0, False, True, 1.0, 1.0)

    grid = _SpatialGrid2D(prev_pts, cell_size=max_corr_dist)
    max_d2 = max_corr_dist * max_corr_dist
    keep_ratio = max(0.5, min(1.0, 1.0 - trim_fraction))

    dx, dy, dtheta = init_dx, init_dy, init_dtheta
    converged = False
    rmse = 9.99
    matched_count = 0

    for _ in range(max_iterations):
        transformed = _transform_points(curr_pts, dx, dy, dtheta)
        pairs: List[Tuple[float, Point2D, Point2D]] = []
        for sx, sy in transformed:
            best_pt, d2 = grid.nearest_segment_point(sx, sy, max_d2)
            if best_pt is not None:
                pairs.append((d2, (sx, sy), best_pt))

        if len(pairs) < min_matches:
            return ScanMatchResult(0.0, 0.0, 0.0, 9.99, len(pairs), False, True, 1.0, 1.0)

        # Trimmed ICP: reject worst residual fraction (e.g., moving dynamic obstacles)
        if keep_ratio < 0.999 and len(pairs) > min_matches + 5:
            pairs.sort(key=lambda item: item[0])
            keep_n = max(min_matches, int(len(pairs) * keep_ratio))
            pairs = pairs[:keep_n]

        matched_count = len(pairs)
        rmse = math.sqrt(sum(p[0] for p in pairs) / matched_count)
        m_src = [p[1] for p in pairs]
        m_tgt = [p[2] for p in pairs]
        inc_dx, inc_dy, inc_dtheta = _solve_procrustes_2d(m_src, m_tgt)

        ci = math.cos(inc_dtheta)
        si = math.sin(inc_dtheta)
        new_dx = ci * dx - si * dy + inc_dx
        new_dy = si * dx + ci * dy + inc_dy
        new_dtheta = (dtheta + inc_dtheta + math.pi) % (2.0 * math.pi) - math.pi

        step = math.hypot(new_dx - dx, new_dy - dy) + abs(inc_dtheta)
        dx, dy, dtheta = new_dx, new_dy, new_dtheta
        if step < tol:
            converged = True
            break

    degenerate = (rmse > 0.12) or (matched_count < min_matches)
    if degenerate:
        cov_vx = 0.5
        cov_vyaw = 0.5
    else:
        scale = max(1.0, (rmse / 0.02) ** 2)
        cov_vx = min(0.2, 0.008 * scale)
        cov_vyaw = min(0.2, 0.015 * scale)

    return ScanMatchResult(
        dx=dx,
        dy=dy,
        dtheta=dtheta,
        rmse=rmse,
        matched_points=matched_count,
        converged=converged,
        degenerate=degenerate,
        cov_vx=cov_vx,
        cov_vyaw=cov_vyaw,
    )
