"""Pure-Python synthetic warehouse LiDAR raycaster for ros2_control_mock dry-runs."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Segment = Tuple[Tuple[float, float], Tuple[float, float]]

DEFAULT_WAREHOUSE_SEGMENTS: Tuple[Segment, ...] = (
    ((-10.0, -8.0), (10.0, -8.0)),
    ((10.0, -8.0), (10.0, 8.0)),
    ((10.0, 8.0), (-10.0, 8.0)),
    ((-10.0, 8.0), (-10.0, -8.0)),
    # West mid rack box [-4.8, -1.2] x [-0.5, 0.5]
    ((-4.8, -0.5), (-1.2, -0.5)),
    ((-1.2, -0.5), (-1.2, 0.5)),
    ((-1.2, 0.5), (-4.8, 0.5)),
    ((-4.8, 0.5), (-4.8, -0.5)),
    # East mid rack box [1.7, 5.3] x [-0.5, 0.5]
    ((1.7, -0.5), (5.3, -0.5)),
    ((5.3, -0.5), (5.3, 0.5)),
    ((5.3, 0.5), (1.7, 0.5)),
    ((1.7, 0.5), (1.7, -0.5)),
)


def raycast_warehouse_scan(
    x: float,
    y: float,
    yaw: float,
    num_beams: int = 360,
    max_range: float = 12.0,
    segments: Sequence[Segment] = DEFAULT_WAREHOUSE_SEGMENTS,
) -> List[float]:
    """Return 360-deg LaserScan ranges from pose (x, y, yaw) inside warehouse geometry."""
    ranges: List[float] = []
    inc = (2.0 * math.pi) / max(1, num_beams)
    for i in range(num_beams):
        ang = yaw - math.pi + i * inc
        dx = math.cos(ang)
        dy = math.sin(ang)
        best_t = max_range
        for (x1, y1), (x2, y2) in segments:
            sx, sy = x2 - x1, y2 - y1
            denom = dx * sy - dy * sx
            if abs(denom) < 1e-9:
                continue
            qpx, qpy = x1 - x, y1 - y
            t = (qpx * sy - qpy * sx) / denom
            u = (qpx * dy - qpy * dx) / denom
            if t > 0.12 and 0.0 <= u <= 1.0 and t < best_t:
                best_t = t
        ranges.append(best_t)
    return ranges
