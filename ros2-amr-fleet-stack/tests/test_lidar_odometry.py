import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "amr_localization"))

from amr_localization.lidar_odometry_core import (
    estimate_scan_motion,
    polar_scan_to_points,
)


def _raycast_warehouse(robot_x: float, robot_y: float, robot_yaw: float, num_beams: int = 180) -> list[float]:
    """Raycast a 360-deg 2D LiDAR inside a rectangular warehouse room with an asymmetric rack."""
    # Axis-aligned walls: x in [-4.0, 5.0], y in [-3.5, 4.0], plus a rack box [1.2..2.2] x [1.0..2.0]
    segments = [
        ((-4.0, -3.5), (5.0, -3.5)),
        ((5.0, -3.5), (5.0, 4.0)),
        ((5.0, 4.0), (-4.0, 4.0)),
        ((-4.0, 4.0), (-4.0, -3.5)),
        ((1.2, 1.0), (2.2, 1.0)),
        ((2.2, 1.0), (2.2, 2.0)),
        ((2.2, 2.0), (1.2, 2.0)),
        ((1.2, 2.0), (1.2, 1.0)),
    ]
    ranges = []
    inc = 2.0 * math.pi / num_beams
    for i in range(num_beams):
        ang = robot_yaw - math.pi + i * inc
        dx = math.cos(ang)
        dy = math.sin(ang)
        best_t = 12.0
        for (x1, y1), (x2, y2) in segments:
            sx, sy = x2 - x1, y2 - y1
            denom = dx * sy - dy * sx
            if abs(denom) < 1e-9:
                continue
            qpx, qpy = x1 - robot_x, y1 - robot_y
            t = (qpx * sy - qpy * sx) / denom
            u = (qpx * dy - qpy * dx) / denom
            if t > 0.05 and 0.0 <= u <= 1.0 and t < best_t:
                best_t = t
        ranges.append(best_t)
    return ranges


class TestLidarOdometry(unittest.TestCase):
    def test_polar_scan_filters_invalid_ranges(self) -> None:
        ranges = [0.05, 1.0, float("inf"), 2.0, 25.0, 3.0]
        pts = polar_scan_to_points(
            ranges, angle_min=0.0, angle_increment=math.pi / 6, range_min=0.15, range_max=10.0, stride=1
        )
        self.assertEqual(len(pts), 3)

    def test_icp_recovers_planar_se2_displacement(self) -> None:
        num_beams = 360
        inc = 2.0 * math.pi / num_beams
        prev_ranges = _raycast_warehouse(0.0, 0.0, 0.0, num_beams=num_beams)
        true_dx, true_dy, true_dtheta = 0.08, -0.03, 0.06
        curr_ranges = _raycast_warehouse(true_dx, true_dy, true_dtheta, num_beams=num_beams)

        prev_pts = polar_scan_to_points(prev_ranges, -math.pi, inc, stride=2)
        curr_pts = polar_scan_to_points(curr_ranges, -math.pi, inc, stride=2)

        res = estimate_scan_motion(prev_pts, curr_pts, max_iterations=40, max_corr_dist=0.45)
        self.assertFalse(res.degenerate)
        self.assertAlmostEqual(res.dx, true_dx, delta=0.015)
        self.assertAlmostEqual(res.dy, true_dy, delta=0.015)
        self.assertAlmostEqual(res.dtheta, true_dtheta, delta=0.015)
        self.assertLess(res.rmse, 0.04)

    def test_insufficient_points_triggers_degenerate_high_covariance(self) -> None:
        res = estimate_scan_motion([(1.0, 0.0)], [(1.0, 0.0)], min_matches=20)
        self.assertTrue(res.degenerate)
        self.assertFalse(res.converged)
        self.assertGreaterEqual(res.cov_vx, 0.5)

    def test_trimmed_icp_resists_moving_dynamic_obstacles(self) -> None:
        num_beams = 360
        inc = 2.0 * math.pi / num_beams
        prev_ranges = _raycast_warehouse(0.0, 0.0, 0.0, num_beams=num_beams)
        true_dx, true_dy, true_dtheta = 0.07, 0.02, -0.05
        curr_ranges = _raycast_warehouse(true_dx, true_dy, true_dtheta, num_beams=num_beams)

        # Corrupt 12% of forward rays with a passing cart shifting between scans
        for k in range(155, 195):
            curr_ranges[k] = max(0.3, curr_ranges[k] - 0.35)

        prev_pts = polar_scan_to_points(prev_ranges, -math.pi, inc, stride=2)
        curr_pts = polar_scan_to_points(curr_ranges, -math.pi, inc, stride=2)

        res = estimate_scan_motion(prev_pts, curr_pts, max_iterations=40, trim_fraction=0.18)
        self.assertFalse(res.degenerate)
        self.assertAlmostEqual(res.dx, true_dx, delta=0.025)
        self.assertAlmostEqual(res.dy, true_dy, delta=0.025)
        self.assertAlmostEqual(res.dtheta, true_dtheta, delta=0.02)


if __name__ == "__main__":
    unittest.main()
