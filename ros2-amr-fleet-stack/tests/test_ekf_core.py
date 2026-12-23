import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "amr_localization"))

from amr_localization.ekf_core import PlanarEKF, normalize_angle


class TestPlanarEKF(unittest.TestCase):
    def test_predict_and_multisenor_fusion_straight_line(self) -> None:
        ekf = PlanarEKF()
        dt = 0.05
        # Simulate robot driving straight at vx = 0.8 m/s for 2.0 s (40 steps)
        for _ in range(40):
            ekf.predict(dt)
            w_diag = ekf.update_wheel_odom(vx=0.80, vyaw=0.0)
            l_diag = ekf.update_lidar_odom(vx=0.81, vyaw=0.0)
            i_diag = ekf.update_imu(yaw=0.0, vyaw=0.0)
            self.assertTrue(w_diag.accepted)
            self.assertTrue(l_diag.accepted)
            self.assertTrue(i_diag.accepted)

        px, py, yaw, vx, _, vyaw = ekf.x
        self.assertAlmostEqual(px, 1.6, delta=0.15)
        self.assertAlmostEqual(py, 0.0, delta=0.05)
        self.assertAlmostEqual(yaw, 0.0, delta=0.05)
        self.assertAlmostEqual(vx, 0.805, delta=0.03)
        self.assertAlmostEqual(vyaw, 0.0, delta=0.03)

    def test_wheel_slip_outlier_gated_by_nis(self) -> None:
        ekf = PlanarEKF(nis_gate_threshold=12.0)
        for _ in range(10):
            ekf.predict(0.05)
            ekf.update_wheel_odom(vx=0.5, vyaw=0.0)
            ekf.update_lidar_odom(vx=0.5, vyaw=0.0)

        # Sudden impossible wheel spin spike (wheel slip on slick warehouse floor)
        slip_diag = ekf.update_wheel_odom(vx=4.5, vyaw=3.0, var_vx=0.005, var_vyaw=0.005)
        self.assertFalse(slip_diag.accepted)
        self.assertGreater(slip_diag.nis, 12.0)
        # State estimate should remain stable near 0.5 m/s
        self.assertAlmostEqual(ekf.x[3], 0.5, delta=0.1)

    def test_yaw_angle_wrapping_across_pi(self) -> None:
        ekf = PlanarEKF()
        ekf.x[2] = math.pi - 0.05
        diag = ekf.update_imu(yaw=-math.pi + 0.05, vyaw=0.0)
        self.assertTrue(diag.accepted)
        # Innovation should be +0.10 rad, not -6.18 rad
        self.assertAlmostEqual(diag.innovation[0], 0.10, delta=1e-6)
        self.assertAlmostEqual(abs(normalize_angle(ekf.x[2])), math.pi, delta=0.1)


if __name__ == "__main__":
    unittest.main()
