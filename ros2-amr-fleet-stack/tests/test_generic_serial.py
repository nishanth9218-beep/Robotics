import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "amr_hardware"))

from amr_hardware.generic_serial_core import (
    DiffDriveOdometryIntegrator,
    format_vel_command,
    parse_mcu_line,
    twist_to_wheel_speeds,
)


class TestGenericSerialBridge(unittest.TestCase):
    def test_twist_to_wheel_speeds_and_format(self) -> None:
        # Pure forward 0.8 m/s with r=0.08 -> both wheels at 10.0 rad/s
        wl, wr = twist_to_wheel_speeds(vx=0.8, wz=0.0, wheel_radius=0.08, wheel_separation=0.36)
        self.assertAlmostEqual(wl, 10.0, places=5)
        self.assertAlmostEqual(wr, 10.0, places=5)
        self.assertEqual(format_vel_command(wl, wr), "VEL 10.0000 10.0000\n")

        # Pure CCW rotation: right wheel faster forward, left wheel backward
        wl_r, wr_r = twist_to_wheel_speeds(vx=0.0, wz=1.0, wheel_radius=0.08, wheel_separation=0.36)
        self.assertLess(wl_r, 0.0)
        self.assertGreater(wr_r, 0.0)

    def test_parse_mcu_line(self) -> None:
        t = parse_mcu_line("ENC 1024 -512 0.1 -0.2 9.81 0.0 0.0 0.25\n")
        self.assertIsNotNone(t)
        self.assertEqual(t.left_ticks, 1024)
        self.assertEqual(t.right_ticks, -512)
        self.assertAlmostEqual(t.gz, 0.25)

        self.assertIsNone(parse_mcu_line("BAD 1 2"))
        self.assertIsNone(parse_mcu_line("ENC not_an_int 0"))

    def test_diff_drive_odometry_integrator_straight(self) -> None:
        odom = DiffDriveOdometryIntegrator(wheel_radius=0.08, wheel_separation=0.36, ticks_per_rev=2048.0)
        odom.update(0, 0, dt=0.02)
        # 1 full wheel revolution = 2*pi*0.08 m
        x, y, yaw, vx, vyaw = odom.update(2048, 2048, dt=1.0)
        expected_dist = 2.0 * math.pi * 0.08
        self.assertAlmostEqual(x, expected_dist, places=5)
        self.assertAlmostEqual(y, 0.0, places=5)
        self.assertAlmostEqual(yaw, 0.0, places=5)
        self.assertAlmostEqual(vx, expected_dist, places=5)
        self.assertAlmostEqual(vyaw, 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
