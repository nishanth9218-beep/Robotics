from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "amr_hardware"))

from amr_hardware.mock_sensors_core import raycast_warehouse_scan


class TestMockSensors(unittest.TestCase):
    def test_raycast_warehouse_scan_bounds(self) -> None:
        ranges = raycast_warehouse_scan(x=-7.5, y=-2.5, yaw=0.0, num_beams=360, max_range=12.0)
        self.assertEqual(len(ranges), 360)
        self.assertTrue(all(0.12 <= r <= 12.0 for r in ranges))
        # West wall at x=-10.0 is ~2.5m behind (-7.5, -2.5), beam index 0 points at -pi
        self.assertAlmostEqual(ranges[0], 2.5, delta=0.1)


if __name__ == "__main__":
    unittest.main()
