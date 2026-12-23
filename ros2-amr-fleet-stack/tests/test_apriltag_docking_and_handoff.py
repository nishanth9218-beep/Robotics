import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "amr_fleet"))

from amr_fleet.apriltag_docking_core import AprilTagDockingController
from amr_fleet.fleet_core import ConflictZone, FleetCoordinator, StationPose


class TestAprilTagDockingAndHandoff(unittest.TestCase):
    def test_apriltag_visual_servoing_achieves_sub_5mm_alignment(self) -> None:
        ctrl = AprilTagDockingController(target_standoff_m=0.25, pos_tolerance_m=0.004)
        # Simulated robot pose relative to dock tag at origin (robot starts 0.90m back, 16cm off-center, 0.25 rad rotated)
        x_w, y_w, yaw_w = -0.90, -0.16, 0.25
        dt = 0.05
        docked = False

        for _ in range(350):
            # Transform tag (0, 0, 0) into robot frame (+X forward, +Y left)
            dx_w = -x_w
            dy_w = -y_w
            c = math.cos(-yaw_w)
            s = math.sin(-yaw_w)
            tag_x = c * dx_w - s * dy_w
            tag_y = s * dx_w + c * dy_w
            tag_yaw = -yaw_w

            step = ctrl.compute_velocity(tag_x, tag_y, tag_yaw)
            if step.docked:
                docked = True
                self.assertLess(abs(step.range_err_m), 0.005)
                self.assertLess(abs(step.lateral_err_m), 0.005)
                break

            x_w += step.vx * math.cos(yaw_w) * dt
            y_w += step.vx * math.sin(yaw_w) * dt
            yaw_w = (yaw_w + step.wz * dt + math.pi) % (2.0 * math.pi) - math.pi

        self.assertTrue(docked)

    def test_low_battery_pulls_active_robot_and_hands_off_order(self) -> None:
        stations = {
            "dock_south": StationPose("dock_south", -7.5, -2.5, 0.0),
            "packing_north": StationPose("packing_north", 7.5, 2.5, 3.14),
            "charging_bay": StationPose("charging_bay", -7.5, -6.0, 1.57),
        }
        coord = FleetCoordinator(stations, {"center": ConflictZone("center", -1.1, 1.6, -1.3, 1.3)})
        coord.register_robot("amr_01", -7.5, -2.5, 0.0)
        coord.register_robot("amr_02", -5.0, 0.0, 0.0)

        task = coord.submit_task("dock_south", "packing_north", priority=3)
        coord.assign_pending_tasks()
        self.assertEqual(coord.tasks[task.task_id].assigned_robot, "amr_01")

        # amr_01 battery drops below 20% while en route to pickup -> seamless handoff to amr_02!
        coord.update_robot_pose("amr_01", -7.0, -2.5, 0.0, battery_pct=16.0)
        dispatched = coord.assign_pending_tasks()
        by_robot = {rid: st.name for rid, _, st in dispatched}

        self.assertEqual(by_robot["amr_01"], "charging_bay")
        self.assertEqual(by_robot["amr_02"], "dock_south")
        self.assertEqual(coord.tasks[task.task_id].assigned_robot, "amr_02")
        self.assertEqual(coord.handoff_events[-1], (task.task_id, "amr_01", "amr_02"))


if __name__ == "__main__":
    unittest.main()
