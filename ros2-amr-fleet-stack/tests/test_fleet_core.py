from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "amr_fleet"))

from amr_fleet.fleet_core import ConflictZone, FleetCoordinator, StationPose


class TestFleetCoordinator(unittest.TestCase):
    def setUp(self) -> None:
        self.stations = {
            "dock_south": StationPose("dock_south", -7.5, -2.5, 0.0),
            "dock_north": StationPose("dock_north", -7.5, 2.5, 0.0),
            "packing_north": StationPose("packing_north", 7.5, 2.5, 3.14),
            "packing_south": StationPose("packing_south", 7.5, -2.5, 3.14),
            "charging_bay": StationPose("charging_bay", -7.5, -6.0, 1.57),
        }
        self.zones = {
            "central_intersection": ConflictZone("central_intersection", -1.1, 1.6, -1.3, 1.3)
        }
        self.coord = FleetCoordinator(self.stations, self.zones)
        self.coord.register_robot("amr_01", -7.0, -2.5, 0.0)
        self.coord.register_robot("amr_02", -7.0, 2.5, 0.0)

    def test_nearest_robot_assigned_and_two_phase_lifecycle(self) -> None:
        task = self.coord.submit_task("dock_north", "packing_south", priority=2)
        assignments = self.coord.assign_pending_tasks()
        self.assertEqual(len(assignments), 1)
        rid, assigned_task, target = assignments[0]
        # amr_02 is right next to dock_north
        self.assertEqual(rid, "amr_02")
        self.assertEqual(assigned_task.task_id, task.task_id)
        self.assertEqual(target.name, "dock_north")

        # Complete pickup -> should transition to dropoff leg
        dropoff_target = self.coord.mark_leg_completed("amr_02")
        self.assertIsNotNone(dropoff_target)
        self.assertEqual(dropoff_target.name, "packing_south")
        self.assertEqual(self.coord.robots["amr_02"].status, "EN_ROUTE_DROPOFF")

        # Complete dropoff -> robot returns to IDLE
        done = self.coord.mark_leg_completed("amr_02")
        self.assertIsNone(done)
        self.assertEqual(self.coord.robots["amr_02"].status, "IDLE")
        self.assertEqual(self.coord.tasks[task.task_id].status, "COMPLETED")

    def test_low_battery_robot_triggers_auto_charging(self) -> None:
        self.coord.update_robot_pose("amr_01", -7.5, -2.5, 0.0, battery_pct=10.0)
        self.coord.submit_task("dock_south", "packing_north")
        assignments = self.coord.assign_pending_tasks()
        by_robot = {rid: target.name for rid, _, target in assignments}
        self.assertEqual(by_robot["amr_01"], "charging_bay")
        self.assertEqual(by_robot["amr_02"], "dock_south")

        done = self.coord.mark_leg_completed("amr_01")
        self.assertIsNone(done)
        self.assertEqual(self.coord.robots["amr_01"].status, "CHARGING")

    def test_time_space_reservation_detects_corridor_conflict(self) -> None:
        ok1, conflict1 = self.coord.reserver.reserve_trajectory(
            "amr_01", [(0.0, 0.0, 1.0), (1.0, 0.0, 2.0), (2.0, 0.0, 3.0)]
        )
        self.assertTrue(ok1)
        self.assertIsNone(conflict1)

        # Opposing robot crossing cell (1, 0) at t=2s must be rejected atomically
        ok2, conflict2 = self.coord.reserver.reserve_trajectory(
            "amr_02", [(3.0, 0.0, 1.0), (1.0, 0.0, 2.0)]
        )
        self.assertFalse(ok2)
        self.assertIsNotNone(conflict2)

        # Same path at non-overlapping time horizon (t=6s+) succeeds
        ok3, _ = self.coord.reserver.reserve_trajectory(
            "amr_02", [(3.0, 0.0, 6.0), (1.0, 0.0, 7.0)]
        )
        self.assertTrue(ok3)

    def test_conflict_zone_lock_and_proximity_yield(self) -> None:
        # amr_01 enters central intersection -> acquires lock
        self.coord.update_robot_pose("amr_01", 0.0, 0.0, 0.0)
        self.assertEqual(self.coord.zone_locks.get("central_intersection"), "amr_01")

        # amr_02 approaches intersection -> must yield
        self.coord.update_robot_pose("amr_02", -1.7, 0.0, 0.0)
        must_yield, reason = self.coord.should_yield("amr_02")
        self.assertTrue(must_yield)
        self.assertIn("central_intersection", reason)

        # amr_01 exits -> lock releases, amr_02 no longer yields for zone
        self.coord.update_robot_pose("amr_01", 4.0, 0.0, 0.0)
        self.assertNotIn("central_intersection", self.coord.zone_locks)
        must_yield, _ = self.coord.should_yield("amr_02")
        self.assertFalse(must_yield)

        # Close proximity outside zone -> higher ID yields
        self.coord.update_robot_pose("amr_01", 4.0, 0.0, 0.0)
        self.coord.update_robot_pose("amr_02", 3.2, 0.0, 0.0)
        y2, r2 = self.coord.should_yield("amr_02")
        y1, _ = self.coord.should_yield("amr_01")
        self.assertTrue(y2)
        self.assertIn("proximity_yield", r2)
        self.assertFalse(y1)


if __name__ == "__main__":
    unittest.main()
