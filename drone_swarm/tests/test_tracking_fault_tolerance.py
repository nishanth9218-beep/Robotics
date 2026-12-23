from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drone_swarm.sim.orchestrator import SwarmSimulation
from drone_swarm.types import FaultEvent, FaultType, MissionMode


class TestTrackingFaultTolerance(unittest.TestCase):
    def test_eight_drone_target_tracking_reroutes_when_two_drones_drop_offline(self) -> None:
        faults = [
            FaultEvent(trigger_time_s=8.0, drone_id=1, fault_type=FaultType.OFFLINE),
            FaultEvent(trigger_time_s=16.0, drone_id=6, fault_type=FaultType.OFFLINE),
        ]
        sim = SwarmSimulation(
            num_drones=8,
            mode=MissionMode.TRACKING,
            faults=faults,
            packet_loss_prob=0.02,
            seed=7,
        )
        res = sim.run(duration_s=30.0, dt=0.05)

        self.assertEqual(res.metrics.collision_count, 0)
        self.assertGreater(res.metrics.min_inter_drone_dist_m, 1.4)
        self.assertLess(res.metrics.mean_tracking_error_m, 2.5)

        # Both offline drones detected cleanly by all 6 survivors
        self.assertIn(1, res.metrics.fault_detection_latencies_s)
        self.assertIn(6, res.metrics.fault_detection_latencies_s)

        # Verify surviving 6 drones re-spaced into 6 distinct orbit slots (orbit_6_k)
        last_snap = res.snapshots[-1]
        alive_tasks = {
            st[4] for did, st in last_snap.drones.items() if did not in (1, 6) and st[4] is not None
        }
        self.assertTrue(all(t.startswith("orbit_6_") for t in alive_tasks))
        self.assertEqual(len(alive_tasks), 6)


if __name__ == "__main__":
    unittest.main()
