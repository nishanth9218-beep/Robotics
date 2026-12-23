from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drone_swarm.sim.orchestrator import SwarmSimulation
from drone_swarm.types import FaultEvent, FaultType, MissionMode


class TestMappingFaultTolerance(unittest.TestCase):
    def test_seven_drone_mapping_survives_two_faults_with_zero_collisions(self) -> None:
        faults = [
            FaultEvent(trigger_time_s=8.0, drone_id=2, fault_type=FaultType.OFFLINE),
            FaultEvent(trigger_time_s=15.0, drone_id=5, fault_type=FaultType.MOTOR_DEGRADED),
        ]
        sim = SwarmSimulation(
            num_drones=7,
            mode=MissionMode.MAPPING,
            faults=faults,
            packet_loss_prob=0.02,
            seed=42,
        )
        res = sim.run(duration_s=45.0, dt=0.05)

        self.assertEqual(res.metrics.collision_count, 0)
        self.assertGreater(res.metrics.min_inter_drone_dist_m, 1.4)
        self.assertGreaterEqual(res.metrics.area_coverage_pct, 88.0)

        # Surviving drones must detect both faults within timeout window (< 2.5 s)
        self.assertIn(2, res.metrics.fault_detection_latencies_s)
        self.assertIn(5, res.metrics.fault_detection_latencies_s)
        self.assertLess(res.metrics.fault_detection_latencies_s[2], 2.5)
        self.assertLess(res.metrics.fault_detection_latencies_s[5], 2.5)

        # MAVLink packets were actually exchanged
        self.assertGreater(res.metrics.mavlink_packets_received, 1000)


if __name__ == "__main__":
    unittest.main()
