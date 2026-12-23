from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "px4_gazebo" / "scripts"))

from drone_swarm.math3d import Vec3
from drone_swarm.sim.tactical_swarm_sim import TacticalSwarmEngine
from uxrce_mavsdk_bridge import UxrceddsTopics, build_trajectory_setpoint_ned, build_visual_odometry_ned


class TestTacticalSwarmEndToEnd(unittest.TestCase):
    def test_swarm_survives_killing_gcs_and_three_drones_plus_jammer(self) -> None:
        engine = TacticalSwarmEngine(num_drones=8, seed=42)
        events = [
            (4.0, "kill_gcs", 0),
            (6.0, "kill_drone", 0),
            (8.0, "jammer_on", 0),
            (10.0, "kill_drone", 3),
            (13.0, "kill_drone", 5),
            (16.0, "jammer_off", 0),
        ]
        snaps = engine.run(duration_s=24.0, dt=0.05, scripted_events=events)
        last = snaps[-1]

        self.assertFalse(last.gcs_connected)
        self.assertEqual(len(engine.alive_ids()), 5)
        self.assertEqual(engine.collision_count, 0)
        self.assertGreater(engine.min_inter_drone_dist_m, 1.2)
        self.assertIsNotNone(last.raft_leader_id)
        self.assertIn(last.raft_leader_id, engine.alive_ids())
        self.assertGreater(last.voxel_explored_pct, 10.0)
        self.assertGreater(engine.bus.messages_rx, 200)

    def test_uxrce_dds_topic_and_vio_serialization(self) -> None:
        topics = UxrceddsTopics("px4_2")
        self.assertEqual(topics.trajectory_setpoint, "/px4_2/fmu/in/trajectory_setpoint")
        self.assertEqual(topics.vehicle_visual_odometry, "/px4_2/fmu/in/vehicle_visual_odometry")

        sp = build_trajectory_setpoint_ned(Vec3(4.0, 2.0, 6.0), Vec3(1.0, -1.0, 0.5), Vec3(0.0, 0.0, 0.0))
        self.assertEqual(sp["position"], [2.0, 4.0, -6.0])
        self.assertEqual(sp["velocity"], [-1.0, 1.0, -0.5])

        vio = build_visual_odometry_ned(Vec3(4.0, 2.0, 6.0), Vec3(0.0, 0.0, 0.0))
        self.assertEqual(vio["position"], [2.0, 4.0, -6.0])


if __name__ == "__main__":
    unittest.main()
