from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drone_swarm.comms.rf_propagation import RfChannelModel
from drone_swarm.consensus.zenoh_raft_gossip import RaftNode, RaftRole, ZenohPeerBus
from drone_swarm.math3d import Vec3
from drone_swarm.planning.relay_planner import CommunicationAwarePlanner
from drone_swarm.types import ArenaBounds, WallBox


class TestZenohRaftAndRelay(unittest.TestCase):
    def test_raft_survives_killing_leader_and_three_drones(self) -> None:
        rf = RfChannelModel()
        bus = ZenohPeerBus(rf_model=rf, seed=11)
        peers = list(range(7))
        nodes = [RaftNode(i, peers, bus) for i in peers]
        for i in peers:
            bus.register_peer(i, Vec3(float(i * 2), 0.0, 6.0))

        # Run initial election + commit frontier log
        for k in range(50):
            t = k * 0.05
            bus.step(t)
            for n in nodes:
                n.step(t)

        leaders = [n.drone_id for n in nodes if n.role == RaftRole.LEADER]
        self.assertEqual(len(leaders), 1)
        first_leader = leaders[0]
        nodes[first_leader].propose_command({"alloc": {"f1": 2}}, now_s=2.5)
        for k in range(10):
            t = 2.55 + k * 0.05
            bus.step(t)
            for n in nodes:
                n.step(t)

        # Kill the Raft leader + 2 other drones (3 of 7 dead!)
        victims = [first_leader] + [i for i in peers if i != first_leader][:2]
        for v in victims:
            nodes[v].set_offline(True)
            bus.set_peer_offline(v, True)

        # Surviving 4 drones must elect a new leader and commit redistributed frontiers
        for k in range(80):
            t = 3.1 + k * 0.05
            bus.step(t)
            for n in nodes:
                n.step(t)

        survivors = [i for i in peers if i not in victims]
        new_leaders = [n.drone_id for n in nodes if n.drone_id in survivors and n.role == RaftRole.LEADER]
        self.assertEqual(len(new_leaders), 1)
        new_leader = new_leaders[0]
        self.assertNotIn(new_leader, victims)

        entry = nodes[new_leader].propose_command({"alloc": {"f1": survivors[0]}}, now_s=7.2)
        self.assertIsNotNone(entry)
        for k in range(10):
            t = 7.25 + k * 0.05
            bus.step(t)
            for n in nodes:
                n.step(t)

        for s in survivors:
            self.assertEqual(nodes[s].latest_committed_command(), {"alloc": {"f1": survivors[0]}})

    def test_wall_attenuation_and_corner_relay_placement(self) -> None:
        rf = RfChannelModel()
        # Reinforced concrete wall (34 dB) between courtyard (x<10) and deep east corridor (x>10)
        walls = [WallBox("concrete_wall", 9.5, 10.5, -2.0, 22.0, 0.0, 14.0, rf_attenuation_db=34.0)]
        bounds = ArenaBounds(-30.0, 30.0, -30.0, 30.0, 1.5, 16.0)

        scout_pos = Vec3(22.0, 14.0, 6.5)
        backbone = [Vec3(0.0, 2.0, 6.5), Vec3(-4.0, -2.0, 6.5)]
        direct_lq = rf.evaluate_link(scout_pos, backbone[0], walls)
        self.assertEqual(direct_lq.wall_hits, 1)
        self.assertFalse(direct_lq.connected)

        planner = CommunicationAwarePlanner(rf_model=rf, relay_trigger_dbm=-72.0)
        positions = {0: backbone[0], 1: backbone[1], 2: Vec3(4.0, 0.0, 6.5), 3: scout_pos}
        endangered = planner.find_endangered_scout(positions, walls)
        self.assertIsNotNone(endangered)
        self.assertEqual(endangered[0], 3)

        relay_pt, bottleneck_rssi = planner.compute_optimal_relay_waypoint(
            scout_pos, backbone, walls, bounds, altitude_z=6.5
        )
        # Relay should move around the corner (y < -2 or y > 22) to achieve LOS to both!
        lq_to_scout = rf.evaluate_link(relay_pt, scout_pos, walls)
        lq_to_bb = rf.evaluate_link(relay_pt, backbone[0], walls)
        self.assertTrue(lq_to_scout.connected)
        self.assertTrue(lq_to_bb.connected)
        self.assertGreater(bottleneck_rssi, -78.0)


if __name__ == "__main__":
    unittest.main()
