from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drone_swarm.consensus.estimator_consensus import ConsensusTargetEKF
from drone_swarm.consensus.failure_detector import DecentralizedFailureDetector
from drone_swarm.consensus.task_consensus import CbbaTaskConsensus, SwarmTask
from drone_swarm.math3d import Vec3
from drone_swarm.types import DroneHealth


class TestConsensusAlgorithms(unittest.TestCase):
    def test_failure_detector_timeout_and_gossip_propagation(self) -> None:
        peers = [0, 1, 2, 3, 4]
        detectors = {
            i: DecentralizedFailureDetector(i, peers, suspected_timeout_s=0.8, offline_timeout_s=1.5)
            for i in peers
        }

        # Peers 0,1,3,4 keep exchanging heartbeats; drone 2 goes silent at t=1.0
        for step in range(30):
            t = step * 0.1
            for rx in peers:
                for tx in peers:
                    if tx == 2 and t >= 1.0:
                        continue
                    detectors[rx].observe_direct_heartbeat(tx, t)
                detectors[rx].step(t)

        # All surviving peers must confirm drone 2 OFFLINE
        for alive_id in [0, 1, 3, 4]:
            self.assertIn(2, detectors[alive_id].offline_ids())
            self.assertEqual(detectors[alive_id].confirmed_alive_ids(), [0, 1, 3, 4])

    def test_cbba_conflict_resolution_and_dead_winner_reallocation(self) -> None:
        tasks = [
            SwarmTask("sec_a", Vec3(0.0, 0.0, 10.0)),
            SwarmTask("sec_b", Vec3(30.0, 0.0, 10.0)),
            SwarmTask("sec_c", Vec3(60.0, 0.0, 10.0)),
        ]
        positions = {
            0: Vec3(1.0, 0.0, 10.0),
            1: Vec3(31.0, 0.0, 10.0),
            2: Vec3(59.0, 0.0, 10.0),
        }
        cbba = {i: CbbaTaskConsensus(i) for i in positions}
        alive = {0, 1, 2}

        for _ in range(4):
            for i in alive:
                cbba[i].build_bundle(tasks, positions[i], 100.0, alive, now_s=1.0)
            for i in alive:
                for j in alive:
                    if i != j:
                        cbba[i].merge_peer_bids(j, cbba[j].export_bids(), alive)

        assigned = {i: cbba[i].assigned_bundle[0] for i in alive}
        self.assertEqual(assigned, {0: "sec_a", 1: "sec_b", 2: "sec_c"})

        # Drone 1 dies -> tasks drop to {0, 2}, remaining drone can immediately reclaim sec_b
        alive_after = {0, 2}
        remaining_tasks = [tasks[1]]  # sec_b orphaned
        for _ in range(3):
            for i in alive_after:
                cbba[i].build_bundle(remaining_tasks, positions[i], 100.0, alive_after, now_s=3.0)
            cbba[0].merge_peer_bids(2, cbba[2].export_bids(), alive_after)
            cbba[2].merge_peer_bids(0, cbba[0].export_bids(), alive_after)

        winners = {cbba[i].winning_bids["sec_b"].winner_id for i in alive_after}
        self.assertEqual(len(winners), 1)
        self.assertIn(next(iter(winners)), alive_after)

    def test_cekf_consensus_across_sparse_ring_with_blind_drones(self) -> None:
        # 6 drones in a ring graph; ONLY drone 0 and drone 1 directly observe target
        n = 6
        ekfs = [ConsensusTargetEKF(i, initial_pos=Vec3(0.0, 0.0, 0.0)) for i in range(n)]
        true_pos = Vec3(18.0, -14.0, 0.0)
        true_vel = Vec3(1.2, 0.5, 0.0)
        dt = 0.1

        for k in range(50):
            t = k * dt
            cur = true_pos + true_vel * t
            for i in range(n):
                ekfs[i].predict(dt)
            ekfs[0].update_measurement(cur, t)
            ekfs[1].update_measurement(cur, t)

            snapshots = [e.export_state() for e in ekfs]
            for i in range(n):
                left = (i - 1) % n
                right = (i + 1) % n
                ekfs[i].fuse_consensus(
                    [snapshots[left], snapshots[right]],
                    self_degree=2,
                    neighbor_degrees=[2, 2],
                    now_s=t,
                )

        final_target = true_pos + true_vel * (49 * dt)
        # Even drone 3 (opposite side of ring, never saw target) must converge closely!
        err_blind = ekfs[3].get_estimate(4.9).position.dist_xy(final_target)
        self.assertLess(err_blind, 2.5)


if __name__ == "__main__":
    unittest.main()
