from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drone_swarm.mapping.voxel_3d import VoxelMap3D
from drone_swarm.math3d import Vec3
from drone_swarm.planning.min_snap import generate_min_snap, plan_esdf_min_snap
from drone_swarm.types import ArenaBounds, WallBox


class TestVoxelAndMinSnap(unittest.TestCase):
    def test_voxel_raycast_esdf_frontiers_and_crdt_merge(self) -> None:
        bounds = ArenaBounds(-20.0, 20.0, -20.0, 20.0, 1.0, 14.0)
        walls = [WallBox("w1", 5.0, 6.0, -10.0, 10.0, 0.0, 12.0)]
        vmap_a = VoxelMap3D(bounds=bounds, voxel_size_m=2.0)
        vmap_b = VoxelMap3D(bounds=bounds, voxel_size_m=2.0)

        vmap_a.update_raycast_scan(Vec3(0.0, 0.0, 6.0), walls=walls, now_s=1.0, max_range_m=12.0)
        self.assertGreater(len(vmap_a.occupied_set), 0)
        self.assertGreater(len(vmap_a.free_set), 10)

        # ESDF near the wall at (4.5, 0, 6) should be small and point back toward -x
        dist, grad = vmap_a.query_esdf(Vec3(4.5, 0.0, 6.0), search_radius_m=6.0)
        self.assertLess(dist, 2.5)
        self.assertLess(grad.x, -0.2)

        # Frontiers must exist at boundary of scanned region
        frontiers = vmap_a.extract_frontiers()
        self.assertGreater(len(frontiers), 0)

        # CRDT delta merge replicates vmap_a into vmap_b
        deltas = vmap_a.pop_deltas(max_items=500)
        vmap_b.merge_deltas(deltas)
        self.assertEqual(vmap_b.occupied_set, vmap_a.occupied_set)
        self.assertEqual(vmap_b.free_set, vmap_a.free_set)

    def test_min_snap_c3_continuity_and_esdf_deflection(self) -> None:
        wps = [Vec3(0.0, 0.0, 5.0), Vec3(6.0, 4.0, 6.0), Vec3(14.0, 1.0, 5.5)]
        traj = generate_min_snap(wps, nominal_speed_mps=4.0)
        s0 = traj.sample(0.0)
        sf = traj.sample(traj.total_duration)
        self.assertLess(s0.position.dist_to(wps[0]), 1e-4)
        self.assertLess(sf.position.dist_to(wps[-1]), 1e-4)

        # Check C^2 velocity/acceleration continuity across interior knot
        t_knot = traj.durations[0]
        before = traj.sample(t_knot - 1e-4)
        after = traj.sample(t_knot + 1e-4)
        self.assertLess(before.position.dist_to(wps[1]), 1e-2)
        self.assertLess(before.velocity.dist_to(after.velocity), 0.05)
        self.assertLess(before.acceleration.dist_to(after.acceleration), 0.1)

        # ESDF obstacle repulsion shifts midpoint away from wall
        bounds = ArenaBounds(-20.0, 20.0, -20.0, 20.0, 1.0, 14.0)
        vmap = VoxelMap3D(bounds=bounds, voxel_size_m=1.5)
        wall = [WallBox("block", 4.0, 6.0, -2.0, 2.0, 0.0, 12.0)]
        for scan_pt in (Vec3(2.5, 0.0, 6.0), Vec3(5.0, 3.5, 6.0)):
            vmap.update_raycast_scan(scan_pt, walls=wall, now_s=1.0, max_range_m=8.0)

        safe_traj = plan_esdf_min_snap(Vec3(0.0, 0.0, 6.0), Vec3(10.0, 0.0, 6.0), vmap)
        mid_samp = safe_traj.sample(0.5 * safe_traj.total_duration)
        # Midpoint should be pushed off the x-axis or away from wall center (5, 0, 6)
        self.assertGreater(mid_samp.position.dist_to(Vec3(5.0, 0.0, 6.0)), 1.0)


if __name__ == "__main__":
    unittest.main()
