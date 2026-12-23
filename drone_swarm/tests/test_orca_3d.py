import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drone_swarm.avoidance.orca_3d import NeighborAgent, Orca3DSolver
from drone_swarm.math3d import Vec3
from drone_swarm.types import CylinderObstacle


class TestOrca3D(unittest.TestCase):
    def test_eight_drone_antipodal_swap_zero_collisions(self) -> None:
        solver = Orca3DSolver(safety_radius_m=2.2, max_speed_mps=6.0)
        n = 8
        radius = 16.0
        pos = [
            Vec3(radius * math.cos(2 * math.pi * i / n), radius * math.sin(2 * math.pi * i / n), 10.0)
            for i in range(n)
        ]
        goals = [Vec3(-p.x, -p.y, 10.0) for p in pos]
        vel = [Vec3() for _ in range(n)]

        min_dist = float("inf")
        dt = 0.05
        for _ in range(260):
            new_vel = []
            for i in range(n):
                pref = (goals[i] - pos[i]).clamp_norm(5.0)
                neighbors = [
                    NeighborAgent(j, pos[j], vel[j], radius_m=0.65, cooperative=True)
                    for j in range(n)
                    if j != i
                ]
                v_safe = solver.compute_safe_velocity(pos[i], vel[i], pref, neighbors)
                new_vel.append(v_safe)
            vel = new_vel
            for i in range(n):
                pos[i] = pos[i] + vel[i] * dt
            for i in range(n):
                for j in range(i + 1, n):
                    min_dist = min(min_dist, pos[i].dist_to(pos[j]))

        self.assertGreater(min_dist, 1.5)
        for i in range(n):
            self.assertLess(pos[i].dist_to(goals[i]), 1.5)

    def test_static_obstacle_and_noncooperative_drone_avoidance(self) -> None:
        solver = Orca3DSolver(safety_radius_m=2.2, max_speed_mps=6.0)
        obs = [CylinderObstacle("pillar", (0.0, 0.0), radius_m=3.0, height_m=20.0)]
        ego_pos = Vec3(-12.0, 0.2, 10.0)
        ego_vel = Vec3(4.0, 0.0, 0.0)
        goal = Vec3(12.0, 0.0, 10.0)
        stalled_drone = NeighborAgent(
            drone_id=9,
            position=Vec3(6.0, 0.0, 10.0),
            velocity=Vec3(0.0, 0.0, -1.0),
            radius_m=0.65,
            cooperative=False,
        )

        dt = 0.05
        min_obs_clearance = float("inf")
        min_drone_dist = float("inf")
        for _ in range(180):
            pref = (goal - ego_pos).clamp_norm(5.0)
            ego_vel = solver.compute_safe_velocity(
                ego_pos, ego_vel, pref, neighbors=[stalled_drone], obstacles=obs
            )
            ego_pos = ego_pos + ego_vel * dt
            min_obs_clearance = min(min_obs_clearance, ego_pos.dist_xy(Vec3(0.0, 0.0, 0.0)) - 3.0)
            min_drone_dist = min(min_drone_dist, ego_pos.dist_to(stalled_drone.position))

        self.assertGreater(min_obs_clearance, 0.4)
        self.assertGreater(min_drone_dist, 1.5)
        self.assertLess(ego_pos.dist_xy(goal), 2.0)


if __name__ == "__main__":
    unittest.main()
