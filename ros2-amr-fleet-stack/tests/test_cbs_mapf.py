from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "amr_fleet"))

from amr_fleet.cbs_solver import CBSSolver, WarehouseGridGraph


class TestCBSMapf(unittest.TestCase):
    def test_five_robots_cross_narrow_intersection_zero_deadlocks(self) -> None:
        # Narrow 1.2m intersection at (3, 3): racks block surrounding lanes except cross corridors
        blocked = {
            (1, 1), (1, 2), (2, 1), (2, 2),
            (4, 1), (5, 1), (4, 2), (5, 2),
            (1, 4), (1, 5), (2, 4), (2, 5),
            (4, 4), (5, 4), (4, 5), (5, 5),
        }
        graph = WarehouseGridGraph(width=7, height=7, blocked=blocked, cell_spacing_m=1.2)
        solver = CBSSolver(graph, max_expansions=4000)

        # 5 robots crossing through the narrow (3, 3) intersection simultaneously
        starts = {
            "amr_01": (0, 3),
            "amr_02": (6, 3),
            "amr_03": (3, 0),
            "amr_04": (3, 6),
            "amr_05": (1, 3),
        }
        goals = {
            "amr_01": (6, 3),
            "amr_02": (0, 3),
            "amr_03": (3, 6),
            "amr_04": (3, 0),
            "amr_05": (5, 3),
        }

        paths = solver.solve(starts, goals, max_time=60)
        self.assertIsNotNone(paths)
        assert paths is not None

        # Verify every robot reaches its exact goal
        for rid, goal in goals.items():
            self.assertEqual(paths[rid][0], starts[rid])
            self.assertEqual(paths[rid][-1], goal)

        # Verify mathematically ZERO vertex or edge-swap conflicts across all timesteps
        self.assertIsNone(CBSSolver.find_first_conflict(paths))


if __name__ == "__main__":
    unittest.main()
