from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "amr_wms"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "amr_fleet"))

from amr_wms.wms_server import WMSBackend


class TestWMSBackend(unittest.TestCase):
    def test_hybrid_fleet_and_wms_order_and_battery_handoff(self) -> None:
        backend = WMSBackend()
        state = backend.get_state()
        self.assertEqual(len(state["robots"]), 6)  # 5 virtual + 1 physical amr_jetson
        self.assertIn("amr_jetson", state["robots"])

        order = backend.submit_order("dock_south", "packing_north", priority=5)
        self.assertTrue(order["ok"])
        state = backend.get_state()
        tid = order["task_id"]
        assigned = state["tasks"][tid]["robot"]
        self.assertIsNotNone(assigned)

        # Force low battery on assigned robot -> triggers charging + handoff
        res = backend.set_battery(assigned, 14.0)
        self.assertTrue(res["ok"])
        state2 = backend.get_state()
        self.assertEqual(state2["robots"][assigned]["status"], "EN_ROUTE_CHARGE")
        self.assertNotEqual(state2["tasks"][tid]["robot"], assigned)

        # Semantic obstacle injection
        sem = backend.add_semantic_obstacle({"label": "human", "x": 0.2, "y": 0.0, "radius": 0.45})
        self.assertTrue(sem["ok"])
        self.assertEqual(len(backend.get_state()["semantic"]), 1)


if __name__ == "__main__":
    unittest.main()
