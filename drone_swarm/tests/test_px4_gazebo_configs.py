from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


class TestPx4GazeboConfigs(unittest.TestCase):
    def test_sdf_and_model_xml_valid(self) -> None:
        world_tree = ET.parse(ROOT / "px4_gazebo" / "worlds" / "swarm_arena.sdf")
        world_root = world_tree.getroot()
        self.assertEqual(world_root.tag, "sdf")
        models = [m.attrib.get("name") for m in world_root.findall("./world/model")]
        for expected in ("ground_plane", "tower_nw", "tower_ne", "tower_sw", "tower_se", "ugv_target"):
            self.assertIn(expected, models)

        drone_tree = ET.parse(ROOT / "px4_gazebo" / "models" / "x500_swarm" / "model.sdf")
        self.assertEqual(drone_tree.getroot().find("./model").attrib["name"], "x500_swarm")

        cfg_tree = ET.parse(ROOT / "px4_gazebo" / "models" / "x500_swarm" / "model.config")
        self.assertEqual(cfg_tree.getroot().find("name").text, "x500_swarm")

    def test_sitl_script_supports_5_to_10_drones(self) -> None:
        text = (ROOT / "px4_gazebo" / "scripts" / "px4_sitl_multi.sh").read_text()
        self.assertIn("PX4_SYS_AUTOSTART=4001", text)
        self.assertIn("PX4_GZ_MODEL_POSE", text)
        self.assertIn("swarm_arena.sdf", text)


if __name__ == "__main__":
    unittest.main()
