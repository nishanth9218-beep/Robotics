from pathlib import Path
import py_compile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent


class TestWorkspaceConfigs(unittest.TestCase):
    def test_all_python_files_compile(self) -> None:
        py_files = list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").glob("*.py"))
        self.assertGreater(len(py_files), 10)
        for path in py_files:
            py_compile.compile(str(path), doraise=True)

    def test_urdf_and_sdf_parse_cleanly(self) -> None:
        for rel in (
            "src/amr_description/urdf/amr_rover.urdf.xacro",
            "src/amr_description/urdf/gazebo_plugins.xacro",
            "src/amr_description/urdf/ros2_control.xacro",
            "src/amr_hardware_cpp/amr_hardware_interface.xml",
            "src/amr_semantic_costmap/semantic_costmap_plugin.xml",
            "src/amr_gazebo/worlds/warehouse.sdf",
        ):
            tree = ET.parse(ROOT / rel)
            self.assertIsNotNone(tree.getroot())

    def test_cpp_plugins_zenoh_and_semantic_layer_wired(self) -> None:
        nav2_text = (ROOT / "src/amr_navigation/config/nav2_params.yaml").read_text()
        self.assertIn("amr_semantic_costmap::SemanticLayer", nav2_text)

        hw_xml = (ROOT / "src/amr_hardware_cpp/amr_hardware_interface.xml").read_text()
        self.assertIn("amr_hardware_cpp/DiffDriveSystemHardware", hw_xml)

        sim_df = (ROOT / "docker/Dockerfile.sim").read_text()
        jetson_df = (ROOT / "docker/Dockerfile.jetson").read_text()
        self.assertIn("rmw_zenoh_cpp", sim_df)
        self.assertIn("rmw_zenoh_cpp", jetson_df)

    def test_ros2_control_config_keeps_ekf_as_tf_owner(self) -> None:
        ctrl_text = (ROOT / "src/amr_hardware/config/ros2_control_controllers.yaml").read_text()
        self.assertIn("diff_drive_controller/DiffDriveController", ctrl_text)
        self.assertIn("enable_odom_tf: false", ctrl_text)
        self.assertIn("wheel_separation: 0.36", ctrl_text)
        self.assertIn("wheel_radius: 0.08", ctrl_text)

    def test_ekf_config_fuses_lidar_imu_and_wheel_odom(self) -> None:
        ekf_text = (ROOT / "src/amr_localization/config/ekf.yaml").read_text()
        self.assertIn("odom0: wheel/odom", ekf_text)
        self.assertIn("odom1: lidar/odom", ekf_text)
        self.assertIn("imu0: imu/data", ekf_text)

    def test_nav2_config_enables_mppi_dynamic_obstacles_and_collision_monitor(self) -> None:
        nav2_text = (ROOT / "src/amr_navigation/config/nav2_params.yaml").read_text()
        self.assertIn("nav2_mppi_controller::MPPIController", nav2_text)
        self.assertIn("observation_persistence: 0.0", nav2_text)
        self.assertIn("collision_monitor:", nav2_text)
        self.assertIn("cmd_vel_in_topic: \"cmd_vel_muxed\"", nav2_text)
        self.assertIn("nav2_smac_planner::SmacPlanner2D", nav2_text)

    def test_lean_nav2_and_twist_mux_configs(self) -> None:
        lean_text = (ROOT / "src/amr_navigation/config/nav2_params_lean.yaml").read_text()
        self.assertIn("RegulatedPurePursuitController", lean_text)
        self.assertIn("cmd_vel_in_topic: \"cmd_vel_muxed\"", lean_text)

        mux_text = (ROOT / "src/amr_navigation/config/twist_mux.yaml").read_text()
        self.assertIn("fleet_yield_cmd", mux_text)
        self.assertIn("priority: 100", mux_text)
        self.assertIn("priority: 50", mux_text)
        self.assertIn("priority: 10", mux_text)

    def test_warehouse_pgm_map_header_and_size(self) -> None:
        pgm = (ROOT / "src/amr_navigation/maps/warehouse_map.pgm").read_bytes()
        lines = pgm.split(b"\n", 3)
        self.assertEqual(lines[0], b"P5")
        self.assertEqual(lines[1], b"440 360")
        self.assertEqual(lines[2], b"255")
        self.assertEqual(len(lines[3]), 440 * 360)


if __name__ == "__main__":
    unittest.main()
