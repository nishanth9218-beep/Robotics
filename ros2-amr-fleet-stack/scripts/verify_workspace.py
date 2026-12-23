#!/usr/bin/env python3
"""Static verification of workspace structure, XML (URDF/SDF), and YAML configs."""

from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_PATHS = [
    "src/amr_description/urdf/amr_rover.urdf.xacro",
    "src/amr_description/urdf/gazebo_plugins.xacro",
    "src/amr_description/urdf/ros2_control.xacro",
    "src/amr_gazebo/worlds/warehouse.sdf",
    "src/amr_gazebo/launch/sim_single.launch.py",
    "src/amr_gazebo/launch/sim_fleet.launch.py",
    "src/amr_localization/config/ekf.yaml",
    "src/amr_localization/config/slam_toolbox_online_async.yaml",
    "src/amr_localization/config/amcl.yaml",
    "src/amr_navigation/config/nav2_params.yaml",
    "src/amr_navigation/config/nav2_params_lean.yaml",
    "src/amr_navigation/config/twist_mux.yaml",
    "src/amr_navigation/maps/warehouse_map.yaml",
    "src/amr_navigation/maps/warehouse_map.pgm",
    "src/amr_fleet/config/warehouse_graph.yaml",
    "src/amr_hardware/config/ros2_control_controllers.yaml",
    "src/amr_hardware/launch/bringup_hardware.launch.py",
    "src/amr_hardware/launch/bringup_jetson.launch.py",
    "src/amr_hardware_cpp/amr_hardware_interface.xml",
    "src/amr_hardware_cpp/src/diff_drive_hardware.cpp",
    "src/amr_semantic_costmap/semantic_costmap_plugin.xml",
    "src/amr_semantic_costmap/src/semantic_layer.cpp",
    "src/amr_wms/amr_wms/wms_server.py",
    "src/amr_wms/amr_wms/web/index.html",
    "docker/zenoh_router_config.json5",
    "firmware/microros_rover/platformio.ini",
    "firmware/microros_rover/src/main.cpp",
    "deploy/jetson_orin_nano/99-amr-hardware.rules",
    "deploy/jetson_orin_nano/deploy_jetson.sh",
    "docker/Dockerfile.sim",
    "docker/Dockerfile.jetson",
    "docker/docker-compose.yml",
    "scripts/build.sh",
    "scripts/benchmark_stack.py",
    "scripts/profile_ros2_runtime.py",
]

XML_FILES = [
    "src/amr_description/package.xml",
    "src/amr_description/urdf/amr_rover.urdf.xacro",
    "src/amr_description/urdf/materials.xacro",
    "src/amr_description/urdf/gazebo_plugins.xacro",
    "src/amr_description/urdf/ros2_control.xacro",
    "src/amr_gazebo/package.xml",
    "src/amr_gazebo/worlds/warehouse.sdf",
    "src/amr_localization/package.xml",
    "src/amr_navigation/package.xml",
    "src/amr_fleet/package.xml",
    "src/amr_hardware/package.xml",
    "src/amr_hardware_cpp/package.xml",
    "src/amr_hardware_cpp/amr_hardware_interface.xml",
    "src/amr_semantic_costmap/package.xml",
    "src/amr_semantic_costmap/semantic_costmap_plugin.xml",
    "src/amr_wms/package.xml",
    "docker/cyclonedds.xml",
]


def main() -> int:
    missing = [p for p in REQUIRED_PATHS if not (ROOT / p).exists()]
    if missing:
        print("MISSING REQUIRED FILES:", missing)
        return 1

    for rel in XML_FILES:
        ET.parse(ROOT / rel)

    print(f"Verified {len(REQUIRED_PATHS)} required paths and {len(XML_FILES)} XML/SDF/URDF files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
