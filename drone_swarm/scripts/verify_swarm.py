#!/usr/bin/env python3
"""Static verification of PX4/Gazebo SDF, XML, and drone_swarm package files."""

from __future__ import annotations

from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PATHS = [
    "pyproject.toml",
    "Makefile",
    "configs/swarm_params.yaml",
    "px4_gazebo/worlds/swarm_arena.sdf",
    "px4_gazebo/models/x500_swarm/model.config",
    "px4_gazebo/models/x500_swarm/model.sdf",
    "px4_gazebo/scripts/px4_sitl_multi.sh",
    "px4_gazebo/scripts/run_px4_swarm_bridge.py",
    "px4_gazebo/scripts/uxrce_mavsdk_bridge.py",
    "px4_gazebo/docker/Dockerfile.px4_gazebo",
    "px4_gazebo/docker/docker-compose.yml",
    "src/drone_swarm/mavlink/mavlink_codec.py",
    "src/drone_swarm/mavlink/mesh_network.py",
    "src/drone_swarm/mavlink/px4_bridge.py",
    "src/drone_swarm/comms/rf_propagation.py",
    "src/drone_swarm/mapping/voxel_3d.py",
    "src/drone_swarm/planning/min_snap.py",
    "src/drone_swarm/planning/relay_planner.py",
    "src/drone_swarm/control/se3_controller.py",
    "src/drone_swarm/avoidance/orca_3d.py",
    "src/drone_swarm/consensus/failure_detector.py",
    "src/drone_swarm/consensus/task_consensus.py",
    "src/drone_swarm/consensus/estimator_consensus.py",
    "src/drone_swarm/consensus/zenoh_raft_gossip.py",
    "src/drone_swarm/missions/area_mapping.py",
    "src/drone_swarm/missions/target_tracking.py",
    "src/drone_swarm/agent/swarm_agent.py",
    "src/drone_swarm/sim/quadcopter_6dof.py",
    "src/drone_swarm/sim/orchestrator.py",
    "src/drone_swarm/sim/urban_world.py",
    "src/drone_swarm/sim/tactical_swarm_sim.py",
    "src/drone_swarm/gcs/tactical_gcs_server.py",
]

XML_FILES = [
    "px4_gazebo/worlds/swarm_arena.sdf",
    "px4_gazebo/models/x500_swarm/model.config",
    "px4_gazebo/models/x500_swarm/model.sdf",
]


def main() -> int:
    missing = [p for p in REQUIRED_PATHS if not (ROOT / p).exists()]
    if missing:
        print("MISSING REQUIRED FILES:", missing)
        return 1

    for rel in XML_FILES:
        ET.parse(ROOT / rel)

    print(f"Verified {len(REQUIRED_PATHS)} required paths and {len(XML_FILES)} SDF/XML files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
