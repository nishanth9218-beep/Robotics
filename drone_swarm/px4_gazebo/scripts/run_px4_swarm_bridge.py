#!/usr/bin/env python3
"""Live PX4 SITL Offboard Swarm Controller Bridge.

Connects N autonomous SwarmAgent instances to N running PX4 SITL instances
over UDP MAVLink v2 (`127.0.0.1:14540+i`) while exchanging decentralized
consensus gossip over `EdgeMeshNetwork`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from drone_swarm.agent.swarm_agent import SwarmAgent, SwarmAgentConfig
from drone_swarm.math3d import Vec3
from drone_swarm.mavlink.mesh_network import EdgeMeshNetwork
from drone_swarm.mavlink.px4_bridge import Px4OffboardBridge
from drone_swarm.sim.world import SwarmWorld
from drone_swarm.types import DroneHealth, DroneTelemetry, MissionMode


def main() -> int:
    parser = argparse.ArgumentParser(description="Run decentralized SwarmAgents against live PX4 SITL")
    parser.add_argument("--num-drones", type=int, default=7)
    parser.add_argument("--mode", choices=["mapping", "tracking"], default="mapping")
    parser.add_argument("--base-port", type=int, default=14540)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--use-pymavlink", action="store_true")
    args = parser.parse_args()

    mode = MissionMode(args.mode)
    world = SwarmWorld()
    mesh = EdgeMeshNetwork(comm_range_m=75.0, packet_loss_prob=0.0)
    peer_ids = list(range(args.num_drones))
    spawns = world.spawn_positions(args.num_drones)

    bridges = [
        Px4OffboardBridge(
            drone_id=i,
            sitl_port=args.base_port + i,
            use_pymavlink=args.use_pymavlink,
        )
        for i in peer_ids
    ]
    agents = []
    for i in peer_ids:
        mesh.register_node(i, spawns[i])
        agents.append(
            SwarmAgent(
                config=SwarmAgentConfig(
                    drone_id=i,
                    peer_ids=peer_ids,
                    mission_mode=mode,
                ),
                mesh=mesh,
                obstacles=world.obstacles,
            )
        )

    # Pre-arm stream + OFFBOARD engage per PX4 safety spec
    print(f"Streaming initial setpoints and arming {args.num_drones} PX4 SITL drones...")
    for _ in range(25):
        for b in bridges:
            b.send_gcs_heartbeat()
            b.send_velocity_setpoint_enu(Vec3(0.0, 0.0, 0.5))
        time.sleep(0.05)

    for b in bridges:
        b.send_arm_and_offboard()

    dt = 0.05
    t0 = time.monotonic()
    try:
        while True:
            now_s = time.monotonic() - t0
            if now_s >= args.duration:
                break
            mesh.step(now_s)
            for i in peer_ids:
                tel = bridges[i].poll_telemetry(now_s) or DroneTelemetry(
                    drone_id=i,
                    position=bridges[i].latest_position,
                    velocity=bridges[i].latest_velocity,
                    battery_pct=bridges[i].latest_battery_pct,
                    health=DroneHealth.ALIVE,
                    timestamp=now_s,
                )
                mesh.update_node_position(i, tel.position)
                det = world.sense_target(tel.position, now_s) if mode == MissionMode.TRACKING else None
                cmd_vel = agents[i].step(now_s, dt, tel, target_detection=det)
                bridges[i].send_velocity_setpoint_enu(cmd_vel, time_boot_ms=int(now_s * 1000.0))
            time.sleep(dt)
    finally:
        for b in bridges:
            b.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
