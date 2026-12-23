#!/usr/bin/env python3
"""Run GPS-denied P2P Tactical Urban Swarm Demo (Zenoh+Raft, 3D Voxels, Relay, Min-Snap, SE(3))."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drone_swarm.sim.tactical_report_html import generate_tactical_html_report
from drone_swarm.sim.tactical_swarm_sim import TacticalSwarmEngine


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Tactical GPS-Denied Urban Swarm Simulation")
    parser.add_argument("--num-drones", type=int, default=8)
    parser.add_argument("--duration", type=float, default=28.0)
    parser.add_argument("--html", type=str, default="/tmp/tactical_swarm_replay.html")
    args = parser.parse_args()

    engine = TacticalSwarmEngine(num_drones=args.num_drones)
    # Scripted adversarial test: kill GCS at t=5s, kill 3 drones at t=7s/11s/14s, toggle jammer at t=9s
    events = [
        (5.0, "kill_gcs", 0),
        (7.0, "kill_drone", 0),
        (9.0, "jammer_on", 0),
        (11.0, "kill_drone", 3),
        (14.0, "kill_drone", 5),
        (19.0, "jammer_off", 0),
    ]
    snaps = engine.run(duration_s=args.duration, dt=0.05, scripted_events=events)
    last = snaps[-1]
    print(f"=== Tactical GPS-Denied Swarm Summary (N={args.num_drones}) ===")
    print(f"Survivors:            {len(engine.alive_ids())}/{args.num_drones} (GCS={last.gcs_connected})")
    print(f"Raft Leader / Term:   D{last.raft_leader_id} / Term {last.raft_term}")
    print(f"3D Voxel Coverage:    {last.voxel_explored_pct:.2f}%")
    print(f"Min Separation:       {engine.min_inter_drone_dist_m:.2f} m (collisions={engine.collision_count})")
    print(f"Zenoh P2P TX / RX:    {engine.bus.messages_tx} / {engine.bus.messages_rx} (dropped={engine.bus.messages_dropped})")
    print(f"SE(3) Slalom Passes:  {engine.slalom_passes}")
    if args.html:
        out = generate_tactical_html_report(engine, args.html)
        print(f"Tactical C2 replay written to: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
