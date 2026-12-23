#!/usr/bin/env python3
"""CLI runner for 5-10 drone swarm simulations with fault injection & HTML replay."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drone_swarm.sim.orchestrator import SwarmSimulation
from drone_swarm.sim.report_html import generate_html_report
from drone_swarm.types import FaultEvent, FaultType, MissionMode


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Multi-Drone Swarm Fault-Tolerance Simulation")
    parser.add_argument("--num-drones", type=int, default=7, help="Swarm size (5..10)")
    parser.add_argument("--mode", choices=["mapping", "tracking"], default="mapping")
    parser.add_argument("--duration", type=float, default=35.0)
    parser.add_argument("--fault-time", type=float, default=10.0, help="Seconds before Drone 2 drops offline")
    parser.add_argument("--second-fault-time", type=float, default=18.0, help="Seconds before Drone 5 enters motor-degraded landing")
    parser.add_argument("--html", type=str, default="", help="Optional path to save interactive HTML5 replay")
    args = parser.parse_args()

    faults = [
        FaultEvent(trigger_time_s=args.fault_time, drone_id=2 % args.num_drones, fault_type=FaultType.OFFLINE),
        FaultEvent(trigger_time_s=args.second_fault_time, drone_id=5 % args.num_drones, fault_type=FaultType.MOTOR_DEGRADED),
    ]
    mode = MissionMode(args.mode)
    sim = SwarmSimulation(num_drones=args.num_drones, mode=mode, faults=faults)
    res = sim.run(duration_s=args.duration)

    m = res.metrics
    print(f"=== Swarm Simulation Summary ({args.mode.upper()}, N={args.num_drones}) ===")
    print(f"Duration:               {res.duration_s:.1f} s")
    print(f"Min Inter-Drone Dist:   {m.min_inter_drone_dist_m:.2f} m")
    print(f"Collisions / Near-Miss: {m.collision_count} / {m.near_miss_count}")
    if mode == MissionMode.MAPPING:
        print(f"Union Area Coverage:    {m.area_coverage_pct:.2f}%")
    else:
        print(f"Mean CEKF Target Error: {m.mean_tracking_error_m:.2f} m (max {m.max_tracking_error_m:.2f} m)")
    print(f"Fault Detect Latency:   {m.fault_detection_latencies_s}")
    print(f"MAVLink Packets TX/RX:  {m.mavlink_packets_sent} / {m.mavlink_packets_received} (dropped={m.mavlink_packets_dropped})")
    print(f"Max Consensus Epoch:    {m.consensus_epochs}")

    if args.html:
        out = generate_html_report(res, sim.world, args.html)
        print(f"Interactive HTML replay written to: {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
