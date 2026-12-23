#!/usr/bin/env python3
"""Deterministic local benchmark suite for EKF fusion, Trimmed 2D ICP, and Fleet scheduling.

Measures real per-cycle latency (mean, p95), effective throughput (Hz), and
simulated wheel-slip localization drift reduction (Wheel-only vs 3-sensor EKF).
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "amr_localization"))
sys.path.insert(0, str(ROOT / "src" / "amr_fleet"))
sys.path.insert(0, str(ROOT / "src" / "amr_hardware"))

from amr_fleet.cbs_solver import CBSSolver, WarehouseGridGraph
from amr_fleet.fleet_core import ConflictZone, FleetCoordinator, StationPose
from amr_hardware.mock_sensors_core import raycast_warehouse_scan
from amr_localization.ekf_core import PlanarEKF
from amr_localization.lidar_odometry_core import estimate_scan_motion, polar_scan_to_points


def _percentile(sorted_vals: list[float], pct: float) -> float:
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def benchmark_ekf_and_slip_drift(steps: int = 400) -> dict:
    """Simulate a 20 s straight+curved run (20 m) with 25% wheel-slip bursts."""
    rng = random.Random(42)
    dt = 0.05
    ekf = PlanarEKF(nis_gate_threshold=12.0)

    true_x, true_y, true_yaw = 0.0, 0.0, 0.0
    wheel_only_x, wheel_only_y, wheel_only_yaw = 0.0, 0.0, 0.0
    total_dist = 0.0
    latencies_ms: list[float] = []
    slip_gated = 0

    for k in range(steps):
        v_true = 1.0
        w_true = 0.15 * math.sin(k * 0.05)
        true_yaw = (true_yaw + w_true * dt + math.pi) % (2.0 * math.pi) - math.pi
        true_x += v_true * math.cos(true_yaw) * dt
        true_y += v_true * math.sin(true_yaw) * dt
        total_dist += v_true * dt

        # Inject a 3-second slick-floor wheel-slip episode (steps 120..180)
        slip_active = 120 <= k < 180
        v_wheel = (v_true * 2.8 if slip_active else v_true) + rng.gauss(0.0, 0.015)
        w_wheel = (w_true + 1.4 if slip_active else w_true) + rng.gauss(0.0, 0.02)

        wheel_only_yaw += w_wheel * dt
        wheel_only_x += v_wheel * math.cos(wheel_only_yaw) * dt
        wheel_only_y += v_wheel * math.sin(wheel_only_yaw) * dt

        v_lidar = v_true + rng.gauss(0.0, 0.012)
        w_lidar = w_true + rng.gauss(0.0, 0.015)
        yaw_imu = true_yaw + rng.gauss(0.0, 0.008)
        w_imu = w_true + rng.gauss(0.0, 0.006)

        t0 = time.perf_counter()
        ekf.predict(dt)
        w_diag = ekf.update_wheel_odom(v_wheel, w_wheel, var_vx=0.01, var_vyaw=0.02)
        ekf.update_lidar_odom(v_lidar, w_lidar, var_vx=0.008, var_vyaw=0.015)
        ekf.update_imu(yaw_imu, w_imu)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if not w_diag.accepted:
            slip_gated += 1

    wheel_err = math.hypot(wheel_only_x - true_x, wheel_only_y - true_y)
    ekf_err = math.hypot(ekf.x[0] - true_x, ekf.x[1] - true_y)
    lat_sorted = sorted(latencies_ms)
    return {
        "distance_m": round(total_dist, 2),
        "wheel_only_drift_pct": round(100.0 * wheel_err / total_dist, 2),
        "ekf_drift_pct": round(100.0 * ekf_err / total_dist, 2),
        "slip_outliers_gated": slip_gated,
        "mean_ms": round(statistics.mean(lat_sorted), 4),
        "p95_ms": round(_percentile(lat_sorted, 95), 4),
    }


def benchmark_lidar_icp(trials: int = 30) -> dict:
    """Measure O(N) spatial-hash Trimmed PL-ICP latency on 180-beam warehouse scans."""
    inc = (2.0 * math.pi) / 360.0
    prev_ranges = raycast_warehouse_scan(-5.0, -2.0, 0.0, num_beams=360)
    curr_ranges = raycast_warehouse_scan(-4.93, -2.02, 0.05, num_beams=360)
    # Inject 10% moving-obstacle rays
    for i in range(160, 196):
        curr_ranges[i] = max(0.3, curr_ranges[i] - 0.3)

    prev_pts = polar_scan_to_points(prev_ranges, -math.pi, inc, stride=2)
    curr_pts = polar_scan_to_points(curr_ranges, -math.pi, inc, stride=2)

    latencies_ms: list[float] = []
    last_rmse = 0.0
    for _ in range(trials):
        t0 = time.perf_counter()
        res = estimate_scan_motion(prev_pts, curr_pts, max_iterations=25, trim_fraction=0.15)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        last_rmse = res.rmse

    lat_sorted = sorted(latencies_ms)
    mean_ms = statistics.mean(lat_sorted)
    return {
        "points_per_scan": len(curr_pts),
        "mean_ms": round(mean_ms, 2),
        "p95_ms": round(_percentile(lat_sorted, 95), 2),
        "max_rate_hz": round(1000.0 / max(1e-3, mean_ms), 1),
        "rmse_m": round(last_rmse, 4),
    }


def benchmark_fleet_scheduler(num_tasks: int = 200) -> dict:
    stations = {
        f"s_{i}": StationPose(f"s_{i}", float(i % 10), float(i // 10), 0.0)
        for i in range(20)
    }
    zones = {"center": ConflictZone("center", 2.0, 5.0, 0.0, 2.0)}
    coord = FleetCoordinator(stations, zones)
    for r in range(10):
        coord.register_robot(f"amr_{r:02d}", float(r), 0.0, 0.0)
    for i in range(num_tasks):
        coord.submit_task(f"s_{i % 20}", f"s_{(i + 7) % 20}", priority=(i % 3) + 1)

    t0 = time.perf_counter()
    assigned = coord.assign_pending_tasks()
    res_ok, _ = coord.reserver.reserve_trajectory(
        "amr_00", [(float(t), 1.0, float(t)) for t in range(15)]
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "robots": 10,
        "queued_tasks": num_tasks,
        "assigned_batch": len(assigned),
        "reservation_ok": res_ok,
        "dispatch_ms": round(elapsed_ms, 3),
    }


def benchmark_cbs_5_robots() -> dict:
    blocked = {
        (1, 1), (1, 2), (2, 1), (2, 2),
        (4, 1), (5, 1), (4, 2), (5, 2),
        (1, 4), (1, 5), (2, 4), (2, 5),
        (4, 4), (5, 4), (4, 5), (5, 5),
    }
    graph = WarehouseGridGraph(width=7, height=7, blocked=blocked, cell_spacing_m=1.2)
    solver = CBSSolver(graph, max_expansions=4000)
    starts = {"amr_01": (0, 3), "amr_02": (6, 3), "amr_03": (3, 0), "amr_04": (3, 6), "amr_05": (1, 3)}
    goals = {"amr_01": (6, 3), "amr_02": (0, 3), "amr_03": (3, 6), "amr_04": (3, 0), "amr_05": (5, 3)}

    t0 = time.perf_counter()
    paths = solver.solve(starts, goals, max_time=60)
    solve_ms = (time.perf_counter() - t0) * 1000.0
    conflict_free = paths is not None and CBSSolver.find_first_conflict(paths) is None
    return {
        "robots_crossing": 5,
        "intersection_width_m": 1.2,
        "conflict_free": conflict_free,
        "solve_ms": round(solve_ms, 2),
    }


def main() -> None:
    ekf_res = benchmark_ekf_and_slip_drift()
    icp_res = benchmark_lidar_icp()
    fleet_res = benchmark_fleet_scheduler()
    cbs_res = benchmark_cbs_5_robots()

    print("=== EKF Sensor Fusion & Slip Rejection Benchmark ===")
    for k, v in ekf_res.items():
        print(f"  {k}: {v}")
    print("=== 2D Spatial-Hash Trimmed ICP Benchmark ===")
    for k, v in icp_res.items():
        print(f"  {k}: {v}")
    print("=== Fleet Scheduler & Time-Space Reservation Benchmark ===")
    for k, v in fleet_res.items():
        print(f"  {k}: {v}")
    print("=== 5-Robot CBS Narrow-Intersection MAPF Benchmark ===")
    for k, v in cbs_res.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
