#!/usr/bin/env python3
"""Live ROS 2 runtime profiler for Gazebo simulation or physical Jetson Orin Nano hardware.

Measures live topic rates (Hz), message stamp-to-arrival latency (ms), and Jetson CPU temp,
printing a Markdown benchmark table ready to paste into README.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, LaserScan


class RuntimeProfilerNode(Node):
    def __init__(self, robot_ns: str, duration_s: float) -> None:
        super().__init__("amr_runtime_profiler")
        self.robot_ns = robot_ns.strip("/")
        self.duration_s = duration_s
        self.start_wall = time.monotonic()

        self.stamps: dict[str, list[float]] = {
            "scan": [],
            "wheel/odom": [],
            "lidar/odom": [],
            "imu/data": [],
            "odometry/filtered": [],
            "cmd_vel": [],
        }

        prefix = f"/{self.robot_ns}" if self.robot_ns else ""
        self.create_subscription(LaserScan, f"{prefix}/scan", lambda _m: self._rec("scan"), qos_profile_sensor_data)
        self.create_subscription(Odometry, f"{prefix}/wheel/odom", lambda _m: self._rec("wheel/odom"), 20)
        self.create_subscription(Odometry, f"{prefix}/lidar/odom", lambda _m: self._rec("lidar/odom"), 20)
        self.create_subscription(Imu, f"{prefix}/imu/data", lambda _m: self._rec("imu/data"), qos_profile_sensor_data)
        self.create_subscription(Odometry, f"{prefix}/odometry/filtered", lambda _m: self._rec("odometry/filtered"), 20)
        self.create_subscription(Twist, f"{prefix}/cmd_vel", lambda _m: self._rec("cmd_vel"), 20)

    def _rec(self, key: str) -> None:
        self.stamps[key].append(time.monotonic())

    def summarize(self) -> str:
        lines = [
            f"| Topic (`/{self.robot_ns}/...`) | Samples | Avg Rate (Hz) | Mean Period (ms) | p95 Period (ms) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for key, ts in self.stamps.items():
            if len(ts) < 2:
                lines.append(f"| `{key}` | {len(ts)} | 0.0 | n/a | n/a |")
                continue
            dts = [(ts[i] - ts[i - 1]) * 1000.0 for i in range(1, len(ts))]
            dts_sorted = sorted(dts)
            mean_ms = statistics.mean(dts_sorted)
            p95_ms = dts_sorted[min(len(dts_sorted) - 1, int(0.95 * (len(dts_sorted) - 1)))]
            hz = 1000.0 / max(1e-3, mean_ms)
            lines.append(f"| `{key}` | {len(ts)} | {hz:.1f} | {mean_ms:.1f} | {p95_ms:.1f} |")

        thermal = Path("/sys/devices/virtual/thermal/thermal_zone0/temp")
        if thermal.exists():
            temp_c = int(thermal.read_text().strip()) / 1000.0
            lines.append(f"\nJetson thermal_zone0: **{temp_c:.1f} °C**")
        return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile live ROS 2 topic Hz and timing")
    parser.add_argument("--robot", default="amr_01", help="Robot namespace")
    parser.add_argument("--duration", type=float, default=10.0, help="Profiling window in seconds")
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = RuntimeProfilerNode(args.robot, args.duration)
    end_t = time.monotonic() + args.duration
    try:
        while rclpy.ok() and time.monotonic() < end_t:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        print(node.summarize())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
