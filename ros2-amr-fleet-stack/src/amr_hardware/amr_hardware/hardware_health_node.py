#!/usr/bin/env python3
"""Monitors physical Jetson Orin Nano rover sensors, MCU heartbeat, and thermals."""

from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, LaserScan


class HardwareHealthNode(Node):
    def __init__(self) -> None:
        super().__init__("hardware_health_node")
        now = self.get_clock().now()
        self.last_scan = now
        self.last_odom = now
        self.last_imu = now

        self.create_subscription(LaserScan, "scan", self._on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, "wheel/odom", self._on_odom, 10)
        self.create_subscription(Imu, "imu/data", self._on_imu, qos_profile_sensor_data)
        self.pub_diag = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.create_timer(1.0, self._check_health)

    def _on_scan(self, _msg: LaserScan) -> None:
        self.last_scan = self.get_clock().now()

    def _on_odom(self, _msg: Odometry) -> None:
        self.last_odom = self.get_clock().now()

    def _on_imu(self, _msg: Imu) -> None:
        self.last_imu = self.get_clock().now()

    @staticmethod
    def _read_jetson_temp_c() -> float | None:
        thermal_zone = Path("/sys/devices/virtual/thermal/thermal_zone0/temp")
        try:
            if thermal_zone.exists():
                return int(thermal_zone.read_text().strip()) / 1000.0
        except Exception:
            pass
        return None

    def _check_health(self) -> None:
        now = self.get_clock().now()
        scan_age = (now - self.last_scan).nanoseconds * 1e-9
        odom_age = (now - self.last_odom).nanoseconds * 1e-9
        imu_age = (now - self.last_imu).nanoseconds * 1e-9
        temp_c = self._read_jetson_temp_c()

        status = DiagnosticStatus()
        status.name = f"{self.get_namespace().strip('/') or 'amr'}: Jetson Hardware"
        unhealthy = max(scan_age, odom_age, imu_age) > 2.0 or (temp_c is not None and temp_c > 82.0)
        status.level = DiagnosticStatus.ERROR if unhealthy else DiagnosticStatus.OK
        status.message = "Hardware fault or stale sensor" if unhealthy else "Jetson + MCU + LiDAR nominal"
        status.values = [
            KeyValue(key="lidar_age_s", value=f"{scan_age:.2f}"),
            KeyValue(key="mcu_odom_age_s", value=f"{odom_age:.2f}"),
            KeyValue(key="imu_age_s", value=f"{imu_age:.2f}"),
            KeyValue(key="jetson_temp_c", value=f"{temp_c:.1f}" if temp_c is not None else "n/a"),
        ]
        arr = DiagnosticArray()
        arr.header.stamp = now.to_msg()
        arr.status.append(status)
        self.pub_diag.publish(arr)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = HardwareHealthNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
