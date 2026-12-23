#!/usr/bin/env python3
"""Monitors EKF fusion consistency and detects wheel-slip or sensor dropouts."""

import math
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu

from amr_localization.ekf_core import PlanarEKF


def _yaw_from_quat(z: float, w: float) -> float:
    return 2.0 * math.atan2(z, w)


class EkfMonitorNode(Node):
    """Runs shadow PlanarEKF for NIS diagnostics and sensor rate monitoring."""

    def __init__(self) -> None:
        super().__init__("ekf_monitor_node")
        self.ekf = PlanarEKF()
        self.last_stamp: float | None = None
        self.last_wheel_time = self.get_clock().now()
        self.last_lidar_time = self.get_clock().now()
        self.last_imu_time = self.get_clock().now()
        self.wheel_slip_events = 0

        self.create_subscription(Odometry, "wheel/odom", self._on_wheel, 20)
        self.create_subscription(Odometry, "lidar/odom", self._on_lidar, 20)
        self.create_subscription(Imu, "imu/data", self._on_imu, qos_profile_sensor_data)
        self.pub_diag = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.create_timer(1.0, self._publish_diagnostics)

    def _step_predict(self) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.last_stamp is not None:
            dt = min(0.2, max(0.0, now - self.last_stamp))
            self.ekf.predict(dt)
        self.last_stamp = now

    def _on_wheel(self, msg: Odometry) -> None:
        self._step_predict()
        self.last_wheel_time = self.get_clock().now()
        diag = self.ekf.update_wheel_odom(
            msg.twist.twist.linear.x,
            msg.twist.twist.angular.z,
        )
        if not diag.accepted:
            self.wheel_slip_events += 1
            self.get_logger().warn(f"Wheel odometry outlier gated (NIS={diag.nis:.2f})")

    def _on_lidar(self, msg: Odometry) -> None:
        self._step_predict()
        self.last_lidar_time = self.get_clock().now()
        var_vx = max(1e-4, msg.twist.covariance[0])
        var_vyaw = max(1e-4, msg.twist.covariance[35])
        self.ekf.update_lidar_odom(
            msg.twist.twist.linear.x,
            msg.twist.twist.angular.z,
            var_vx=var_vx,
            var_vyaw=var_vyaw,
        )

    def _on_imu(self, msg: Imu) -> None:
        self._step_predict()
        self.last_imu_time = self.get_clock().now()
        yaw = _yaw_from_quat(msg.orientation.z, msg.orientation.w)
        self.ekf.update_imu(yaw, msg.angular_velocity.z)

    def _publish_diagnostics(self) -> None:
        now = self.get_clock().now()
        wheel_age = (now - self.last_wheel_time).nanoseconds * 1e-9
        lidar_age = (now - self.last_lidar_time).nanoseconds * 1e-9
        imu_age = (now - self.last_imu_time).nanoseconds * 1e-9

        status = DiagnosticStatus()
        status.name = f"{self.get_namespace().strip('/') or 'amr'}: EKF Sensor Fusion"
        stale = max(wheel_age, lidar_age, imu_age) > 1.5
        status.level = DiagnosticStatus.WARN if stale else DiagnosticStatus.OK
        status.message = "Sensor stream stale" if stale else "All 3 fusion inputs healthy"
        status.values = [
            KeyValue(key="wheel_odom_age_s", value=f"{wheel_age:.2f}"),
            KeyValue(key="lidar_odom_age_s", value=f"{lidar_age:.2f}"),
            KeyValue(key="imu_age_s", value=f"{imu_age:.2f}"),
            KeyValue(key="wheel_slip_gated_count", value=str(self.wheel_slip_events)),
        ]
        arr = DiagnosticArray()
        arr.header.stamp = now.to_msg()
        arr.status.append(status)
        self.pub_diag.publish(arr)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = EkfMonitorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
