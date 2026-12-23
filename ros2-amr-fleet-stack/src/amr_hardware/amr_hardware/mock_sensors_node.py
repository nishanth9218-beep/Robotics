#!/usr/bin/env python3
"""Publishes synthetic LaserScan and Imu driven by wheel/odom in ros2_control_mock mode."""

import math
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, LaserScan

from amr_hardware.mock_sensors_core import raycast_warehouse_scan


class MockSensorsNode(Node):
    """Completes the sensor loop during hardware-free ros2_control_mock testing."""

    def __init__(self) -> None:
        super().__init__("mock_sensors_node")
        self.x = -7.5
        self.y = -2.5
        self.yaw = 0.0
        self.vyaw = 0.0

        self.create_subscription(Odometry, "wheel/odom", self._on_odom, 20)
        self.pub_scan = self.create_publisher(LaserScan, "scan", 10)
        self.pub_imu = self.create_publisher(Imu, "imu/data", 20)

        self.create_timer(0.1, self._publish_scan)  # 10 Hz LiDAR
        self.create_timer(0.02, self._publish_imu)  # 50 Hz IMU
        self.get_logger().info("MockSensorsNode active for hardware-free ros2_control dry-run.")

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose
        self.x = -7.5 + p.position.x
        self.y = -2.5 + p.position.y
        self.yaw = 2.0 * math.atan2(p.orientation.z, p.orientation.w)
        self.vyaw = msg.twist.twist.angular.z

    def _publish_scan(self) -> None:
        scan = LaserScan()
        scan.header.stamp = self.get_clock().now().to_msg()
        scan.header.frame_id = "lidar_link"
        scan.angle_min = -math.pi
        scan.angle_max = math.pi
        scan.angle_increment = (2.0 * math.pi) / 360.0
        scan.range_min = 0.12
        scan.range_max = 12.0
        scan.ranges = raycast_warehouse_scan(self.x, self.y, self.yaw, num_beams=360)
        self.pub_scan.publish(scan)

    def _publish_imu(self) -> None:
        imu = Imu()
        imu.header.stamp = self.get_clock().now().to_msg()
        imu.header.frame_id = "imu_link"
        imu.orientation.z = math.sin(self.yaw * 0.5)
        imu.orientation.w = math.cos(self.yaw * 0.5)
        imu.angular_velocity.z = self.vyaw
        imu.linear_acceleration.z = 9.81
        imu.orientation_covariance[8] = 0.005
        imu.angular_velocity_covariance[8] = 0.002
        self.pub_imu.publish(imu)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MockSensorsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
