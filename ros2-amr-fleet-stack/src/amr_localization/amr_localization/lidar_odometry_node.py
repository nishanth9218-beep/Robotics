#!/usr/bin/env python3
"""ROS 2 node wrapping 2D ICP scan matching to publish /<ns>/lidar/odom for EKF fusion."""

import math
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

from amr_localization.lidar_odometry_core import (
    Point2D,
    estimate_scan_motion,
    polar_scan_to_points,
)


class LidarOdometryNode(Node):
    """Computes scan-to-scan planar velocity & integrated odom for robot_localization."""

    def __init__(self) -> None:
        super().__init__("lidar_odometry_node")
        self.declare_parameter("scan_topic", "scan")
        self.declare_parameter("odom_topic", "lidar/odom")
        self.declare_parameter("odom_frame_id", "odom")
        self.declare_parameter("base_frame_id", "base_footprint")
        self.declare_parameter("scan_stride", 2)
        self.declare_parameter("max_corr_dist", 0.45)

        scan_topic = str(self.get_parameter("scan_topic").value)
        odom_topic = str(self.get_parameter("odom_topic").value)
        self.odom_frame = str(self.get_parameter("odom_frame_id").value)
        self.base_frame = str(self.get_parameter("base_frame_id").value)
        self.stride = int(self.get_parameter("scan_stride").value)
        self.max_corr_dist = float(self.get_parameter("max_corr_dist").value)

        self.prev_pts: list[Point2D] | None = None
        self.prev_stamp_ns: int | None = None
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0

        self.pub_odom = self.create_publisher(Odometry, odom_topic, 10)
        self.sub_scan = self.create_subscription(
            LaserScan, scan_topic, self._on_scan, qos_profile_sensor_data
        )
        self.get_logger().info(f"2D ICP LiDAR odometry listening on {scan_topic} -> {odom_topic}")

    def _on_scan(self, msg: LaserScan) -> None:
        curr_pts = polar_scan_to_points(
            msg.ranges,
            msg.angle_min,
            msg.angle_increment,
            range_min=max(0.15, msg.range_min),
            range_max=min(11.5, msg.range_max),
            stride=self.stride,
        )
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec

        if self.prev_pts is None or self.prev_stamp_ns is None:
            self.prev_pts = curr_pts
            self.prev_stamp_ns = stamp_ns
            return

        dt = (stamp_ns - self.prev_stamp_ns) * 1e-9
        if dt <= 1e-3 or dt > 1.0:
            self.prev_pts = curr_pts
            self.prev_stamp_ns = stamp_ns
            return

        res = estimate_scan_motion(
            self.prev_pts,
            curr_pts,
            max_corr_dist=self.max_corr_dist,
        )
        self.prev_pts = curr_pts
        self.prev_stamp_ns = stamp_ns

        if not res.degenerate:
            c = math.cos(self.yaw)
            s = math.sin(self.yaw)
            self.x += c * res.dx - s * res.dy
            self.y += s * res.dx + c * res.dy
            self.yaw = (self.yaw + res.dtheta + math.pi) % (2.0 * math.pi) - math.pi

        vx = res.dx / dt
        vy = res.dy / dt
        vyaw = res.dtheta / dt

        odom = Odometry()
        odom.header.stamp = msg.header.stamp
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame

        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.orientation.z = math.sin(self.yaw * 0.5)
        odom.pose.pose.orientation.w = math.cos(self.yaw * 0.5)

        odom.twist.twist.linear.x = vx
        odom.twist.twist.linear.y = vy
        odom.twist.twist.angular.z = vyaw

        # Diagonal twist covariance (6x6 row-major)
        odom.twist.covariance[0] = res.cov_vx
        odom.twist.covariance[7] = res.cov_vx * 2.0
        odom.twist.covariance[35] = res.cov_vyaw
        odom.pose.covariance[0] = 0.05
        odom.pose.covariance[7] = 0.05
        odom.pose.covariance[35] = 0.05

        self.pub_odom.publish(odom)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LidarOdometryNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
