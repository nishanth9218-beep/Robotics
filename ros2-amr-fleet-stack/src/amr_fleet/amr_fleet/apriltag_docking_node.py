#!/usr/bin/env python3
"""ROS 2 AprilTag visual servoing node for < 5 mm precision charging dock alignment."""

import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
from std_msgs.msg import Bool

from amr_fleet.apriltag_docking_core import AprilTagDockingController


class AprilTagDockingNode(Node):
    def __init__(self) -> None:
        super().__init__("apriltag_docking_node")
        self.controller = AprilTagDockingController()
        self.active = False

        self.create_subscription(Bool, "dock_enable", self._on_enable, 10)
        self.create_subscription(PoseStamped, "apriltag_pose", self._on_tag_pose, 10)
        self.pub_cmd = self.create_publisher(Twist, "fleet_yield_cmd", 10)
        self.pub_docked = self.create_publisher(Bool, "docked", 10)

    def _on_enable(self, msg: Bool) -> None:
        self.active = bool(msg.data)
        if not self.active:
            self.pub_cmd.publish(Twist())

    def _on_tag_pose(self, msg: PoseStamped) -> None:
        if not self.active:
            return
        yaw = 2.0 * math.atan2(msg.pose.orientation.z, msg.pose.orientation.w)
        step = self.controller.compute_velocity(
            msg.pose.position.x,
            msg.pose.position.y,
            yaw,
        )
        cmd = Twist()
        cmd.linear.x = step.vx
        cmd.angular.z = step.wz
        self.pub_cmd.publish(cmd)

        done_msg = Bool()
        done_msg.data = step.docked
        self.pub_docked.publish(done_msg)
        if step.docked:
            self.active = False
            self.get_logger().info(
                f"Precision docked (< 5mm): dx={step.range_err_m*1000:.2f}mm, dy={step.lateral_err_m*1000:.2f}mm"
            )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AprilTagDockingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
