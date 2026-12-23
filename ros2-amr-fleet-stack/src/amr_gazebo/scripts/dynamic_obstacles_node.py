#!/usr/bin/env python3
"""Drives dynamic warehouse obstacle carts in deterministic patrol loops."""

import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class DynamicObstaclesNode(Node):
    """Publishes smooth periodic Twist commands for moving warehouse carts."""

    def __init__(self) -> None:
        super().__init__("dynamic_obstacles_node")
        self.declare_parameter("speed_cart_1", 0.55)
        self.declare_parameter("period_cart_1", 14.0)
        self.declare_parameter("speed_cart_2", 0.45)
        self.declare_parameter("period_cart_2", 12.0)

        self.pub_cart_1 = self.create_publisher(Twist, "/dynamic_cart_1/cmd_vel", 10)
        self.pub_cart_2 = self.create_publisher(Twist, "/dynamic_cart_2/cmd_vel", 10)
        self.start_time = self.get_clock().now()
        self.timer = self.create_timer(0.1, self._on_timer)
        self.get_logger().info("Dynamic warehouse obstacles patrol active.")

    def _on_timer(self) -> None:
        elapsed = (self.get_clock().now() - self.start_time).nanoseconds * 1e-9

        v1_amp = float(self.get_parameter("speed_cart_1").value)
        p1 = max(1.0, float(self.get_parameter("period_cart_1").value))
        msg1 = Twist()
        msg1.linear.x = v1_amp * math.sin(2.0 * math.pi * elapsed / p1)
        self.pub_cart_1.publish(msg1)

        v2_amp = float(self.get_parameter("speed_cart_2").value)
        p2 = max(1.0, float(self.get_parameter("period_cart_2").value))
        msg2 = Twist()
        msg2.linear.x = v2_amp * math.sin(2.0 * math.pi * elapsed / p2)
        self.pub_cart_2.publish(msg2)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DynamicObstaclesNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
