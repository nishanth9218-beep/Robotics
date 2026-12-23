#!/usr/bin/env python3
"""CLI helper to submit single tasks or run a multi-AMR warehouse demo."""

import argparse
import json
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class TaskDispatcherCli(Node):
    def __init__(self) -> None:
        super().__init__("fleet_dispatch_cli")
        self.pub = self.create_publisher(String, "/fleet/task_request", 10)

    def send(self, pickup: str, dropoff: str, priority: int = 1) -> None:
        msg = String()
        msg.data = json.dumps({"pickup": pickup, "dropoff": dropoff, "priority": priority})
        self.pub.publish(msg)
        self.get_logger().info(f"Sent task: {pickup} -> {dropoff} (priority={priority})")


def main(args=None) -> None:
    parser = argparse.ArgumentParser(description="Dispatch warehouse tasks to the AMR fleet")
    parser.add_argument("--pickup", default="dock_south", help="Pickup station name")
    parser.add_argument("--dropoff", default="packing_north", help="Dropoff station name")
    parser.add_argument("--priority", type=int, default=1, help="Task priority")
    parser.add_argument("--demo", action="store_true", help="Dispatch 2 concurrent cross-warehouse missions")
    parsed, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = TaskDispatcherCli()
    time.sleep(0.5)

    if parsed.demo:
        node.send("dock_south", "packing_north", priority=2)
        time.sleep(0.3)
        node.send("dock_north", "packing_south", priority=1)
    else:
        node.send(parsed.pickup, parsed.dropoff, priority=parsed.priority)

    rclpy.spin_once(node, timeout_sec=0.3)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
