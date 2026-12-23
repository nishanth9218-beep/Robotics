#!/usr/bin/env python3
"""Universal serial ROS 2 bridge for any Arduino/Pico/ESP32/STM32 motor controller."""

import math
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu

from amr_hardware.generic_serial_core import (
    DiffDriveOdometryIntegrator,
    format_vel_command,
    parse_mcu_line,
    twist_to_wheel_speeds,
)


class GenericSerialBridgeNode(Node):
    def __init__(self) -> None:
        super().__init__("generic_serial_bridge_node")
        self.declare_parameter("serial_port", "/dev/ttyUSB0")
        self.declare_parameter("baud_rate", 115200)
        self.declare_parameter("wheel_radius", 0.08)
        self.declare_parameter("wheel_separation", 0.36)
        self.declare_parameter("ticks_per_rev", 2048.0)

        port = str(self.get_parameter("serial_port").value)
        baud = int(self.get_parameter("baud_rate").value)
        self.wheel_radius = float(self.get_parameter("wheel_radius").value)
        self.wheel_separation = float(self.get_parameter("wheel_separation").value)
        ticks_per_rev = float(self.get_parameter("ticks_per_rev").value)

        self.integrator = DiffDriveOdometryIntegrator(
            self.wheel_radius, self.wheel_separation, ticks_per_rev
        )
        self.last_rx_time = time.monotonic()

        try:
            import serial  # type: ignore

            self.ser = serial.Serial(port, baud, timeout=0.02)
            self.get_logger().info(f"Connected generic serial MCU on {port} @ {baud}")
        except Exception as exc:
            self.ser = None
            self.get_logger().warn(f"Serial port {port} unavailable ({exc}); running dry-run bridge.")

        self.pub_odom = self.create_publisher(Odometry, "wheel/odom", 20)
        self.pub_imu = self.create_publisher(Imu, "imu/data_raw", 20)
        self.create_subscription(Twist, "cmd_vel", self._on_cmd_vel, 10)
        self.create_timer(0.02, self._poll_serial)

    def _on_cmd_vel(self, msg: Twist) -> None:
        wl, wr = twist_to_wheel_speeds(
            msg.linear.x, msg.angular.z, self.wheel_radius, self.wheel_separation
        )
        if self.ser is not None:
            self.ser.write(format_vel_command(wl, wr).encode("ascii"))

    def _poll_serial(self) -> None:
        if self.ser is None:
            return
        while self.ser.in_waiting:
            raw = self.ser.readline().decode("ascii", errors="ignore")
            telem = parse_mcu_line(raw)
            if telem is None:
                continue
            now_mono = time.monotonic()
            dt = max(1e-3, now_mono - self.last_rx_time)
            self.last_rx_time = now_mono

            x, y, yaw, vx, vyaw = self.integrator.update(telem.left_ticks, telem.right_ticks, dt)
            stamp = self.get_clock().now().to_msg()

            odom = Odometry()
            odom.header.stamp = stamp
            odom.header.frame_id = "odom"
            odom.child_frame_id = "base_footprint"
            odom.pose.pose.position.x = x
            odom.pose.pose.position.y = y
            odom.pose.pose.orientation.z = math.sin(yaw * 0.5)
            odom.pose.pose.orientation.w = math.cos(yaw * 0.5)
            odom.twist.twist.linear.x = vx
            odom.twist.twist.angular.z = vyaw
            odom.twist.covariance[0] = 0.015
            odom.twist.covariance[35] = 0.025
            self.pub_odom.publish(odom)

            imu = Imu()
            imu.header.stamp = stamp
            imu.header.frame_id = "imu_link"
            imu.linear_acceleration.x = telem.ax
            imu.linear_acceleration.y = telem.ay
            imu.linear_acceleration.z = telem.az
            imu.angular_velocity.x = telem.gx
            imu.angular_velocity.y = telem.gy
            imu.angular_velocity.z = telem.gz
            self.pub_imu.publish(imu)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GenericSerialBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
