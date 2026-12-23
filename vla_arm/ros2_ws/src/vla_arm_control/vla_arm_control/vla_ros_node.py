#!/usr/bin/env python3
"""ROS 2 Jazzy node running ONNX Runtime PointCloudVLA + System 2 planner at 30 Hz."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64, String


class VlaRosNode(Node):
    """Publishes SE(3) + gripper targets from ONNX PointCloudVLA to C++ ros2_control bridge."""

    def __init__(self) -> None:
        super().__init__("vla_ros_node")
        onnx_path = self.declare_parameter("onnx_path", "/ws/vla_arm/checkpoints/vla_policy.onnx").value
        self.instruction = self.declare_parameter(
            "default_instruction", "pick up the red l-bracket and place it in the red bin"
        ).value
        rate_hz = float(self.declare_parameter("policy_rate_hz", 30.0).value)

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        avail = [p for p in providers if p in ort.get_available_providers()] or ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(onnx_path, providers=avail)
        self.get_logger().info(f"Loaded ONNX VLA policy ({onnx_path}) with providers={avail}")

        self.oh_rgb = np.zeros((1, 3, 96, 128), dtype=np.float32)
        self.wr_rgb = np.zeros((1, 3, 96, 128), dtype=np.float32)
        self.pcd = np.zeros((1, 256, 6), dtype=np.float32)
        self.proprio = np.zeros((1, 16), dtype=np.float32)
        self.lang_ids = np.ones((1, 16), dtype=np.int64)
        self.lang_mask = np.ones((1, 16), dtype=np.bool_)

        self.create_subscription(Image, "/camera/overhead/image_raw", self._on_oh_rgb, 5)
        self.create_subscription(Image, "/camera/wrist/image_raw", self._on_wr_rgb, 5)
        self.create_subscription(JointState, "/joint_states", self._on_joints, 10)
        self.create_subscription(String, "/vla/instruction", self._on_instr, 10)

        self.pose_pub = self.create_publisher(PoseStamped, "/vla/target_ee_pose", 10)
        self.grip_pub = self.create_publisher(Float64, "/vla/target_gripper", 10)
        self.create_timer(1.0 / rate_hz, self._tick)

    def _on_oh_rgb(self, msg: Image) -> None:
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        self.oh_rgb[0] = arr[:96, :128].transpose(2, 0, 1).astype(np.float32) / 255.0

    def _on_wr_rgb(self, msg: Image) -> None:
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        self.wr_rgb[0] = arr[:96, :128].transpose(2, 0, 1).astype(np.float32) / 255.0

    def _on_joints(self, msg: JointState) -> None:
        n = min(6, len(msg.position))
        self.proprio[0, :n] = np.asarray(msg.position[:n], dtype=np.float32)

    def _on_instr(self, msg: String) -> None:
        self.instruction = msg.data

    def _tick(self) -> None:
        outs = self.sess.run(
            None,
            {
                "overhead_rgb": self.oh_rgb,
                "wrist_rgb": self.wr_rgb,
                "pointcloud": self.pcd,
                "proprio": self.proprio,
                "lang_ids": self.lang_ids,
                "lang_mask": self.lang_mask,
            },
        )
        act0 = outs[0][0, 0]
        pose_msg = PoseStamped()
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = "base_link"
        pose_msg.pose.position.x = float(act0[0])
        pose_msg.pose.position.y = float(act0[1])
        pose_msg.pose.position.z = float(act0[2])

        # Orthonormalize 6D rotation to quaternion
        a1, a2 = act0[3:6], act0[6:9]
        b1 = a1 / max(np.linalg.norm(a1), 1e-8)
        b2 = a2 - np.dot(b1, a2) * b1
        b2 = b2 / max(np.linalg.norm(b2), 1e-8)
        b3 = np.cross(b1, b2)
        quat_xyzw = Rotation.from_matrix(np.column_stack([b1, b2, b3])).as_quat()
        pose_msg.pose.orientation.x = float(quat_xyzw[0])
        pose_msg.pose.orientation.y = float(quat_xyzw[1])
        pose_msg.pose.orientation.z = float(quat_xyzw[2])
        pose_msg.pose.orientation.w = float(quat_xyzw[3])
        self.pose_pub.publish(pose_msg)

        grip_msg = Float64()
        grip_msg.data = float(np.clip(act0[9], 0.0, 1.0))
        self.grip_pub.publish(grip_msg)


def main() -> None:
    rclpy.init()
    node = VlaRosNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
