#!/usr/bin/env python3
"""PX4 uXRCE-DDS / MAVSDK + Eclipse Zenoh GPS-Denied Swarm Companion Bridge.

Supports:
1. PX4 uXRCE-DDS ROS 2 topics (`/px4_<i>/fmu/in/trajectory_setpoint`,
   `/px4_<i>/fmu/in/offboard_control_mode`, `/px4_<i>/fmu/in/vehicle_visual_odometry`)
   for GPS-denied indoor flight (`EKF2_GPS_CTRL=0`, `EKF2_EV_CTRL=15`).
2. MAVSDK asyncio offboard fallback (`mavsdk://` UDP 14540+i).
3. Eclipse Zenoh P2P pub/sub (`swarm/d<i>/...`) with zero central server.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, Optional

from drone_swarm.math3d import Vec3, enu_to_ned


@dataclasses.dataclass(frozen=True)
class UxrceddsTopics:
    namespace: str

    @property
    def offboard_control_mode(self) -> str:
        return f"/{self.namespace}/fmu/in/offboard_control_mode"

    @property
    def trajectory_setpoint(self) -> str:
        return f"/{self.namespace}/fmu/in/trajectory_setpoint"

    @property
    def vehicle_visual_odometry(self) -> str:
        return f"/{self.namespace}/fmu/in/vehicle_visual_odometry"

    @property
    def vehicle_command(self) -> str:
        return f"/{self.namespace}/fmu/in/vehicle_command"

    @property
    def vehicle_local_position(self) -> str:
        return f"/{self.namespace}/fmu/out/vehicle_local_position"


def build_trajectory_setpoint_ned(
    pos_enu: Vec3,
    vel_enu: Vec3,
    acc_enu: Vec3,
    yaw_enu: float = 0.0,
    timestamp_us: int = 0,
) -> Dict[str, object]:
    """Serialize px4_msgs/TrajectorySetpoint payload from Minimum-Snap ENU sample."""
    p_ned = enu_to_ned(pos_enu)
    v_ned = enu_to_ned(vel_enu)
    a_ned = enu_to_ned(acc_enu)
    return {
        "timestamp": timestamp_us,
        "position": [p_ned.x, p_ned.y, p_ned.z],
        "velocity": [v_ned.x, v_ned.y, v_ned.z],
        "acceleration": [a_ned.x, a_ned.y, a_ned.z],
        "yaw": 1.5707963267948966 - yaw_enu,
    }


def build_visual_odometry_ned(
    vio_pos_enu: Vec3,
    vio_vel_enu: Vec3,
    timestamp_us: int = 0,
) -> Dict[str, object]:
    """Serialize px4_msgs/VehicleOdometry for GPS-denied PX4 EKF2 fusion."""
    p_ned = enu_to_ned(vio_pos_enu)
    v_ned = enu_to_ned(vio_vel_enu)
    return {
        "timestamp": timestamp_us,
        "timestamp_sample": timestamp_us,
        "pose_frame": 1,      # POSE_FRAME_NED
        "velocity_frame": 1,  # VELOCITY_FRAME_NED
        "position": [p_ned.x, p_ned.y, p_ned.z],
        "velocity": [v_ned.x, v_ned.y, v_ned.z],
        "q": [1.0, 0.0, 0.0, 0.0],
        "position_variance": [0.02, 0.02, 0.02],
        "velocity_variance": [0.05, 0.05, 0.05],
    }
