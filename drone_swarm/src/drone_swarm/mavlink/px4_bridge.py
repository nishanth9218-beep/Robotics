"""PX4 Offboard bridge supporting both real PX4 SITL UDP and built-in MAVLink v2."""

from __future__ import annotations

import importlib.util
import socket
from typing import Optional

from ..math3d import Vec3, enu_to_ned, ned_to_enu
from ..types import DroneTelemetry
from .mavlink_codec import (
    MAV_CMD_COMPONENT_ARM_DISARM,
    MAV_CMD_DO_SET_MODE,
    MAV_CMD_NAV_LAND,
    MSG_LOCAL_POSITION_NED,
    MSG_SYS_STATUS,
    MavlinkFrame,
    encode_command_long,
    encode_heartbeat,
    encode_set_position_target_local_ned,
)
from .mesh_network import UdpMavlinkEndpoint


class Px4OffboardBridge:
    """MAVLink v2 Offboard commander for a single PX4 quadcopter (sysid = drone_id + 1).

    In live PX4 SITL mode (`use_pymavlink=True` when pymavlink is installed, or
    via `UdpMavlinkEndpoint`), sends `COMMAND_LONG` arm/offboard commands and
    20 Hz `SET_POSITION_TARGET_LOCAL_NED` velocity/position setpoints, while
    ingesting `LOCAL_POSITION_NED` and `SYS_STATUS` telemetry.
    """

    def __init__(
        self,
        drone_id: int,
        sitl_port: int = 14540,
        host: str = "127.0.0.1",
        bind_port: int = 0,
        use_pymavlink: bool = False,
        sock: Optional[socket.socket] = None,
    ) -> None:
        self.drone_id = drone_id
        self.sysid = drone_id + 1
        self.sitl_port = sitl_port
        self.host = host
        self._seq = 0
        self._pymav = None
        self.udp: Optional[UdpMavlinkEndpoint] = None

        if use_pymavlink and importlib.util.find_spec("pymavlink") is not None:
            from pymavlink import mavutil  # type: ignore

            self._pymav = mavutil.mavlink_connection(
                f"udpin:{host}:{sitl_port}",
                source_system=255,
                source_component=190,
            )
        elif sock is not None:
            self.udp = UdpMavlinkEndpoint(sock=sock, remote_addr=None)
        else:
            self.udp = UdpMavlinkEndpoint(
                bind_host=host,
                bind_port=bind_port,
                remote_addr=(host, sitl_port),
            )

        self.latest_position = Vec3()
        self.latest_velocity = Vec3()
        self.latest_battery_pct = 100.0
        self.connected = False

    def _next_seq(self) -> int:
        s = self._seq
        self._seq = (self._seq + 1) & 0xFF
        return s

    def send_arm_and_offboard(self) -> None:
        """Arm PX4 and switch main mode to OFFBOARD (custom mode 6)."""
        if self._pymav is not None:
            self._pymav.mav.command_long_send(
                self.sysid, 1, MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0
            )
            # PX4 custom main mode 6 = OFFBOARD
            self._pymav.mav.command_long_send(
                self.sysid, 1, MAV_CMD_DO_SET_MODE, 0, 1, 6, 0, 0, 0, 0, 0
            )
            return

        assert self.udp is not None
        arm_pkt = encode_command_long(
            sysid=255,
            target_system=self.sysid,
            command=MAV_CMD_COMPONENT_ARM_DISARM,
            params=(1.0,),
            seq=self._next_seq(),
        )
        mode_pkt = encode_command_long(
            sysid=255,
            target_system=self.sysid,
            command=MAV_CMD_DO_SET_MODE,
            params=(1.0, 6.0),
            seq=self._next_seq(),
        )
        self.udp.send(arm_pkt)
        self.udp.send(mode_pkt)

    def send_land(self) -> None:
        if self._pymav is not None:
            self._pymav.mav.command_long_send(
                self.sysid, 1, MAV_CMD_NAV_LAND, 0, 0, 0, 0, 0, 0, 0, 0
            )
            return
        assert self.udp is not None
        pkt = encode_command_long(
            sysid=255,
            target_system=self.sysid,
            command=MAV_CMD_NAV_LAND,
            seq=self._next_seq(),
        )
        self.udp.send(pkt)

    def send_velocity_setpoint_enu(
        self,
        vel_enu: Vec3,
        yaw_enu: float = 0.0,
        time_boot_ms: int = 0,
    ) -> bytes:
        """Convert ENU velocity command to PX4 NED and transmit MAVLink setpoint."""
        vel_ned = enu_to_ned(vel_enu)
        # ENU yaw (CCW from East) -> NED yaw (CW from North)
        yaw_ned = (1.5707963267948966 - yaw_enu)
        if self._pymav is not None:
            self._pymav.mav.set_position_target_local_ned_send(
                time_boot_ms,
                self.sysid,
                1,
                1,
                0b0000_1111_1100_0111,
                0.0,
                0.0,
                0.0,
                vel_ned.x,
                vel_ned.y,
                vel_ned.z,
                0.0,
                0.0,
                0.0,
                yaw_ned,
                0.0,
            )
            return b""
        assert self.udp is not None
        pkt = encode_set_position_target_local_ned(
            sysid=255,
            target_system=self.sysid,
            time_boot_ms=time_boot_ms,
            vx=vel_ned.x,
            vy=vel_ned.y,
            vz=vel_ned.z,
            yaw=yaw_ned,
            seq=self._next_seq(),
        )
        self.udp.send(pkt)
        return pkt

    def send_gcs_heartbeat(self) -> None:
        if self.udp is not None:
            self.udp.send(encode_heartbeat(sysid=255, compid=190, seq=self._next_seq()))

    def poll_telemetry(self, now_s: float) -> Optional[DroneTelemetry]:
        """Drain incoming MAVLink frames and return updated ENU telemetry if any."""
        if self._pymav is not None:
            updated = False
            while True:
                msg = self._pymav.recv_match(blocking=False)
                if msg is None:
                    break
                mtype = msg.get_type()
                if mtype == "LOCAL_POSITION_NED":
                    self.latest_position = ned_to_enu(Vec3(msg.x, msg.y, msg.z))
                    self.latest_velocity = ned_to_enu(Vec3(msg.vx, msg.vy, msg.vz))
                    self.connected = True
                    updated = True
                elif mtype == "SYS_STATUS" and msg.battery_remaining >= 0:
                    self.latest_battery_pct = float(msg.battery_remaining)
                    updated = True
            if not updated:
                return None
        else:
            assert self.udp is not None
            frames = self.udp.recv_frames()
            if not frames:
                return None
            for frame, _ in frames:
                self._ingest_frame(frame)

        return DroneTelemetry(
            drone_id=self.drone_id,
            position=self.latest_position,
            velocity=self.latest_velocity,
            battery_pct=self.latest_battery_pct,
            timestamp=now_s,
        )

    def _ingest_frame(self, frame: MavlinkFrame) -> None:
        if frame.msg_id == MSG_LOCAL_POSITION_NED:
            f = frame.fields
            self.latest_position = ned_to_enu(Vec3(f["x"], f["y"], f["z"]))
            self.latest_velocity = ned_to_enu(Vec3(f["vx"], f["vy"], f["vz"]))
            self.connected = True
        elif frame.msg_id == MSG_SYS_STATUS:
            rem = frame.fields["battery_remaining"]
            if rem >= 0:
                self.latest_battery_pct = float(rem)

    def close(self) -> None:
        if self.udp is not None:
            self.udp.close()
        if self._pymav is not None:
            self._pymav.close()
