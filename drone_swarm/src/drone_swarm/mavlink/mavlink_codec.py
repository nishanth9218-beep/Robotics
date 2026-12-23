"""Pure-Python MAVLink v2 binary framing, X.25 CRC-16, and message codec.

Wire-compatible with PX4 Autopilot and pymavlink (STX=0xFD, zero-trimmed
payloads, CRC-16/MCRF4XX with dialect CRC_EXTRA).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import struct
from typing import Any, Dict, List, Optional, Tuple

MAVLINK_STX_V2 = 0xFD
MAVLINK_HEADER_LEN_V2 = 10

# Common MAVLink constants
MAV_TYPE_QUADROTOR = 2
MAV_AUTOPILOT_PX4 = 12
MAV_MODE_FLAG_CUSTOM_MODE_ENABLED = 1
MAV_MODE_FLAG_SAFETY_ARMED = 128

MAV_STATE_UNINIT = 0
MAV_STATE_BOOT = 1
MAV_STATE_STANDBY = 3
MAV_STATE_ACTIVE = 4
MAV_STATE_CRITICAL = 5
MAV_STATE_EMERGENCY = 6

MAV_FRAME_LOCAL_NED = 1

MAV_CMD_DO_SET_MODE = 176
MAV_CMD_NAV_LAND = 21
MAV_CMD_COMPONENT_ARM_DISARM = 400

# Message IDs
MSG_HEARTBEAT = 0
MSG_SYS_STATUS = 1
MSG_ATTITUDE = 30
MSG_LOCAL_POSITION_NED = 32
MSG_COMMAND_LONG = 76
MSG_SET_POSITION_TARGET_LOCAL_NED = 84
MSG_STATUSTEXT = 253
MSG_TUNNEL = 385

# Wire format specifications: msg_id -> (struct_fmt, crc_extra, field_names)
MSG_SPECS: Dict[int, Tuple[str, int, Tuple[str, ...]]] = {
    MSG_HEARTBEAT: (
        "<IBBBBB",
        50,
        ("custom_mode", "type", "autopilot", "base_mode", "system_status", "mavlink_version"),
    ),
    MSG_SYS_STATUS: (
        "<IIIHHhHHHHHHb",
        124,
        (
            "onboard_control_sensors_present",
            "onboard_control_sensors_enabled",
            "onboard_control_sensors_health",
            "load",
            "voltage_battery",
            "current_battery",
            "drop_rate_comm",
            "errors_comm",
            "errors_count1",
            "errors_count2",
            "errors_count3",
            "errors_count4",
            "battery_remaining",
        ),
    ),
    MSG_ATTITUDE: (
        "<Iffffff",
        39,
        ("time_boot_ms", "roll", "pitch", "yaw", "rollspeed", "pitchspeed", "yawspeed"),
    ),
    MSG_LOCAL_POSITION_NED: (
        "<Iffffff",
        185,
        ("time_boot_ms", "x", "y", "z", "vx", "vy", "vz"),
    ),
    MSG_COMMAND_LONG: (
        "<fffffffHBBB",
        152,
        (
            "param1",
            "param2",
            "param3",
            "param4",
            "param5",
            "param6",
            "param7",
            "command",
            "target_system",
            "target_component",
            "confirmation",
        ),
    ),
    MSG_SET_POSITION_TARGET_LOCAL_NED: (
        "<IfffffffffffHBBB",
        143,
        (
            "time_boot_ms",
            "x",
            "y",
            "z",
            "vx",
            "vy",
            "vz",
            "afx",
            "afy",
            "afz",
            "yaw",
            "yaw_rate",
            "type_mask",
            "target_system",
            "target_component",
            "coordinate_frame",
        ),
    ),
    MSG_STATUSTEXT: (
        "<B50s",
        83,
        ("severity", "text"),
    ),
    MSG_TUNNEL: (
        "<HBBB128s",
        147,
        ("payload_type", "target_system", "target_component", "payload_length", "payload"),
    ),
}


def crc_accumulate(byte_val: int, crc: int) -> int:
    """X.25 / MCRF4XX single-byte CRC accumulation."""
    tmp = byte_val ^ (crc & 0xFF)
    tmp ^= (tmp << 4) & 0xFF
    return ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF


def mavlink_crc(data: bytes, crc_extra: int) -> int:
    crc = 0xFFFF
    for b in data:
        crc = crc_accumulate(b, crc)
    return crc_accumulate(crc_extra, crc)


@dataclass
class MavlinkFrame:
    """Decoded MAVLink v2 message frame."""

    msg_id: int
    sysid: int
    compid: int
    seq: int
    fields: Dict[str, Any]
    raw_bytes: bytes = b""


def _trim_zero_tail(payload: bytes) -> bytes:
    """MAVLink v2 requires trimming trailing zero bytes (min 1 byte if non-empty)."""
    end = len(payload)
    while end > 1 and payload[end - 1] == 0:
        end -= 1
    return payload[:end]


def pack_mavlink_v2(
    msg_id: int,
    raw_payload: bytes,
    sysid: int = 1,
    compid: int = 1,
    seq: int = 0,
    trim: bool = True,
) -> bytes:
    """Wrap raw struct-packed payload into a complete MAVLink v2 packet."""
    if msg_id not in MSG_SPECS:
        raise ValueError(f"Unsupported MAVLink msg_id: {msg_id}")
    _, crc_extra, _ = MSG_SPECS[msg_id]
    payload = _trim_zero_tail(raw_payload) if (trim and len(raw_payload) > 0) else raw_payload
    header_body = struct.pack(
        "<BBBBBB",
        len(payload),
        0,  # incompat_flags
        0,  # compat_flags
        seq & 0xFF,
        sysid & 0xFF,
        compid & 0xFF,
    ) + msg_id.to_bytes(3, "little")
    crc = mavlink_crc(header_body + payload, crc_extra)
    return bytes([MAVLINK_STX_V2]) + header_body + payload + struct.pack("<H", crc)


def decode_payload(msg_id: int, payload: bytes) -> Dict[str, Any]:
    """Unpack zero-trimmed MAVLink v2 payload into named fields."""
    fmt, _, names = MSG_SPECS[msg_id]
    expected_len = struct.calcsize(fmt)
    padded = payload.ljust(expected_len, b"\x00")[:expected_len]
    values = struct.unpack(fmt, padded)
    out: Dict[str, Any] = {}
    for name, val in zip(names, values):
        if name == "text" and isinstance(val, bytes):
            out[name] = val.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        else:
            out[name] = val
    return out


class MavlinkParser:
    """Stateful stream/datagram parser for MAVLink v2 packets."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self.bad_crc_count = 0

    def parse_bytes(self, data: bytes) -> List[MavlinkFrame]:
        self._buf.extend(data)
        frames: List[MavlinkFrame] = []
        while True:
            idx = self._buf.find(bytes([MAVLINK_STX_V2]))
            if idx < 0:
                self._buf.clear()
                break
            if idx > 0:
                del self._buf[:idx]
            if len(self._buf) < MAVLINK_HEADER_LEN_V2 + 2:
                break
            payload_len = self._buf[1]
            incompat = self._buf[2]
            total_len = MAVLINK_HEADER_LEN_V2 + payload_len + 2 + (13 if (incompat & 0x01) else 0)
            if len(self._buf) < total_len:
                break

            packet = bytes(self._buf[:total_len])
            del self._buf[:total_len]

            seq = packet[4]
            sysid = packet[5]
            compid = packet[6]
            msg_id = int.from_bytes(packet[7:10], "little")
            if msg_id not in MSG_SPECS:
                continue

            _, crc_extra, _ = MSG_SPECS[msg_id]
            crc_region = packet[1 : MAVLINK_HEADER_LEN_V2 + payload_len]
            expected_crc = mavlink_crc(crc_region, crc_extra)
            rx_crc = struct.unpack_from("<H", packet, MAVLINK_HEADER_LEN_V2 + payload_len)[0]
            if rx_crc != expected_crc:
                self.bad_crc_count += 1
                continue

            payload = packet[MAVLINK_HEADER_LEN_V2 : MAVLINK_HEADER_LEN_V2 + payload_len]
            fields = decode_payload(msg_id, payload)
            frames.append(
                MavlinkFrame(
                    msg_id=msg_id,
                    sysid=sysid,
                    compid=compid,
                    seq=seq,
                    fields=fields,
                    raw_bytes=packet,
                )
            )
        return frames


# ---------------------------------------------------------------------------
# Convenience message encoders
# ---------------------------------------------------------------------------


def encode_heartbeat(
    sysid: int,
    compid: int = 1,
    seq: int = 0,
    custom_mode: int = 0,
    base_mode: int = MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | MAV_MODE_FLAG_SAFETY_ARMED,
    system_status: int = MAV_STATE_ACTIVE,
) -> bytes:
    fmt, _, _ = MSG_SPECS[MSG_HEARTBEAT]
    raw = struct.pack(
        fmt,
        custom_mode,
        MAV_TYPE_QUADROTOR,
        MAV_AUTOPILOT_PX4,
        base_mode,
        system_status,
        3,  # mavlink_version
    )
    return pack_mavlink_v2(MSG_HEARTBEAT, raw, sysid=sysid, compid=compid, seq=seq)


def encode_sys_status(
    sysid: int,
    battery_remaining: int,
    voltage_mv: int = 15200,
    drop_rate_comm: int = 0,
    compid: int = 1,
    seq: int = 0,
) -> bytes:
    fmt, _, _ = MSG_SPECS[MSG_SYS_STATUS]
    raw = struct.pack(
        fmt,
        0xFFFFFFFF,
        0xFFFFFFFF,
        0xFFFFFFFF,
        250,
        voltage_mv,
        1800,
        drop_rate_comm,
        0,
        0,
        0,
        0,
        0,
        max(-1, min(100, int(battery_remaining))),
    )
    return pack_mavlink_v2(MSG_SYS_STATUS, raw, sysid=sysid, compid=compid, seq=seq)


def encode_local_position_ned(
    sysid: int,
    time_boot_ms: int,
    x: float,
    y: float,
    z: float,
    vx: float,
    vy: float,
    vz: float,
    compid: int = 1,
    seq: int = 0,
) -> bytes:
    fmt, _, _ = MSG_SPECS[MSG_LOCAL_POSITION_NED]
    raw = struct.pack(fmt, time_boot_ms & 0xFFFFFFFF, x, y, z, vx, vy, vz)
    return pack_mavlink_v2(MSG_LOCAL_POSITION_NED, raw, sysid=sysid, compid=compid, seq=seq)


def encode_attitude(
    sysid: int,
    time_boot_ms: int,
    roll: float,
    pitch: float,
    yaw: float,
    rollspeed: float = 0.0,
    pitchspeed: float = 0.0,
    yawspeed: float = 0.0,
    compid: int = 1,
    seq: int = 0,
) -> bytes:
    fmt, _, _ = MSG_SPECS[MSG_ATTITUDE]
    raw = struct.pack(
        fmt, time_boot_ms & 0xFFFFFFFF, roll, pitch, yaw, rollspeed, pitchspeed, yawspeed
    )
    return pack_mavlink_v2(MSG_ATTITUDE, raw, sysid=sysid, compid=compid, seq=seq)


def encode_command_long(
    sysid: int,
    target_system: int,
    command: int,
    params: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    target_component: int = 1,
    compid: int = 190,
    seq: int = 0,
) -> bytes:
    fmt, _, _ = MSG_SPECS[MSG_COMMAND_LONG]
    padded = list(params[:7]) + [0.0] * max(0, 7 - len(params))
    raw = struct.pack(fmt, *padded, command, target_system, target_component, 0)
    return pack_mavlink_v2(MSG_COMMAND_LONG, raw, sysid=sysid, compid=compid, seq=seq)


def encode_set_position_target_local_ned(
    sysid: int,
    target_system: int,
    time_boot_ms: int,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    vx: float = 0.0,
    vy: float = 0.0,
    vz: float = 0.0,
    yaw: float = 0.0,
    type_mask: int = 0b0000_1111_1100_0111,  # velocity + yaw control
    compid: int = 190,
    seq: int = 0,
) -> bytes:
    fmt, _, _ = MSG_SPECS[MSG_SET_POSITION_TARGET_LOCAL_NED]
    raw = struct.pack(
        fmt,
        time_boot_ms & 0xFFFFFFFF,
        x,
        y,
        z,
        vx,
        vy,
        vz,
        0.0,
        0.0,
        0.0,
        yaw,
        0.0,
        type_mask,
        target_system,
        1,
        MAV_FRAME_LOCAL_NED,
    )
    return pack_mavlink_v2(
        MSG_SET_POSITION_TARGET_LOCAL_NED, raw, sysid=sysid, compid=compid, seq=seq
    )


def encode_statustext(
    sysid: int,
    text: str,
    severity: int = 6,
    compid: int = 1,
    seq: int = 0,
) -> bytes:
    fmt, _, _ = MSG_SPECS[MSG_STATUSTEXT]
    raw_text = text.encode("utf-8", errors="replace")[:50].ljust(50, b"\x00")
    raw = struct.pack(fmt, severity, raw_text)
    return pack_mavlink_v2(MSG_STATUSTEXT, raw, sysid=sysid, compid=compid, seq=seq)


def encode_tunnel(
    sysid: int,
    payload_bytes: bytes,
    payload_type: int = 500,
    target_system: int = 0,
    target_component: int = 0,
    compid: int = 190,
    seq: int = 0,
) -> bytes:
    if len(payload_bytes) > 128:
        raise ValueError(f"MAVLink TUNNEL payload max 128 bytes, got {len(payload_bytes)}")
    fmt, _, _ = MSG_SPECS[MSG_TUNNEL]
    padded = payload_bytes.ljust(128, b"\x00")
    raw = struct.pack(
        fmt, payload_type, target_system, target_component, len(payload_bytes), padded
    )
    return pack_mavlink_v2(MSG_TUNNEL, raw, sysid=sysid, compid=compid, seq=seq)


def encode_swarm_gossip_tunnel(
    sysid: int,
    gossip_dict: Dict[str, Any],
    seq: int = 0,
) -> bytes:
    """Compact JSON gossip encapsulated inside MAVLink v2 TUNNEL (<=128 bytes)."""
    raw_json = json.dumps(gossip_dict, separators=(",", ":")).encode("utf-8")
    return encode_tunnel(sysid=sysid, payload_bytes=raw_json, payload_type=501, seq=seq)


def decode_swarm_gossip_tunnel(frame: MavlinkFrame) -> Optional[Dict[str, Any]]:
    if frame.msg_id != MSG_TUNNEL:
        return None
    length = int(frame.fields["payload_length"])
    raw = frame.fields["payload"][:length]
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
