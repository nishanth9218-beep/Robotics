from pathlib import Path
import socket
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drone_swarm.math3d import Vec3
from drone_swarm.mavlink.mavlink_codec import (
    MAV_CMD_COMPONENT_ARM_DISARM,
    MSG_COMMAND_LONG,
    MSG_HEARTBEAT,
    MSG_LOCAL_POSITION_NED,
    MSG_SET_POSITION_TARGET_LOCAL_NED,
    MSG_STATUSTEXT,
    MSG_SYS_STATUS,
    MavlinkParser,
    decode_swarm_gossip_tunnel,
    encode_command_long,
    encode_heartbeat,
    encode_local_position_ned,
    encode_set_position_target_local_ned,
    encode_statustext,
    encode_swarm_gossip_tunnel,
    encode_sys_status,
)
from drone_swarm.mavlink.mesh_network import UdpMavlinkEndpoint
from drone_swarm.mavlink.px4_bridge import Px4OffboardBridge


class TestMavlinkCodec(unittest.TestCase):
    def test_roundtrip_all_standard_messages(self) -> None:
        stream = (
            encode_heartbeat(sysid=3, seq=7)
            + encode_sys_status(sysid=3, battery_remaining=84, seq=8)
            + encode_local_position_ned(
                sysid=3, time_boot_ms=12345, x=10.5, y=-4.2, z=-12.0, vx=1.5, vy=0.2, vz=-0.1, seq=9
            )
            + encode_command_long(
                sysid=255, target_system=3, command=MAV_CMD_COMPONENT_ARM_DISARM, params=(1.0,), seq=10
            )
            + encode_set_position_target_local_ned(
                sysid=255, target_system=3, time_boot_ms=12350, vx=2.0, vy=-1.0, vz=0.0, yaw=0.5, seq=11
            )
            + encode_statustext(sysid=3, text="SWARM_RECOVER_OK", seq=12)
            + encode_swarm_gossip_tunnel(sysid=3, gossip_dict={"epoch": 4, "alive": [0, 1, 3]}, seq=13)
        )
        parser = MavlinkParser()
        frames = parser.parse_bytes(stream)
        self.assertEqual(parser.bad_crc_count, 0)
        self.assertEqual(len(frames), 7)
        self.assertEqual(frames[0].msg_id, MSG_HEARTBEAT)
        self.assertEqual(frames[0].sysid, 3)
        self.assertEqual(frames[1].msg_id, MSG_SYS_STATUS)
        self.assertEqual(frames[1].fields["battery_remaining"], 84)
        self.assertEqual(frames[2].msg_id, MSG_LOCAL_POSITION_NED)
        self.assertAlmostEqual(frames[2].fields["x"], 10.5, places=4)
        self.assertAlmostEqual(frames[2].fields["z"], -12.0, places=4)
        self.assertEqual(frames[3].msg_id, MSG_COMMAND_LONG)
        self.assertEqual(frames[3].fields["command"], MAV_CMD_COMPONENT_ARM_DISARM)
        self.assertEqual(frames[4].msg_id, MSG_SET_POSITION_TARGET_LOCAL_NED)
        self.assertAlmostEqual(frames[4].fields["vx"], 2.0, places=4)
        self.assertEqual(frames[5].msg_id, MSG_STATUSTEXT)
        self.assertEqual(frames[5].fields["text"], "SWARM_RECOVER_OK")
        gossip = decode_swarm_gossip_tunnel(frames[6])
        self.assertEqual(gossip, {"epoch": 4, "alive": [0, 1, 3]})

    def test_corrupted_crc_is_rejected(self) -> None:
        pkt = bytearray(encode_heartbeat(sysid=2, seq=1))
        pkt[-1] ^= 0xFF
        parser = MavlinkParser()
        frames = parser.parse_bytes(bytes(pkt))
        self.assertEqual(len(frames), 0)
        self.assertEqual(parser.bad_crc_count, 1)

    def test_real_udp_loopback_px4_bridge(self) -> None:
        sock_bridge, sock_sitl = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        sitl_mock = UdpMavlinkEndpoint(sock=sock_sitl, remote_addr=None)
        bridge = Px4OffboardBridge(
            drone_id=2,
            sock=sock_bridge,
        )
        try:
            bridge.send_arm_and_offboard()
            bridge.send_velocity_setpoint_enu(Vec3(3.0, -2.0, 1.0), time_boot_ms=500)
            rx = sitl_mock.recv_frames()
            msg_ids = [f.msg_id for f, _ in rx]
            self.assertIn(MSG_COMMAND_LONG, msg_ids)
            self.assertIn(MSG_SET_POSITION_TARGET_LOCAL_NED, msg_ids)

            # Verify ENU (E=3, N=-2, U=1) -> NED (N=-2, E=3, D=-1)
            sp = [f for f, _ in rx if f.msg_id == MSG_SET_POSITION_TARGET_LOCAL_NED][0]
            self.assertAlmostEqual(sp.fields["vx"], -2.0, places=4)
            self.assertAlmostEqual(sp.fields["vy"], 3.0, places=4)
            self.assertAlmostEqual(sp.fields["vz"], -1.0, places=4)

            # Reply from SITL -> Bridge telemetry ENU
            sitl_pkt = encode_local_position_ned(
                sysid=3, time_boot_ms=550, x=5.0, y=12.0, z=-10.0, vx=0.5, vy=-0.5, vz=-0.2
            )
            sitl_mock.send(sitl_pkt)
            tel = bridge.poll_telemetry(now_s=1.0)
            self.assertIsNotNone(tel)
            self.assertAlmostEqual(tel.position.x, 12.0, places=4)
            self.assertAlmostEqual(tel.position.y, 5.0, places=4)
            self.assertAlmostEqual(tel.position.z, 10.0, places=4)
        finally:
            bridge.close()
            sitl_mock.close()


if __name__ == "__main__":
    unittest.main()
