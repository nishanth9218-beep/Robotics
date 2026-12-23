"""Tactical edge mesh network & real UDP MAVLink v2 socket transport."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import random
import socket
from typing import Callable, Deque, Dict, List, Optional, Set, Tuple

from ..math3d import Vec3
from .mavlink_codec import MavlinkFrame, MavlinkParser


@dataclass
class MeshPacket:
    sender_id: int
    receiver_id: int  # -1 for broadcast
    payload: bytes
    deliver_at_s: float
    kind: str = "mavlink"  # "mavlink" | "gossip"


class EdgeMeshNetwork:
    """Simulated tactical RF / Wi-Fi ad-hoc mesh with range limit, loss, and jitter.

    Carries real binary MAVLink v2 packets as well as decentralized consensus
    gossip messages between peer drones, enforcing link range, packet drop
    probabilities, network partitions, and offline node isolation.
    """

    def __init__(
        self,
        comm_range_m: float = 65.0,
        packet_loss_prob: float = 0.02,
        base_latency_s: float = 0.015,
        jitter_s: float = 0.015,
        seed: int = 42,
    ) -> None:
        self.comm_range_m = comm_range_m
        self.packet_loss_prob = packet_loss_prob
        self.base_latency_s = base_latency_s
        self.jitter_s = jitter_s
        self._rng = random.Random(seed)
        self._positions: Dict[int, Vec3] = {}
        self._offline_nodes: Set[int] = set()
        self._partitioned_groups: Optional[List[Set[int]]] = None
        self._queue: Deque[MeshPacket] = deque()
        self._inbox: Dict[int, List[Tuple[int, bytes, str]]] = {}

        # Telemetry stats
        self.packets_sent = 0
        self.packets_delivered = 0
        self.packets_dropped = 0

    def register_node(self, drone_id: int, position: Vec3) -> None:
        self._positions[drone_id] = position
        self._inbox.setdefault(drone_id, [])

    def update_node_position(self, drone_id: int, position: Vec3) -> None:
        self._positions[drone_id] = position

    def set_node_offline(self, drone_id: int, offline: bool = True) -> None:
        if offline:
            self._offline_nodes.add(drone_id)
        else:
            self._offline_nodes.discard(drone_id)

    def set_partition(self, groups: Optional[List[Set[int]]]) -> None:
        """Optionally split the mesh into disconnected RF partition groups."""
        self._partitioned_groups = groups

    def _can_communicate(self, a: int, b: int) -> bool:
        if a == b:
            return False
        if a in self._offline_nodes or b in self._offline_nodes:
            return False
        pos_a = self._positions.get(a)
        pos_b = self._positions.get(b)
        if pos_a is None or pos_b is None:
            return False
        if pos_a.dist_to(pos_b) > self.comm_range_m:
            return False
        if self._partitioned_groups is not None:
            for grp in self._partitioned_groups:
                if a in grp and b in grp:
                    return True
            return False
        return True

    def neighbor_ids(self, drone_id: int) -> List[int]:
        return [nid for nid in self._positions if self._can_communicate(drone_id, nid)]

    def broadcast(
        self,
        sender_id: int,
        payload: bytes,
        now_s: float,
        kind: str = "mavlink",
    ) -> int:
        """Broadcast a MAVLink or gossip frame to all reachable 1-hop neighbors."""
        if sender_id in self._offline_nodes:
            return 0
        sent = 0
        for peer_id in list(self._positions.keys()):
            if not self._can_communicate(sender_id, peer_id):
                continue
            self.packets_sent += 1
            sent += 1
            if self._rng.random() < self.packet_loss_prob:
                self.packets_dropped += 1
                continue
            delay = self.base_latency_s + self._rng.uniform(0.0, self.jitter_s)
            self._queue.append(
                MeshPacket(
                    sender_id=sender_id,
                    receiver_id=peer_id,
                    payload=payload,
                    deliver_at_s=now_s + delay,
                    kind=kind,
                )
            )
        return sent

    def send_unicast(
        self,
        sender_id: int,
        receiver_id: int,
        payload: bytes,
        now_s: float,
        kind: str = "mavlink",
    ) -> bool:
        if not self._can_communicate(sender_id, receiver_id):
            self.packets_sent += 1
            self.packets_dropped += 1
            return False
        self.packets_sent += 1
        if self._rng.random() < self.packet_loss_prob:
            self.packets_dropped += 1
            return False
        delay = self.base_latency_s + self._rng.uniform(0.0, self.jitter_s)
        self._queue.append(
            MeshPacket(
                sender_id=sender_id,
                receiver_id=receiver_id,
                payload=payload,
                deliver_at_s=now_s + delay,
                kind=kind,
            )
        )
        return True

    def step(self, now_s: float) -> None:
        """Deliver all in-flight packets whose arrival timestamp <= now_s."""
        remaining: Deque[MeshPacket] = deque()
        while self._queue:
            pkt = self._queue.popleft()
            if pkt.deliver_at_s <= now_s:
                if pkt.receiver_id not in self._offline_nodes:
                    self._inbox.setdefault(pkt.receiver_id, []).append(
                        (pkt.sender_id, pkt.payload, pkt.kind)
                    )
                    self.packets_delivered += 1
                else:
                    self.packets_dropped += 1
            else:
                remaining.append(pkt)
        self._queue = remaining

    def pop_inbox(self, drone_id: int) -> List[Tuple[int, bytes, str]]:
        msgs = self._inbox.get(drone_id, [])
        self._inbox[drone_id] = []
        return msgs


class UdpMavlinkEndpoint:
    """Real non-blocking UDP socket endpoint for MAVLink v2 packets.

    Used when connecting directly to PX4 SITL (`udp://:14540+i`) or running
    loopback/multi-process MAVLink communication tests.
    """

    def __init__(
        self,
        bind_host: str = "127.0.0.1",
        bind_port: int = 0,
        remote_addr: Optional[Tuple[str, int]] = None,
        sock: Optional[socket.socket] = None,
    ) -> None:
        if sock is not None:
            self.sock = sock
            self.sock.setblocking(False)
            self.local_addr = ("unix_dgram", 0)
        else:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sock.bind((bind_host, bind_port))
            self.sock.setblocking(False)
            self.local_addr = self.sock.getsockname()
        self.remote_addr = remote_addr
        self.parser = MavlinkParser()

    def send(self, packet: bytes, addr: Optional[Tuple[str, int]] = None) -> int:
        if self.sock.family == socket.AF_UNIX:
            return self.sock.send(packet)
        target = addr or self.remote_addr
        if target is None:
            return 0
        return self.sock.sendto(packet, target)

    def recv_frames(self, max_datagrams: int = 64) -> List[Tuple[MavlinkFrame, Tuple[str, int]]]:
        out: List[Tuple[MavlinkFrame, Tuple[str, int]]] = []
        for _ in range(max_datagrams):
            try:
                data, src = self.sock.recvfrom(4096)
            except BlockingIOError:
                break
            if self.remote_addr is None:
                self.remote_addr = src
            for frame in self.parser.parse_bytes(data):
                out.append((frame, src))
        return out

    def close(self) -> None:
        self.sock.close()
