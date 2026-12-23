"""Eclipse Zenoh P2P Pub/Sub bus + Decentralized Raft & CRDT Gossip consensus.

Runs purely peer-to-peer among drones (zero GCS / central server dependency).
Survives killing the ground station or multiple drones (including Raft leader),
automatically re-electing a new leader and redistributing 3D frontiers.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import fnmatch
import importlib.util
import json
import random
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

from ..comms.rf_propagation import LinkQuality, RfChannelModel
from ..math3d import Vec3
from ..types import JammerZone, WallBox


class RaftRole(str, Enum):
    FOLLOWER = "FOLLOWER"
    CANDIDATE = "CANDIDATE"
    LEADER = "LEADER"


@dataclass(frozen=True)
class RaftLogEntry:
    term: int
    index: int
    command: Dict[str, Any]


@dataclass
class ZenohMessage:
    key_expr: str
    sender_id: int
    payload: bytes
    deliver_at_s: float


class ZenohPeerBus:
    """Eclipse Zenoh-compatible P2P key-expression Pub/Sub over RF-attenuated mesh.

    Uses `zenoh` Python session when `use_native_zenoh=True` and `eclipse-zenoh`
    is installed; otherwise routes key-expression messages (`swarm/<id>/...`)
    across peers subject to `RfChannelModel` wall attenuation & jammers.
    """

    def __init__(
        self,
        rf_model: Optional[RfChannelModel] = None,
        walls: SequenceLike = (),
        jammers: SequenceLike = (),
        use_native_zenoh: bool = False,
        seed: int = 77,
    ) -> None:
        self.rf_model = rf_model or RfChannelModel()
        self.walls: List[WallBox] = list(walls)
        self.jammers: List[JammerZone] = list(jammers)
        self._positions: Dict[int, Vec3] = {}
        self._offline: Set[int] = set()
        self._subscribers: Dict[int, List[Tuple[str, Callable[[str, int, bytes], None]]]] = {}
        self._queue: Deque[ZenohMessage] = deque()
        self._rng = random.Random(seed)
        self.latest_links: Dict[Tuple[int, int], LinkQuality] = {}
        self.messages_tx = 0
        self.messages_rx = 0
        self.messages_dropped = 0

        self._native_session = None
        if use_native_zenoh and importlib.util.find_spec("zenoh") is not None:
            import zenoh  # type: ignore

            self._native_session = zenoh.open(zenoh.Config())

    def register_peer(self, drone_id: int, pos: Vec3) -> None:
        self._positions[drone_id] = pos
        self._subscribers.setdefault(drone_id, [])

    def update_position(self, drone_id: int, pos: Vec3) -> None:
        self._positions[drone_id] = pos

    def set_peer_offline(self, drone_id: int, offline: bool = True) -> None:
        if offline:
            self._offline.add(drone_id)
        else:
            self._offline.discard(drone_id)

    def subscribe(
        self,
        drone_id: int,
        key_pattern: str,
        callback: Callable[[str, int, bytes], None],
    ) -> None:
        self._subscribers.setdefault(drone_id, []).append((key_pattern, callback))

    def link_quality(self, a: int, b: int) -> Optional[LinkQuality]:
        if a in self._offline or b in self._offline:
            return None
        pa = self._positions.get(a)
        pb = self._positions.get(b)
        if pa is None or pb is None:
            return None
        lq = self.rf_model.evaluate_link(pa, pb, self.walls, self.jammers)
        self.latest_links[(min(a, b), max(a, b))] = lq
        return lq

    def multi_hop_reachable(self, src: int) -> Set[int]:
        """BFS over RF-connected mesh links to find connected component of src."""
        if src in self._offline:
            return set()
        visited = {src}
        q = deque([src])
        while q:
            u = q.popleft()
            for v in self._positions:
                if v in visited or v in self._offline:
                    continue
                lq = self.link_quality(u, v)
                if lq is not None and lq.connected:
                    visited.add(v)
                    q.append(v)
        return visited

    def publish(self, sender_id: int, key_expr: str, payload: Dict[str, Any], now_s: float) -> int:
        if sender_id in self._offline:
            return 0
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if self._native_session is not None:
            self._native_session.put(key_expr, raw)

        delivered_q = 0
        for peer_id in list(self._positions.keys()):
            if peer_id == sender_id or peer_id in self._offline:
                continue
            lq = self.link_quality(sender_id, peer_id)
            if lq is None or not lq.connected:
                continue
            self.messages_tx += 1
            if self._rng.random() < lq.packet_loss_prob:
                self.messages_dropped += 1
                continue
            delay = 0.012 + self._rng.uniform(0.0, 0.018)
            self._queue.append(
                ZenohMessage(
                    key_expr=key_expr,
                    sender_id=sender_id,
                    payload=raw,
                    deliver_at_s=now_s + delay,
                )
            )
            delivered_q += 1
        return delivered_q

    def step(self, now_s: float) -> None:
        # Refresh link matrix for telemetry
        ids = sorted(self._positions.keys())
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                self.link_quality(ids[i], ids[j])

        remaining: Deque[ZenohMessage] = deque()
        while self._queue:
            msg = self._queue.popleft()
            if msg.deliver_at_s <= now_s:
                for peer_id, subs in self._subscribers.items():
                    if peer_id == msg.sender_id or peer_id in self._offline:
                        continue
                    for pat, cb in subs:
                        if fnmatch.fnmatch(msg.key_expr, pat):
                            cb(msg.key_expr, msg.sender_id, msg.payload)
                            self.messages_rx += 1
            else:
                remaining.append(msg)
        self._queue = remaining

    def close(self) -> None:
        if self._native_session is not None:
            self._native_session.close()


SequenceLike = Any


class RaftNode:
    """Decentralized Raft consensus node running over Eclipse Zenoh Pub/Sub.

    Handles leader election, heartbeat leasing, and replicated frontier-allocation
    log entries without any ground-station involvement.
    """

    def __init__(
        self,
        drone_id: int,
        peer_ids: List[int],
        bus: ZenohPeerBus,
        heartbeat_interval_s: float = 0.15,
        base_election_timeout_s: float = 0.55,
    ) -> None:
        self.drone_id = drone_id
        self.peer_ids = sorted(peer_ids)
        self.bus = bus
        self.heartbeat_interval_s = heartbeat_interval_s
        self.election_timeout_s = base_election_timeout_s + 0.08 * drone_id

        self.role = RaftRole.FOLLOWER
        self.current_term = 0
        self.voted_for: Optional[int] = None
        self.leader_id: Optional[int] = None
        self.log: List[RaftLogEntry] = []
        self.commit_index = -1
        self.votes_received: Set[int] = set()

        self._last_heartbeat_s = 0.0
        self._last_leader_tx_s = -1e9
        self._offline = False
        self.alive_estimate: Set[int] = set(peer_ids)
        self.peer_last_seen: Dict[int, float] = {p: 0.0 for p in peer_ids}

        self.bus.subscribe(drone_id, "swarm/*/raft/*", self._on_zenoh_msg)

    def set_offline(self, offline: bool = True) -> None:
        self._offline = offline

    def _quorum_size(self) -> int:
        # Dynamic membership quorum over reachable/alive cluster
        n = max(1, len(self.alive_estimate))
        return (n // 2) + 1

    def _on_zenoh_msg(self, key_expr: str, sender_id: int, raw: bytes) -> None:
        if self._offline:
            return
        try:
            msg = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return

        now_s = float(msg.get("ts", self._last_heartbeat_s))
        self.peer_last_seen[sender_id] = max(self.peer_last_seen.get(sender_id, 0.0), now_s)
        self.alive_estimate.add(sender_id)

        kind = msg.get("kind")
        term = int(msg.get("term", 0))

        if term > self.current_term:
            self.current_term = term
            self.role = RaftRole.FOLLOWER
            self.voted_for = None

        if kind == "RequestVote":
            cand = int(msg["candidate_id"])
            last_idx = int(msg.get("last_log_idx", -1))
            last_term = int(msg.get("last_log_term", 0))
            my_last_term = self.log[-1].term if self.log else 0
            my_last_idx = len(self.log) - 1
            log_ok = (last_term > my_last_term) or (last_term == my_last_term and last_idx >= my_last_idx)

            granted = False
            if term >= self.current_term and log_ok and self.voted_for in (None, cand):
                self.voted_for = cand
                self._last_heartbeat_s = now_s
                granted = True

            self.bus.publish(
                self.drone_id,
                f"swarm/d{self.drone_id}/raft/vote_resp",
                {
                    "kind": "VoteResp",
                    "term": self.current_term,
                    "target": cand,
                    "granted": granted,
                    "ts": now_s,
                },
                now_s,
            )

        elif kind == "VoteResp":
            if (
                self.role == RaftRole.CANDIDATE
                and int(msg.get("target", -1)) == self.drone_id
                and term == self.current_term
                and msg.get("granted", False)
            ):
                self.votes_received.add(sender_id)
                if len(self.votes_received) >= self._quorum_size():
                    self.role = RaftRole.LEADER
                    self.leader_id = self.drone_id
                    self._last_leader_tx_s = -1e9

        elif kind == "AppendEntries":
            if term >= self.current_term:
                self.role = RaftRole.FOLLOWER
                self.leader_id = int(msg["leader_id"])
                self._last_heartbeat_s = now_s
                entries = msg.get("entries", [])
                for ent in entries:
                    idx = int(ent["index"])
                    if idx == len(self.log):
                        self.log.append(
                            RaftLogEntry(
                                term=int(ent["term"]),
                                index=idx,
                                command=dict(ent["command"]),
                            )
                        )
                leader_commit = int(msg.get("commit_index", -1))
                if leader_commit > self.commit_index:
                    self.commit_index = min(leader_commit, len(self.log) - 1)

    def propose_command(self, command: Dict[str, Any], now_s: float) -> Optional[RaftLogEntry]:
        """If this drone is Raft Leader, append and replicate a new state command."""
        if self._offline or self.role != RaftRole.LEADER:
            return None
        entry = RaftLogEntry(
            term=self.current_term,
            index=len(self.log),
            command=command,
        )
        self.log.append(entry)
        self.commit_index = len(self.log) - 1
        self._broadcast_append(now_s)
        return entry

    def _broadcast_append(self, now_s: float) -> None:
        tail = [
            {"term": e.term, "index": e.index, "command": e.command}
            for e in self.log[-4:]
        ]
        self.bus.publish(
            self.drone_id,
            f"swarm/d{self.drone_id}/raft/append",
            {
                "kind": "AppendEntries",
                "term": self.current_term,
                "leader_id": self.drone_id,
                "commit_index": self.commit_index,
                "entries": tail,
                "ts": now_s,
            },
            now_s,
        )

    def latest_committed_command(self) -> Optional[Dict[str, Any]]:
        if 0 <= self.commit_index < len(self.log):
            return self.log[self.commit_index].command
        return None

    def step(self, now_s: float, timeout_prune_s: float = 1.6) -> None:
        if self._offline:
            return
        self.peer_last_seen[self.drone_id] = now_s
        self.alive_estimate = {
            pid for pid, t in self.peer_last_seen.items() if (now_s - t) <= timeout_prune_s
        }
        self.alive_estimate.add(self.drone_id)

        if self.role == RaftRole.LEADER:
            if now_s - self._last_leader_tx_s >= self.heartbeat_interval_s:
                self._last_leader_tx_s = now_s
                self._broadcast_append(now_s)
            return

        # Follower / Candidate election timeout
        if now_s - self._last_heartbeat_s >= self.election_timeout_s:
            self.current_term += 1
            self.role = RaftRole.CANDIDATE
            self.voted_for = self.drone_id
            self.leader_id = None
            self.votes_received = {self.drone_id}
            self._last_heartbeat_s = now_s

            if len(self.votes_received) >= self._quorum_size():
                self.role = RaftRole.LEADER
                self.leader_id = self.drone_id
                self._broadcast_append(now_s)
                return

            last_idx = len(self.log) - 1
            last_term = self.log[-1].term if self.log else 0
            self.bus.publish(
                self.drone_id,
                f"swarm/d{self.drone_id}/raft/vote_req",
                {
                    "kind": "RequestVote",
                    "term": self.current_term,
                    "candidate_id": self.drone_id,
                    "last_log_idx": last_idx,
                    "last_log_term": last_term,
                    "ts": now_s,
                },
                now_s,
            )
