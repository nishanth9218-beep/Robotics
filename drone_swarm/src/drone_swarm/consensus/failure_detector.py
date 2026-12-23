"""Decentralized SWIM-inspired heartbeat & gossip membership failure detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set

from ..math3d import Vec3
from ..types import DroneHealth


@dataclass
class MemberRecord:
    drone_id: int
    health: DroneHealth = DroneHealth.ALIVE
    incarnation: int = 0
    last_heard_s: float = 0.0
    position: Vec3 = Vec3()
    velocity: Vec3 = Vec3()
    battery_pct: float = 100.0
    detected_offline_at_s: Optional[float] = None


class DecentralizedFailureDetector:
    """Per-drone distributed failure detector with suspicion & gossip epoch consensus."""

    def __init__(
        self,
        self_id: int,
        initial_peer_ids: List[int],
        suspected_timeout_s: float = 0.9,
        offline_timeout_s: float = 1.6,
    ) -> None:
        self.self_id = self_id
        self.suspected_timeout_s = suspected_timeout_s
        self.offline_timeout_s = offline_timeout_s
        self.epoch = 1
        self.members: Dict[int, MemberRecord] = {}
        for pid in initial_peer_ids:
            self.members[pid] = MemberRecord(drone_id=pid, health=DroneHealth.ALIVE, last_heard_s=0.0)

    def alive_ids(self) -> List[int]:
        return sorted(
            did
            for did, rec in self.members.items()
            if rec.health in (DroneHealth.ALIVE, DroneHealth.SUSPECTED)
        )

    def confirmed_alive_ids(self) -> List[int]:
        return sorted(
            did for did, rec in self.members.items() if rec.health == DroneHealth.ALIVE
        )

    def offline_ids(self) -> Set[int]:
        return {
            did
            for did, rec in self.members.items()
            if rec.health in (DroneHealth.OFFLINE, DroneHealth.EMERGENCY_LAND)
        }

    def observe_direct_heartbeat(
        self,
        peer_id: int,
        now_s: float,
        position: Optional[Vec3] = None,
        velocity: Optional[Vec3] = None,
        battery_pct: Optional[float] = None,
        health: DroneHealth = DroneHealth.ALIVE,
        incarnation: Optional[int] = None,
    ) -> bool:
        """Record direct MAVLink heartbeat / position telemetry from peer_id."""
        rec = self.members.get(peer_id)
        if rec is None:
            rec = MemberRecord(drone_id=peer_id)
            self.members[peer_id] = rec

        prev_health = rec.health
        if incarnation is not None:
            rec.incarnation = max(rec.incarnation, incarnation)
        else:
            rec.incarnation += 1
        rec.last_heard_s = now_s
        if position is not None:
            rec.position = position
        if velocity is not None:
            rec.velocity = velocity
        if battery_pct is not None:
            rec.battery_pct = battery_pct

        if health == DroneHealth.EMERGENCY_LAND:
            rec.health = DroneHealth.EMERGENCY_LAND
            if rec.detected_offline_at_s is None:
                rec.detected_offline_at_s = now_s
        elif prev_health != DroneHealth.EMERGENCY_LAND:
            rec.health = DroneHealth.ALIVE

        changed = rec.health != prev_health
        if changed:
            self.epoch += 1
        return changed

    def step(self, now_s: float) -> List[int]:
        """Advance local timeout checks. Returns list of newly declared offline peer IDs."""
        newly_offline: List[int] = []
        for did, rec in self.members.items():
            if did == self.self_id:
                rec.last_heard_s = now_s
                continue
            if rec.health in (DroneHealth.OFFLINE, DroneHealth.EMERGENCY_LAND):
                continue
            age = now_s - rec.last_heard_s
            if age >= self.offline_timeout_s:
                rec.health = DroneHealth.OFFLINE
                rec.detected_offline_at_s = now_s
                rec.incarnation += 1
                self.epoch += 1
                newly_offline.append(did)
            elif age >= self.suspected_timeout_s and rec.health == DroneHealth.ALIVE:
                rec.health = DroneHealth.SUSPECTED
        return newly_offline

    def export_gossip_digest(self) -> Dict[int, Dict[str, object]]:
        """Compact membership state digest for gossip over mesh."""
        return {
            did: {
                "h": rec.health.value,
                "inc": rec.incarnation,
                "t": round(rec.last_heard_s, 3),
            }
            for did, rec in self.members.items()
        }

    def merge_gossip_digest(self, sender_id: int, digest: Dict[int, Dict[str, object]], now_s: float) -> bool:
        """Merge peer membership digest using monotonic incarnation + health precedence."""
        changed = False
        for raw_did, info in digest.items():
            did = int(raw_did)
            if did == self.self_id:
                continue
            peer_health = DroneHealth(str(info["h"]))
            peer_inc = int(info["inc"])
            peer_t = float(info["t"])

            rec = self.members.get(did)
            if rec is None:
                self.members[did] = MemberRecord(
                    drone_id=did,
                    health=peer_health,
                    incarnation=peer_inc,
                    last_heard_s=peer_t,
                )
                self.epoch += 1
                changed = True
                continue

            # Indirect multi-hop liveness keeps distant drones alive
            if peer_health == DroneHealth.ALIVE and peer_t > rec.last_heard_s and rec.health != DroneHealth.EMERGENCY_LAND:
                rec.last_heard_s = peer_t
                if rec.health == DroneHealth.SUSPECTED:
                    rec.health = DroneHealth.ALIVE
                    changed = True

            # Emergency land or higher-incarnation offline propagates across hops
            if peer_health == DroneHealth.EMERGENCY_LAND and rec.health != DroneHealth.EMERGENCY_LAND:
                rec.health = DroneHealth.EMERGENCY_LAND
                rec.incarnation = max(rec.incarnation, peer_inc)
                if rec.detected_offline_at_s is None:
                    rec.detected_offline_at_s = now_s
                self.epoch += 1
                changed = True
            elif (
                peer_health == DroneHealth.OFFLINE
                and peer_inc > rec.incarnation
                and (now_s - rec.last_heard_s) > self.suspected_timeout_s
                and rec.health != DroneHealth.OFFLINE
            ):
                rec.health = DroneHealth.OFFLINE
                rec.incarnation = peer_inc
                if rec.detected_offline_at_s is None:
                    rec.detected_offline_at_s = now_s
                self.epoch += 1
                changed = True

        return changed
