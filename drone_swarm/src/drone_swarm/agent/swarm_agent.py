"""Per-drone decentralized SwarmAgent combining MAVLink, ORCA, CBBA, CEKF, and fault recovery."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Dict, List, Optional, Sequence, Tuple

from ..avoidance.orca_3d import NeighborAgent, Orca3DSolver
from ..consensus.estimator_consensus import ConsensusTargetEKF
from ..consensus.failure_detector import DecentralizedFailureDetector
from ..consensus.task_consensus import CbbaTaskConsensus, SwarmTask
from ..math3d import Vec3, enu_to_ned, ned_to_enu
from ..mavlink.mavlink_codec import (
    MAV_STATE_ACTIVE,
    MAV_STATE_CRITICAL,
    MSG_HEARTBEAT,
    MSG_LOCAL_POSITION_NED,
    MSG_STATUSTEXT,
    MSG_SYS_STATUS,
    MavlinkParser,
    encode_heartbeat,
    encode_local_position_ned,
    encode_statustext,
    encode_sys_status,
)
from ..mavlink.mesh_network import EdgeMeshNetwork
from ..missions.area_mapping import CollaborativeMapper
from ..missions.target_tracking import TargetEncirclementPlanner
from ..types import ArenaBounds, CylinderObstacle, DroneHealth, DroneTelemetry, MissionMode


@dataclass
class SwarmAgentConfig:
    drone_id: int
    peer_ids: List[int]
    mission_mode: MissionMode = MissionMode.MAPPING
    bounds: ArenaBounds = field(default_factory=ArenaBounds)
    cruise_altitude_m: float = 10.0
    altitude_stagger_m: float = 0.6
    safety_radius_m: float = 2.2
    drone_radius_m: float = 0.65
    max_speed_mps: float = 7.2
    max_vertical_speed_mps: float = 2.5
    sense_range_m: float = 25.0
    suspected_timeout_s: float = 0.9
    offline_timeout_s: float = 1.6
    cell_size_m: float = 4.0
    map_sensor_radius_m: float = 11.0
    orbit_radius_m: float = 12.0
    angular_speed_rad_s: float = 0.18
    heartbeat_interval_s: float = 0.25
    gossip_interval_s: float = 0.20


class SwarmAgent:
    """Autonomous onboard companion computer running on each quadcopter."""

    def __init__(
        self,
        config: SwarmAgentConfig,
        mesh: EdgeMeshNetwork,
        obstacles: Sequence[CylinderObstacle] = (),
        initial_target_hint: Vec3 = Vec3(0.0, 0.0, 0.0),
    ) -> None:
        self.cfg = config
        self.drone_id = config.drone_id
        self.sysid = config.drone_id + 1
        self.mesh = mesh
        self.obstacles = list(obstacles)
        self.cruise_z = config.cruise_altitude_m + config.drone_id * config.altitude_stagger_m

        self.parser = MavlinkParser()
        self.failure_detector = DecentralizedFailureDetector(
            self_id=self.drone_id,
            initial_peer_ids=config.peer_ids,
            suspected_timeout_s=config.suspected_timeout_s,
            offline_timeout_s=config.offline_timeout_s,
        )
        self.cbba = CbbaTaskConsensus(self_id=self.drone_id, max_bundle_size=1)
        self.orca = Orca3DSolver(
            safety_radius_m=config.safety_radius_m,
            max_speed_mps=config.max_speed_mps,
            max_vertical_speed_mps=config.max_vertical_speed_mps,
            sense_range_m=config.sense_range_m,
        )
        self.mapper = CollaborativeMapper(
            bounds=config.bounds,
            cell_size_m=config.cell_size_m,
            sensor_radius_m=config.map_sensor_radius_m,
        )
        self.cekf = ConsensusTargetEKF(self_id=self.drone_id, initial_pos=initial_target_hint)
        self.tracker = TargetEncirclementPlanner(
            orbit_radius_m=config.orbit_radius_m,
            angular_speed_rad_s=config.angular_speed_rad_s,
        )

        self.health = DroneHealth.ALIVE
        self._seq = 0
        self._last_hb_tx_s = -1e9
        self._last_gossip_tx_s = -1e9
        self._peer_cekf_cache: Dict[int, Dict[str, object]] = {}
        self._peer_degrees: Dict[int, int] = {}
        self.current_task_id: Optional[str] = None
        self.last_cmd_vel = Vec3()
        self.reroute_events: List[Tuple[float, str]] = []

    def _next_seq(self) -> int:
        s = self._seq
        self._seq = (self._seq + 1) & 0xFF
        return s

    def set_fault_state(self, health: DroneHealth) -> None:
        self.health = health
        if health == DroneHealth.OFFLINE:
            self.mesh.set_node_offline(self.drone_id, True)

    def _tx_mavlink_telemetry(self, tel: DroneTelemetry, now_s: float) -> None:
        if now_s - self._last_hb_tx_s < self.cfg.heartbeat_interval_s:
            return
        self._last_hb_tx_s = now_s
        sys_state = (
            MAV_STATE_CRITICAL if self.health == DroneHealth.EMERGENCY_LAND else MAV_STATE_ACTIVE
        )
        hb = encode_heartbeat(sysid=self.sysid, seq=self._next_seq(), system_status=sys_state)
        ned_p = enu_to_ned(tel.position)
        ned_v = enu_to_ned(tel.velocity)
        pos_pkt = encode_local_position_ned(
            sysid=self.sysid,
            time_boot_ms=int(now_s * 1000.0),
            x=ned_p.x,
            y=ned_p.y,
            z=ned_p.z,
            vx=ned_v.x,
            vy=ned_v.y,
            vz=ned_v.z,
            seq=self._next_seq(),
        )
        bat_pkt = encode_sys_status(
            sysid=self.sysid,
            battery_remaining=int(tel.battery_pct),
            seq=self._next_seq(),
        )
        self.mesh.broadcast(self.drone_id, hb + pos_pkt + bat_pkt, now_s, kind="mavlink")
        if self.health == DroneHealth.EMERGENCY_LAND:
            st = encode_statustext(
                sysid=self.sysid,
                text=f"DRONE {self.drone_id} EMERGENCY_LAND",
                severity=2,
                seq=self._next_seq(),
            )
            self.mesh.broadcast(self.drone_id, st, now_s, kind="mavlink")

    def _tx_gossip(self, now_s: float) -> None:
        if now_s - self._last_gossip_tx_s < self.cfg.gossip_interval_s:
            return
        self._last_gossip_tx_s = now_s
        payload: Dict[str, object] = {
            "id": self.drone_id,
            "deg": len(self.mesh.neighbor_ids(self.drone_id)),
            "mem": self.failure_detector.export_gossip_digest(),
            "bids": self.cbba.export_bids(),
        }
        if self.cfg.mission_mode == MissionMode.MAPPING:
            deltas = self.mapper.grid.pop_gossip_deltas(max_items=48)
            if deltas:
                payload["map"] = deltas
        else:
            payload["cekf"] = self.cekf.export_state()

        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.mesh.broadcast(self.drone_id, raw, now_s, kind="gossip")

    def _rx_mesh(self, now_s: float) -> None:
        msgs = self.mesh.pop_inbox(self.drone_id)
        alive_set = set(self.failure_detector.alive_ids())

        for sender_id, raw, kind in msgs:
            if kind == "mavlink":
                frames = self.parser.parse_bytes(raw)
                for fr in frames:
                    peer_id = fr.sysid - 1
                    if fr.msg_id == MSG_HEARTBEAT:
                        st = fr.fields["system_status"]
                        h = (
                            DroneHealth.EMERGENCY_LAND
                            if st == MAV_STATE_CRITICAL
                            else DroneHealth.ALIVE
                        )
                        if self.failure_detector.observe_direct_heartbeat(
                            peer_id, now_s, health=h
                        ):
                            self.reroute_events.append((now_s, f"peer_{peer_id}_{h.value}"))
                    elif fr.msg_id == MSG_LOCAL_POSITION_NED:
                        f = fr.fields
                        pos_enu = ned_to_enu(Vec3(f["x"], f["y"], f["z"]))
                        vel_enu = ned_to_enu(Vec3(f["vx"], f["vy"], f["vz"]))
                        self.failure_detector.observe_direct_heartbeat(
                            peer_id, now_s, position=pos_enu, velocity=vel_enu
                        )
                    elif fr.msg_id == MSG_SYS_STATUS:
                        self.failure_detector.observe_direct_heartbeat(
                            peer_id, now_s, battery_pct=float(fr.fields["battery_remaining"])
                        )
            elif kind == "gossip":
                try:
                    data = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                sid = int(data.get("id", sender_id))
                self._peer_degrees[sid] = int(data.get("deg", 1))
                if "mem" in data:
                    if self.failure_detector.merge_gossip_digest(sid, data["mem"], now_s):
                        self.reroute_events.append((now_s, f"gossip_membership_epoch_{self.failure_detector.epoch}"))
                    alive_set = set(self.failure_detector.alive_ids())
                if "bids" in data:
                    self.cbba.merge_peer_bids(sid, data["bids"], alive_set)
                if "map" in data:
                    self.mapper.grid.merge_deltas(data["map"])
                if "cekf" in data:
                    self._peer_cekf_cache[sid] = data["cekf"]

    def _build_orca_neighbors(self) -> List[NeighborAgent]:
        neighbors: List[NeighborAgent] = []
        for did, rec in self.failure_detector.members.items():
            if did == self.drone_id:
                continue
            # Ignore peers confirmed offline long ago unless actively descending
            if rec.health == DroneHealth.OFFLINE:
                # Keep avoiding last known position briefly for safety if nearby
                continue
            coop = rec.health == DroneHealth.ALIVE
            neighbors.append(
                NeighborAgent(
                    drone_id=did,
                    position=rec.position,
                    velocity=rec.velocity,
                    radius_m=self.cfg.drone_radius_m,
                    cooperative=coop,
                )
            )
        return neighbors

    def step(
        self,
        now_s: float,
        dt: float,
        own_telemetry: DroneTelemetry,
        target_detection: Optional[Vec3] = None,
    ) -> Vec3:
        """Execute one onboard perception -> consensus -> ORCA control cycle."""
        if self.health == DroneHealth.OFFLINE:
            self.last_cmd_vel = Vec3()
            return Vec3()

        # Keep own record fresh in local membership table
        self.failure_detector.observe_direct_heartbeat(
            self.drone_id,
            now_s,
            position=own_telemetry.position,
            velocity=own_telemetry.velocity,
            battery_pct=own_telemetry.battery_pct,
            health=self.health,
        )

        # 1. Receive mesh MAVLink & gossip
        self._rx_mesh(now_s)

        # 2. Failure detector timeout check
        newly_offline = self.failure_detector.step(now_s)
        if newly_offline:
            for dead_id in newly_offline:
                self.reroute_events.append((now_s, f"detected_offline_{dead_id}"))

        # Emergency landing mode: broadcast critical state & descend safely
        if self.health == DroneHealth.EMERGENCY_LAND:
            self._tx_mavlink_telemetry(own_telemetry, now_s)
            land_vel = Vec3(0.0, 0.0, -1.5)
            safe_vel = self.orca.compute_safe_velocity(
                ego_pos=own_telemetry.position,
                ego_vel=own_telemetry.velocity,
                preferred_vel=land_vel,
                neighbors=self._build_orca_neighbors(),
                obstacles=self.obstacles,
                ego_radius=self.cfg.drone_radius_m,
                z_bounds=(0.2, self.cfg.bounds.z_max),
                dt=dt,
            )
            self.last_cmd_vel = safe_vel
            return safe_vel

        alive_list = self.failure_detector.alive_ids()
        alive_set = set(alive_list)

        # 3. Mission estimation & decentralized task consensus
        if self.cfg.mission_mode == MissionMode.MAPPING:
            self.mapper.grid.observe_footprint(
                own_telemetry.position,
                self.cfg.map_sensor_radius_m,
                self.obstacles,
                now_s,
            )
            tasks = self.mapper.build_sector_tasks(self.cruise_z)
            self.cbba.build_bundle(
                tasks, own_telemetry.position, own_telemetry.battery_pct, alive_set, now_s
            )
            assigned = self.cbba.primary_task(tasks)
            self.current_task_id = assigned.task_id if assigned else None
            wp = self.mapper.compute_waypoint(own_telemetry.position, assigned, self.cruise_z)
            err = wp - own_telemetry.position
            pref_vel = (err * 1.6).clamp_norm(self.cfg.max_speed_mps)
        else:
            # TRACKING mode: CEKF predict + local update + consensus fusion
            self.cekf.predict(dt, now_s=now_s)
            if target_detection is not None:
                self.cekf.update_measurement(target_detection, now_s)

            peer_states = [
                st
                for pid, st in self._peer_cekf_cache.items()
                if pid in alive_set and pid != self.drone_id
            ]
            peer_degs = [
                self._peer_degrees.get(pid, 1)
                for pid in self._peer_cekf_cache
                if pid in alive_set and pid != self.drone_id
            ]
            self.cekf.fuse_consensus(
                peer_states,
                self_degree=len(self.mesh.neighbor_ids(self.drone_id)),
                neighbor_degrees=peer_degs,
                now_s=now_s,
            )
            estimate = self.cekf.get_estimate(now_s)
            tasks = self.tracker.build_orbit_tasks(
                estimate, alive_list, self.cruise_z, now_s
            )
            self.cbba.build_bundle(
                tasks, own_telemetry.position, own_telemetry.battery_pct, alive_set, now_s
            )
            assigned = self.cbba.primary_task(tasks)
            self.current_task_id = assigned.task_id if assigned else None
            pref_vel = self.tracker.compute_preferred_velocity(
                own_telemetry.position,
                assigned,
                estimate,
                self.cruise_z,
                max_speed_mps=self.cfg.max_speed_mps,
            )

        # 4. Transmit MAVLink telemetry + gossip
        self._tx_mavlink_telemetry(own_telemetry, now_s)
        self._tx_gossip(now_s)

        # 5. 3D ORCA collision avoidance (reciprocal with alive peers, non-coop with obstacles/emergency)
        safe_vel = self.orca.compute_safe_velocity(
            ego_pos=own_telemetry.position,
            ego_vel=own_telemetry.velocity,
            preferred_vel=pref_vel,
            neighbors=self._build_orca_neighbors(),
            obstacles=self.obstacles,
            ego_radius=self.cfg.drone_radius_m,
            z_bounds=(self.cfg.bounds.z_min, self.cfg.bounds.z_max),
            dt=dt,
        )
        self.last_cmd_vel = safe_vel
        return safe_vel
