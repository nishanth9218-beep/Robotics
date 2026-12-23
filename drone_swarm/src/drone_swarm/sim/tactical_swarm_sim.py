"""Tactical GPS-denied swarm engine integrating Zenoh/Raft, 3D Voxels, Relay, Min-Snap & SE(3)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple

from ..avoidance.orca_3d import NeighborAgent, Orca3DSolver
from ..comms.rf_propagation import RfChannelModel
from ..consensus.task_consensus import CbbaTaskConsensus, SwarmTask
from ..consensus.zenoh_raft_gossip import RaftNode, RaftRole, ZenohPeerBus
from ..control.se3_controller import RigidBodyQuadcopterSE3, SE3GeometricController
from ..mapping.voxel_3d import VoxelMap3D, point_in_static_obstacle
from ..math3d import Vec3, clamp, rot_to_euler
from ..planning.min_snap import MinSnapTrajectory, plan_esdf_min_snap
from ..planning.relay_planner import CommunicationAwarePlanner
from ..types import DroneHealth, DroneRole
from .quadcopter_6dof import Quadcopter6DOF
from .urban_world import UrbanIndoorWorld


@dataclass
class TacticalSnapshot:
    time_s: float
    gcs_connected: bool
    raft_leader_id: Optional[int]
    raft_term: int
    drones: Dict[int, Dict[str, object]]
    links: List[Dict[str, object]]
    voxel_explored_pct: float
    frontier_count: int
    min_sep_m: float
    jammer_active: bool
    events: List[str] = field(default_factory=list)


class TacticalSwarmEngine:
    """Runs 6-10 autonomous drones in a GPS-denied 3D urban/indoor environment."""

    def __init__(
        self,
        num_drones: int = 8,
        seed: int = 42,
    ) -> None:
        if not 5 <= num_drones <= 12:
            raise ValueError("num_drones should be 5..12")
        self.num_drones = num_drones
        self.world = UrbanIndoorWorld()
        self.rf_model = RfChannelModel()
        self.bus = ZenohPeerBus(
            rf_model=self.rf_model,
            walls=self.world.walls,
            jammers=self.world.jammers,
            seed=seed,
        )
        self.comm_planner = CommunicationAwarePlanner(
            rf_model=self.rf_model,
            relay_trigger_dbm=-71.0,
        )
        self.orca = Orca3DSolver(
            safety_radius_m=2.0,
            max_speed_mps=5.8,
            sense_range_m=22.0,
        )
        self.se3_ctrl = SE3GeometricController()

        peer_ids = list(range(num_drones))
        spawns = self.world.spawn_positions(num_drones)

        self.drones: List[Quadcopter6DOF] = []
        self.raft_nodes: List[RaftNode] = []
        self.voxels: List[VoxelMap3D] = []
        self.cbba: List[CbbaTaskConsensus] = []
        self.roles: Dict[int, DroneRole] = {}
        self.goals: Dict[int, Vec3] = {}
        self.trajectories: Dict[int, Tuple[float, MinSnapTrajectory]] = {}
        self.roll_angles_deg: Dict[int, float] = {i: 0.0 for i in peer_ids}
        self.relay_targets: Dict[int, Vec3] = {}
        self.slalom_passes: int = 0
        self.gcs_connected: bool = True
        self.now_s: float = 0.0
        self.events: List[str] = []
        self.snapshots: List[TacticalSnapshot] = []
        self.min_inter_drone_dist_m: float = float("inf")
        self.collision_count: int = 0

        for i in peer_ids:
            q = Quadcopter6DOF(drone_id=i, initial_pos=spawns[i])
            self.drones.append(q)
            self.bus.register_peer(i, spawns[i])
            self.raft_nodes.append(RaftNode(i, peer_ids, self.bus))
            self.voxels.append(VoxelMap3D(bounds=self.world.bounds, voxel_size_m=2.5))
            self.cbba.append(CbbaTaskConsensus(self_id=i))
            self.roles[i] = DroneRole.SCOUT
            self.goals[i] = spawns[i]
            # Subscribe to peer CRDT 3D voxel deltas over Zenoh
            self.bus.subscribe(i, "swarm/*/voxels/*", self._make_voxel_cb(i))

        self._last_alloc_s = -1e9
        self._last_voxel_gossip_s = -1e9
        self._last_snap_s = -1e9

    def _make_voxel_cb(self, receiver_id: int):
        def _cb(key_expr: str, sender_id: int, raw: bytes) -> None:
            if self.drones[receiver_id].health == DroneHealth.OFFLINE:
                return
            import json
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception:
                return
            deltas = data.get("d", [])
            if deltas:
                self.voxels[receiver_id].merge_deltas(deltas)
        return _cb

    def kill_drone(self, drone_id: int) -> None:
        if 0 <= drone_id < self.num_drones and self.drones[drone_id].health != DroneHealth.OFFLINE:
            self.drones[drone_id].health = DroneHealth.OFFLINE
            self.roles[drone_id] = DroneRole.OFFLINE
            self.bus.set_peer_offline(drone_id, True)
            self.raft_nodes[drone_id].set_offline(True)
            self.events.append(f"t={self.now_s:.1f}s: KILLED Drone {drone_id}")

    def kill_ground_station(self) -> None:
        if self.gcs_connected:
            self.gcs_connected = False
            self.events.append(f"t={self.now_s:.1f}s: GROUND STATION KILLED (autonomous P2P mode)")

    def reconnect_ground_station(self) -> None:
        self.gcs_connected = True
        self.events.append(f"t={self.now_s:.1f}s: GROUND STATION OBSERVING")

    def toggle_jammer(self, active: Optional[bool] = None) -> bool:
        for j in self.world.jammers:
            j_new = (not j.active) if active is None else active
            self.world.jammers = [
                type(j)(j.jammer_id, j.center, j.radius_m, j.jam_power_db, j_new)
                for j in self.world.jammers
            ]
            self.bus.jammers = list(self.world.jammers)
            self.events.append(f"t={self.now_s:.1f}s: RF JAMMER {'ACTIVE' if j_new else 'CLEARED'}")
            return j_new
        return False

    def alive_ids(self) -> List[int]:
        return [q.drone_id for q in self.drones if q.health != DroneHealth.OFFLINE]

    def current_raft_leader(self) -> Tuple[Optional[int], int]:
        leaders = [
            (r.drone_id, r.current_term)
            for r in self.raft_nodes
            if not r._offline and r.role == RaftRole.LEADER
        ]
        if leaders:
            leaders.sort(key=lambda x: x[1], reverse=True)
            return leaders[0]
        max_term = max((r.current_term for r in self.raft_nodes if not r._offline), default=0)
        return (None, max_term)

    def _run_slalom_window_check(self, did: int, dt: float) -> Optional[Vec3]:
        """If drone is near a NarrowWindow, execute SE(3) knife-edge roll traversal."""
        q = self.drones[did]
        for win in self.world.windows:
            dist = q.position.dist_xy(win.center)
            if dist < 2.2 and abs(q.position.z - win.center.z) < 2.0:
                self.roles[did] = DroneRole.SLALOM
                plan = self.se3_ctrl.plan_narrow_gap(win)
                se3_body = RigidBodyQuadcopterSE3(initial_pos=q.position, initial_vel=q.velocity)
                nx, ny = win.normal_xy
                passage_dir = Vec3(nx, ny, 0.0)
                ctrl = self.se3_ctrl.compute_control(
                    se3_body.state,
                    pos_ref=plan.exit_point,
                    vel_ref=passage_dir * 4.5,
                    acc_ref=Vec3(),
                    knife_edge_roll_rad=plan.knife_edge_roll_rad,
                    passage_dir_xy=passage_dir,
                )
                self.roll_angles_deg[did] = round(math.degrees(ctrl.desired_roll_rad), 1)
                self.slalom_passes += 1
                return (plan.exit_point - q.position).normalized() * 4.8
        return None

    def union_voxel_explored_pct(self) -> float:
        alive = self.alive_ids()
        if not alive:
            return 0.0
        seen = set()
        for did in alive:
            seen.update(self.voxels[did].free_set)
            seen.update(self.voxels[did].occupied_set)
        return round(100.0 * len(seen) / max(1, self.voxels[alive[0]].total_voxels), 2)

    def step(self, dt: float = 0.05) -> None:
        self.now_s += dt
        now = self.now_s
        self.bus.step(now)
        alive = self.alive_ids()
        alive_set = set(alive)

        # 1. Step Raft P2P consensus on every alive drone (zero GCS dependency)
        for did in alive:
            self.raft_nodes[did].step(now)

        # 2. 3D Voxel raycast scanning (GPS-denied VIO frame) + Zenoh voxel gossip
        for did in alive:
            self.voxels[did].update_raycast_scan(
                sensor_pos=self.drones[did].position,
                walls=self.world.walls,
                windows=self.world.windows,
                now_s=now,
                max_range_m=15.0,
            )

        if now - self._last_voxel_gossip_s >= 0.35:
            self._last_voxel_gossip_s = now
            for did in alive:
                deltas = self.voxels[did].pop_deltas(max_items=60)
                if deltas:
                    self.bus.publish(did, f"swarm/d{did}/voxels/delta", {"d": deltas}, now)

        # 3. Decentralized frontier allocation (Raft Leader proposes; fallback local CBBA if partitioned)
        if now - self._last_alloc_s >= 0.60 and alive:
            self._last_alloc_s = now
            leader_id, _ = self.current_raft_leader()
            ref_id = leader_id if leader_id is not None else alive[0]
            frontiers = self.voxels[ref_id].extract_frontiers(cluster_cell_size_m=9.0)
            tasks = [
                SwarmTask(f.frontier_id, f.centroid, f.priority)
                for f in frontiers
            ]
            # Add strategic deep-corner exploration waypoints if initial courtyard clears
            if len(tasks) < len(alive):
                deep_pts = [
                    Vec3(-20.0, 14.0, 6.0),
                    Vec3(-20.0, -14.0, 6.0),
                    Vec3(20.0, 16.0, 6.5),
                    Vec3(20.0, -16.0, 6.5),
                    Vec3(0.0, 22.0, 7.0),
                    Vec3(0.0, -22.0, 7.0),
                ]
                for idx, pt in enumerate(deep_pts):
                    tasks.append(SwarmTask(f"deep_{idx}", pt, priority=0.8))

            # Comm-aware relay check: if any scout drops below relay trigger RSSI, assign corner relay
            pos_map = {did: self.drones[did].position for did in alive}
            endangered = self.comm_planner.find_endangered_scout(
                pos_map, self.world.walls, self.world.jammers
            )
            self.relay_targets.clear()
            for did in alive:
                if self.roles[did] != DroneRole.SLALOM:
                    self.roles[did] = DroneRole.SCOUT

            if endangered is not None and len(alive) >= 3:
                scout_id, _ = endangered
                candidates = [d for d in alive if d != scout_id and d != leader_id]
                if not candidates:
                    candidates = [d for d in alive if d != scout_id]
                relay_id = min(
                    candidates,
                    key=lambda d: self.drones[d].position.dist_to(self.drones[scout_id].position),
                )
                backbone = [self.drones[d].position for d in alive if d not in (scout_id, relay_id)]
                r_pt, _ = self.comm_planner.compute_optimal_relay_waypoint(
                    self.drones[scout_id].position,
                    backbone,
                    self.world.walls,
                    self.world.bounds,
                    self.world.jammers,
                    self.voxels[relay_id],
                    altitude_z=6.5,
                )
                self.roles[relay_id] = DroneRole.RELAY
                self.relay_targets[relay_id] = r_pt

            # CBBA consensus across alive drones + Raft commit
            for did in alive:
                if self.roles[did] == DroneRole.RELAY:
                    self.goals[did] = self.relay_targets[did]
                    continue
                self.cbba[did].build_bundle(
                    tasks, self.drones[did].position, self.drones[did].battery_pct, alive_set, now
                )
            for i in alive:
                for j in alive:
                    if i != j:
                        lq = self.bus.link_quality(i, j)
                        if lq is not None and lq.connected:
                            self.cbba[i].merge_peer_bids(j, self.cbba[j].export_bids(), alive_set)
            alloc: Dict[str, int] = {}
            for did in alive:
                if self.roles[did] == DroneRole.RELAY:
                    continue
                t = self.cbba[did].primary_task(tasks)
                if t is not None:
                    self.goals[did] = t.position
                    alloc[t.task_id] = did
                    self.trajectories[did] = (
                        now,
                        plan_esdf_min_snap(
                            self.drones[did].position,
                            t.position,
                            self.voxels[did],
                            v0=self.drones[did].velocity,
                        ),
                    )
            if leader_id is not None:
                self.raft_nodes[leader_id].propose_command(
                    {"alloc": alloc, "alive": alive}, now
                )

        # 4. Control step: Minimum-Snap sampling + SE(3) knife-edge slalom + 3D ORCA + wall guard
        for did in alive:
            q = self.drones[did]
            slalom_vel = self._run_slalom_window_check(did, dt)
            if slalom_vel is not None:
                pref_vel = slalom_vel
            else:
                self.roll_angles_deg[did] = round(math.degrees(q.roll_rad), 1)
                traj_entry = self.trajectories.get(did)
                if traj_entry is not None and self.roles[did] != DroneRole.RELAY:
                    t0, traj = traj_entry
                    samp = traj.sample(min(traj.total_duration, (now - t0) + 0.15))
                    pref_vel = (samp.position - q.position) * 1.4 + samp.velocity * 0.65
                else:
                    pref_vel = (self.goals[did] - q.position) * 1.3
                pref_vel = pref_vel.clamp_norm(5.5)

            # ESDF obstacle repulsion term so drones curve cleanly around indoor walls
            esdf_d, esdf_grad = self.voxels[did].query_esdf(q.position, search_radius_m=4.0)
            if esdf_d < 1.5 and self.roles[did] != DroneRole.SLALOM:
                pref_vel = (pref_vel + esdf_grad * (2.6 * (1.5 - esdf_d))).clamp_norm(5.5)

            neighbors = [
                NeighborAgent(
                    oid,
                    self.drones[oid].position,
                    self.drones[oid].velocity,
                    radius_m=0.65,
                    cooperative=True,
                )
                for oid in alive
                if oid != did
            ]
            safe_vel = self.orca.compute_safe_velocity(
                q.position,
                q.velocity,
                pref_vel,
                neighbors=neighbors,
                z_bounds=(self.world.bounds.z_min, self.world.bounds.z_max),
                dt=dt,
            )

            # Guard against wall penetration
            next_probe = q.position + safe_vel * (dt * 2.5)
            if point_in_static_obstacle(next_probe, self.world.walls, windows=self.world.windows):
                safe_vel = (esdf_grad * 2.5) if esdf_grad.norm_sq() > 1e-4 else Vec3(0.0, 0.0, 0.0)

            q.step(safe_vel, dt, self.world.bounds)
            self.bus.update_position(did, q.position)

        # 5. Separation metrics
        step_min_sep = float("inf")
        for i in range(len(alive)):
            for j in range(i + 1, len(alive)):
                d = self.drones[alive[i]].position.dist_to(self.drones[alive[j]].position)
                step_min_sep = min(step_min_sep, d)
                self.min_inter_drone_dist_m = min(self.min_inter_drone_dist_m, d)
                if d < 1.0:
                    self.collision_count += 1

        if now - self._last_snap_s >= 0.45:
            self._last_snap_s = now
            self.snapshots.append(self.snapshot(step_min_sep))

    def snapshot(self, step_min_sep: float = 99.9) -> TacticalSnapshot:
        leader_id, term = self.current_raft_leader()
        alive = self.alive_ids()
        links_out: List[Dict[str, object]] = []
        for i in range(len(alive)):
            for j in range(i + 1, len(alive)):
                a, b = alive[i], alive[j]
                lq = self.bus.link_quality(a, b)
                if lq is not None and lq.connected:
                    links_out.append(
                        {"a": a, "b": b, "rssi": lq.rssi_dbm, "walls": lq.wall_hits}
                    )

        ref_id = leader_id if (leader_id is not None and leader_id in alive) else (alive[0] if alive else 0)
        f_cnt = len(self.voxels[ref_id].extract_frontiers()) if alive else 0

        drones_dict = {
            q.drone_id: {
                "x": round(q.position.x, 2),
                "y": round(q.position.y, 2),
                "z": round(q.position.z, 2),
                "health": q.health.value,
                "role": self.roles[q.drone_id].value,
                "roll_deg": self.roll_angles_deg[q.drone_id],
                "bat": round(q.battery_pct, 1),
                "raft_role": self.raft_nodes[q.drone_id].role.value,
            }
            for q in self.drones
        }
        return TacticalSnapshot(
            time_s=round(self.now_s, 2),
            gcs_connected=self.gcs_connected,
            raft_leader_id=leader_id,
            raft_term=term,
            drones=drones_dict,
            links=links_out,
            voxel_explored_pct=self.union_voxel_explored_pct(),
            frontier_count=f_cnt,
            min_sep_m=round(step_min_sep, 2) if step_min_sep < 1e6 else 99.9,
            jammer_active=any(j.active for j in self.world.jammers),
            events=list(self.events[-8:]),
        )

    def run(
        self,
        duration_s: float = 25.0,
        dt: float = 0.05,
        scripted_events: Sequence[Tuple[float, str, int]] = (),
    ) -> List[TacticalSnapshot]:
        """Run headless tactical mission with scripted kill/GCS/jammer events."""
        triggered: set[int] = set()
        steps = int(math.ceil(duration_s / dt))
        for _ in range(steps):
            for idx, (t_ev, kind, arg) in enumerate(scripted_events):
                if idx not in triggered and self.now_s >= t_ev:
                    triggered.add(idx)
                    if kind == "kill_drone":
                        self.kill_drone(arg)
                    elif kind == "kill_gcs":
                        self.kill_ground_station()
                    elif kind == "jammer_on":
                        self.toggle_jammer(True)
                    elif kind == "jammer_off":
                        self.toggle_jammer(False)
            self.step(dt)
        return self.snapshots
