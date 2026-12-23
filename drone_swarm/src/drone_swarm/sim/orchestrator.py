"""Multi-drone headless simulation orchestrator with live fault injection."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple

from ..agent.swarm_agent import SwarmAgent, SwarmAgentConfig
from ..math3d import Vec3
from ..mavlink.mesh_network import EdgeMeshNetwork
from ..types import (
    ArenaBounds,
    DroneHealth,
    FaultEvent,
    FaultType,
    MissionMode,
    SwarmMetrics,
)
from .quadcopter_6dof import Quadcopter6DOF
from .world import SwarmWorld


@dataclass
class FrameSnapshot:
    time_s: float
    drones: Dict[int, Tuple[float, float, float, str, Optional[str]]]
    target_xy: Tuple[float, float]
    coverage_pct: float
    min_sep_m: float
    mean_cekf_err_m: float


@dataclass
class SimulationResult:
    mode: MissionMode
    num_drones: int
    duration_s: float
    metrics: SwarmMetrics
    snapshots: List[FrameSnapshot] = field(default_factory=list)
    fault_events: List[FaultEvent] = field(default_factory=list)
    union_coverage_pct: float = 0.0


class SwarmSimulation:
    """Runs 5-10 autonomous PX4-like quadcopters over an edge MAVLink mesh."""

    def __init__(
        self,
        num_drones: int = 7,
        mode: MissionMode = MissionMode.MAPPING,
        bounds: ArenaBounds = ArenaBounds(),
        mesh_range_m: float = 75.0,
        packet_loss_prob: float = 0.02,
        faults: Sequence[FaultEvent] = (),
        seed: int = 42,
    ) -> None:
        if not 2 <= num_drones <= 16:
            raise ValueError("num_drones must be between 2 and 16")
        self.num_drones = num_drones
        self.mode = mode
        self.bounds = bounds
        self.world = SwarmWorld(bounds=bounds, seed=seed)
        self.mesh = EdgeMeshNetwork(
            comm_range_m=mesh_range_m,
            packet_loss_prob=packet_loss_prob,
            seed=seed,
        )
        self.faults = [
            FaultEvent(
                trigger_time_s=f.trigger_time_s,
                drone_id=f.drone_id,
                fault_type=f.fault_type,
                duration_s=f.duration_s,
            )
            for f in faults
        ]

        peer_ids = list(range(num_drones))
        spawns = self.world.spawn_positions(num_drones)
        target_hint = self.world.target.state_at(0.0).position

        self.drones: List[Quadcopter6DOF] = []
        self.agents: List[SwarmAgent] = []
        for did in peer_ids:
            q = Quadcopter6DOF(drone_id=did, initial_pos=spawns[did])
            self.mesh.register_node(did, spawns[did])
            cfg = SwarmAgentConfig(
                drone_id=did,
                peer_ids=peer_ids,
                mission_mode=mode,
                bounds=bounds,
            )
            agent = SwarmAgent(
                config=cfg,
                mesh=self.mesh,
                obstacles=self.world.obstacles,
                initial_target_hint=target_hint,
            )
            self.drones.append(q)
            self.agents.append(agent)

        self._fault_trigger_times: Dict[int, float] = {}
        self._fault_detected_recorded: set[int] = set()

    def _apply_faults(self, now_s: float) -> None:
        for ev in self.faults:
            if not ev.applied and now_s >= ev.trigger_time_s:
                ev.applied = True
                did = ev.drone_id
                if not 0 <= did < self.num_drones:
                    continue
                self._fault_trigger_times[did] = now_s
                if ev.fault_type == FaultType.OFFLINE:
                    self.drones[did].health = DroneHealth.OFFLINE
                    self.agents[did].set_fault_state(DroneHealth.OFFLINE)
                elif ev.fault_type == FaultType.MOTOR_DEGRADED:
                    self.drones[did].health = DroneHealth.EMERGENCY_LAND
                    self.agents[did].set_fault_state(DroneHealth.EMERGENCY_LAND)
                elif ev.fault_type == FaultType.COMMS_PARTITION:
                    half = self.num_drones // 2
                    grp_a = set(range(half))
                    grp_b = set(range(half, self.num_drones))
                    self.mesh.set_partition([grp_a, grp_b])

            if (
                ev.applied
                and ev.fault_type == FaultType.COMMS_PARTITION
                and ev.duration_s is not None
                and now_s >= ev.trigger_time_s + ev.duration_s
            ):
                self.mesh.set_partition(None)

    def _union_coverage_pct(self) -> float:
        alive_grids = [
            a.mapper.grid for a in self.agents if a.health != DroneHealth.OFFLINE
        ]
        if not alive_grids:
            alive_grids = [a.mapper.grid for a in self.agents]
        total = alive_grids[0].total_cells
        explored = sum(
            1
            for k in range(total)
            if any(g.explored_at[k] >= 0.0 for g in alive_grids)
        )
        return 100.0 * explored / max(1, total)

    def run(
        self,
        duration_s: float = 35.0,
        dt: float = 0.05,
        snapshot_interval_s: float = 0.5,
    ) -> SimulationResult:
        steps = int(math.ceil(duration_s / dt))
        metrics = SwarmMetrics()
        snapshots: List[FrameSnapshot] = []
        cekf_errors: List[float] = []
        last_snap = -1e9
        wind = Vec3(0.35, -0.20, 0.0)

        for step_idx in range(steps):
            now_s = step_idx * dt
            self._apply_faults(now_s)
            self.mesh.step(now_s)
            target_truth = self.world.target.state_at(now_s)

            # 1. Step each autonomous SwarmAgent + 6-DOF drone
            for did in range(self.num_drones):
                q = self.drones[did]
                ag = self.agents[did]
                tel = q.telemetry(now_s)
                det = (
                    self.world.sense_target(q.position, now_s)
                    if (self.mode == MissionMode.TRACKING and q.health == DroneHealth.ALIVE)
                    else None
                )
                vel_cmd = ag.step(now_s, dt, tel, target_detection=det)
                q.step(vel_cmd, dt, self.bounds, wind=wind)
                self.mesh.update_node_position(did, q.position)

            # 2. Measure fault detection latency across surviving peers
            for dead_id, trig_t in self._fault_trigger_times.items():
                if dead_id in self._fault_detected_recorded:
                    continue
                if self.drones[dead_id].health not in (
                    DroneHealth.OFFLINE,
                    DroneHealth.EMERGENCY_LAND,
                ):
                    continue
                surviving = [
                    a for a in self.agents if a.drone_id != dead_id and a.health == DroneHealth.ALIVE
                ]
                if surviving and all(
                    dead_id in a.failure_detector.offline_ids() for a in surviving
                ):
                    metrics.fault_detection_latencies_s[dead_id] = round(now_s - trig_t, 3)
                    self._fault_detected_recorded.add(dead_id)

            # 3. Compute separation metrics among active airborne drones
            active_airborne = [
                q
                for q in self.drones
                if q.health != DroneHealth.OFFLINE and q.position.z > 1.0
            ]
            step_min_sep = float("inf")
            for i in range(len(active_airborne)):
                for j in range(i + 1, len(active_airborne)):
                    d = active_airborne[i].position.dist_to(active_airborne[j].position)
                    if d < step_min_sep:
                        step_min_sep = d
                    if d < metrics.min_inter_drone_dist_m:
                        metrics.min_inter_drone_dist_m = d
                    if d < 1.1:
                        metrics.collision_count += 1
                    elif d < 1.8:
                        metrics.near_miss_count += 1

            # 4. Target CEKF tracking error (after 2s warmup)
            if self.mode == MissionMode.TRACKING and now_s >= 2.0:
                alive_agents = [a for a in self.agents if a.health == DroneHealth.ALIVE]
                if alive_agents:
                    errs = [
                        a.cekf.get_estimate(now_s).position.dist_xy(target_truth.position)
                        for a in alive_agents
                    ]
                    mean_err = sum(errs) / len(errs)
                    cekf_errors.append(mean_err)
                    metrics.max_tracking_error_m = max(
                        metrics.max_tracking_error_m, max(errs)
                    )

            # 5. Snapshot for visualization/replay
            if now_s - last_snap >= snapshot_interval_s - 1e-6:
                last_snap = now_s
                cov = (
                    self._union_coverage_pct()
                    if self.mode == MissionMode.MAPPING
                    else 0.0
                )
                mean_e = (
                    sum(
                        a.cekf.get_estimate(now_s).position.dist_xy(target_truth.position)
                        for a in self.agents
                        if a.health == DroneHealth.ALIVE
                    )
                    / max(1, sum(1 for a in self.agents if a.health == DroneHealth.ALIVE))
                    if self.mode == MissionMode.TRACKING
                    else 0.0
                )
                snapshots.append(
                    FrameSnapshot(
                        time_s=round(now_s, 2),
                        drones={
                            q.drone_id: (
                                round(q.position.x, 2),
                                round(q.position.y, 2),
                                round(q.position.z, 2),
                                q.health.value,
                                self.agents[q.drone_id].current_task_id,
                            )
                            for q in self.drones
                        },
                        target_xy=(
                            round(target_truth.position.x, 2),
                            round(target_truth.position.y, 2),
                        ),
                        coverage_pct=round(cov, 2),
                        min_sep_m=round(step_min_sep, 2) if step_min_sep < 1e6 else 99.9,
                        mean_cekf_err_m=round(mean_e, 2),
                    )
                )

        union_cov = self._union_coverage_pct() if self.mode == MissionMode.MAPPING else 0.0
        metrics.area_coverage_pct = round(union_cov, 2)
        if cekf_errors:
            metrics.mean_tracking_error_m = round(sum(cekf_errors) / len(cekf_errors), 3)
            metrics.max_tracking_error_m = round(metrics.max_tracking_error_m, 3)
        metrics.mavlink_packets_sent = self.mesh.packets_sent
        metrics.mavlink_packets_received = self.mesh.packets_delivered
        metrics.mavlink_packets_dropped = self.mesh.packets_dropped
        metrics.consensus_epochs = max(
            a.failure_detector.epoch for a in self.agents
        )

        return SimulationResult(
            mode=self.mode,
            num_drones=self.num_drones,
            duration_s=duration_s,
            metrics=metrics,
            snapshots=snapshots,
            fault_events=self.faults,
            union_coverage_pct=round(union_cov, 2),
        )
