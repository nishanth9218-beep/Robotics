"""Pure-Python AMR fleet task scheduler, time-space reservation table, and auto-charging arbiter."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Set, Tuple

from amr_fleet.cbs_solver import CBSSolver, Coord, WarehouseGridGraph


@dataclass(frozen=True)
class StationPose:
    name: str
    x: float
    y: float
    yaw: float = 0.0


@dataclass(frozen=True)
class ConflictZone:
    name: str
    min_x: float
    max_x: float
    min_y: float
    max_y: float

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (
            (self.min_x - margin) <= x <= (self.max_x + margin)
            and (self.min_y - margin) <= y <= (self.max_y + margin)
        )


@dataclass
class RobotState:
    robot_id: str
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    battery_pct: float = 100.0
    status: str = "IDLE"  # IDLE, EN_ROUTE_PICKUP, EN_ROUTE_DROPOFF, EN_ROUTE_CHARGE, CHARGING
    current_task_id: Optional[str] = None
    phase: str = "NONE"  # PICKUP, DROPOFF, CHARGE, NONE


@dataclass
class FleetTask:
    task_id: str
    pickup_station: str
    dropoff_station: str
    priority: int = 1
    status: str = "PENDING"  # PENDING, ACTIVE, COMPLETED, FAILED
    assigned_robot: Optional[str] = None
    phase: str = "PICKUP"  # PICKUP -> DROPOFF | CHARGE
    is_charging_task: bool = False


class TimeSpaceReserver:
    """Discrete (cell_x, cell_y, time_bin) reservation table for MAPF-lite deadlock prevention."""

    def __init__(self, cell_size_m: float = 1.0, time_step_s: float = 1.0) -> None:
        self.cell_size_m = max(0.25, cell_size_m)
        self.time_step_s = max(0.2, time_step_s)
        self._table: Dict[Tuple[int, int, int], str] = {}

    def _to_cell(self, x: float, y: float) -> Tuple[int, int]:
        return (math.floor(x / self.cell_size_m), math.floor(y / self.cell_size_m))

    def reserve_trajectory(
        self,
        robot_id: str,
        waypoints: List[Tuple[float, float, float]],
    ) -> Tuple[bool, Optional[Tuple[int, int, int]]]:
        """Attempt to reserve all (x, y, t_s) cells atomically; rollback on conflict."""
        needed: Set[Tuple[int, int, int]] = set()
        for x, y, t_s in waypoints:
            cx, cy = self._to_cell(x, y)
            tb = max(0, int(round(t_s / self.time_step_s)))
            # Reserve 1-cell footprint + adjacent time step for safety buffer
            for dt in (tb, tb + 1):
                key = (cx, cy, dt)
                owner = self._table.get(key)
                if owner is not None and owner != robot_id:
                    return False, key
                needed.add(key)

        self.release_robot(robot_id)
        for key in needed:
            self._table[key] = robot_id
        return True, None

    def release_robot(self, robot_id: str) -> None:
        stale = [k for k, v in self._table.items() if v == robot_id]
        for k in stale:
            del self._table[k]

    def clear(self) -> None:
        self._table.clear()


class FleetCoordinator:
    """Schedules warehouse pickup/dropoff missions, auto-charging, and prevents multi-AMR deadlocks."""

    def __init__(
        self,
        stations: Dict[str, StationPose],
        conflict_zones: Optional[Dict[str, ConflictZone]] = None,
        min_battery_pct: float = 20.0,
        inter_robot_yield_dist: float = 1.15,
        charging_station_name: str = "charging_bay",
    ) -> None:
        self.stations = dict(stations)
        self.conflict_zones = dict(conflict_zones or {})
        self.min_battery_pct = min_battery_pct
        self.inter_robot_yield_dist = inter_robot_yield_dist
        self.charging_station_name = charging_station_name
        self.robots: Dict[str, RobotState] = {}
        self.tasks: Dict[str, FleetTask] = {}
        self.zone_locks: Dict[str, str] = {}  # zone_name -> robot_id
        self.reserver = TimeSpaceReserver(cell_size_m=1.0, time_step_s=1.0)
        self.cbs_graph = WarehouseGridGraph(width=15, height=11, cell_spacing_m=1.2)
        self.cbs_solver = CBSSolver(self.cbs_graph)
        self.cbs_paths: Dict[str, List[Coord]] = {}
        self.handoff_events: List[Tuple[str, str, str]] = []  # (task_id, from_robot, to_robot)
        self._task_seq = 0

    def register_robot(self, robot_id: str, x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> None:
        self.robots[robot_id] = RobotState(robot_id=robot_id, x=x, y=y, yaw=yaw)

    def update_robot_pose(self, robot_id: str, x: float, y: float, yaw: float, battery_pct: float = 100.0) -> None:
        if robot_id not in self.robots:
            self.register_robot(robot_id, x, y, yaw)
        r = self.robots[robot_id]
        r.x = x
        r.y = y
        r.yaw = yaw
        r.battery_pct = battery_pct
        self._refresh_zone_locks(robot_id)

    def _refresh_zone_locks(self, robot_id: str) -> None:
        r = self.robots[robot_id]
        for z_name, zone in self.conflict_zones.items():
            owner = self.zone_locks.get(z_name)
            if zone.contains(r.x, r.y, margin=0.25):
                if owner is None:
                    self.zone_locks[z_name] = robot_id
            elif owner == robot_id:
                del self.zone_locks[z_name]

    def submit_task(self, pickup_station: str, dropoff_station: str, priority: int = 1) -> FleetTask:
        if pickup_station not in self.stations:
            raise ValueError(f"Unknown pickup station: {pickup_station}")
        if dropoff_station not in self.stations:
            raise ValueError(f"Unknown dropoff station: {dropoff_station}")
        self._task_seq += 1
        task_id = f"task_{self._task_seq:04d}"
        task = FleetTask(
            task_id=task_id,
            pickup_station=pickup_station,
            dropoff_station=dropoff_station,
            priority=priority,
        )
        self.tasks[task_id] = task
        return task

    def schedule_auto_charging(self) -> List[Tuple[str, FleetTask, StationPose]]:
        """Pull <20% battery robots out of service, hand off unpicked orders, and route to dock."""
        if self.charging_station_name not in self.stations:
            return []
        charge_pose = self.stations[self.charging_station_name]
        dispatched: List[Tuple[str, FleetTask, StationPose]] = []
        handed_off_tasks: Dict[str, str] = {}

        for r in sorted(self.robots.values(), key=lambda rb: rb.robot_id):
            if r.battery_pct >= self.min_battery_pct:
                continue
            if r.status == "EN_ROUTE_PICKUP" and r.current_task_id:
                # Re-queue unpicked order so an idle healthy AMR picks it up immediately
                old_tid = r.current_task_id
                t = self.tasks[old_tid]
                t.status = "PENDING"
                t.assigned_robot = None
                t.phase = "PICKUP"
                handed_off_tasks[old_tid] = r.robot_id
                r.status = "IDLE"
                r.current_task_id = None
                r.phase = "NONE"

            if r.status == "IDLE":
                self._task_seq += 1
                tid = f"charge_{self._task_seq:04d}"
                task = FleetTask(
                    task_id=tid,
                    pickup_station=self.charging_station_name,
                    dropoff_station=self.charging_station_name,
                    priority=99,
                    status="ACTIVE",
                    assigned_robot=r.robot_id,
                    phase="CHARGE",
                    is_charging_task=True,
                )
                self.tasks[tid] = task
                r.status = "EN_ROUTE_CHARGE"
                r.current_task_id = tid
                r.phase = "CHARGE"
                dispatched.append((r.robot_id, task, charge_pose))
        self._pending_handoff_sources = handed_off_tasks
        return dispatched

    def assign_pending_tasks(self) -> List[Tuple[str, FleetTask, StationPose]]:
        """Schedule low-battery auto-docking & handoffs first, then assign orders to healthy AMRs."""
        assignments = self.schedule_auto_charging()
        handoff_sources = getattr(self, "_pending_handoff_sources", {})
        pending = sorted(
            (t for t in self.tasks.values() if t.status == "PENDING"),
            key=lambda t: (-t.priority, t.task_id),
        )
        for task in pending:
            pickup_pose = self.stations[task.pickup_station]
            idle_candidates = [
                r
                for r in self.robots.values()
                if r.status == "IDLE" and r.battery_pct >= self.min_battery_pct
            ]
            if not idle_candidates:
                break
            best_robot = min(
                idle_candidates,
                key=lambda r: math.hypot(r.x - pickup_pose.x, r.y - pickup_pose.y),
            )
            task.status = "ACTIVE"
            task.assigned_robot = best_robot.robot_id
            task.phase = "PICKUP"
            best_robot.status = "EN_ROUTE_PICKUP"
            best_robot.current_task_id = task.task_id
            best_robot.phase = "PICKUP"
            if task.task_id in handoff_sources:
                self.handoff_events.append(
                    (task.task_id, handoff_sources[task.task_id], best_robot.robot_id)
                )
            assignments.append((best_robot.robot_id, task, pickup_pose))
        return assignments

    def plan_cbs_routes(self, goals_world: Dict[str, Tuple[float, float]]) -> Optional[Dict[str, List[Coord]]]:
        """Solve deadlock-free paths across 1.2 m grid nodes via Conflict-Based Search."""
        def world_to_node(wx: float, wy: float) -> Coord:
            gx = max(0, min(self.cbs_graph.width - 1, int(round((wx + 7.5) / self.cbs_graph.cell_spacing_m))))
            gy = max(0, min(self.cbs_graph.height - 1, int(round((wy + 4.8) / self.cbs_graph.cell_spacing_m))))
            return (gx, gy)

        starts = {rid: world_to_node(self.robots[rid].x, self.robots[rid].y) for rid in goals_world if rid in self.robots}
        goals = {rid: world_to_node(gx, gy) for rid, (gx, gy) in goals_world.items() if rid in starts}
        if not starts:
            return {}
        solved = self.cbs_solver.solve(starts, goals)
        if solved is not None:
            self.cbs_paths = solved
        return solved

    def mark_leg_completed(self, robot_id: str) -> Optional[StationPose]:
        """Advance PICKUP -> DROPOFF, or complete DROPOFF/CHARGE and update state."""
        r = self.robots.get(robot_id)
        if not r or not r.current_task_id:
            return None
        task = self.tasks[r.current_task_id]
        if task.is_charging_task:
            task.status = "COMPLETED"
            r.status = "CHARGING"
            r.current_task_id = None
            r.phase = "NONE"
            self.reserver.release_robot(robot_id)
            return None

        if task.phase == "PICKUP":
            task.phase = "DROPOFF"
            r.status = "EN_ROUTE_DROPOFF"
            r.phase = "DROPOFF"
            return self.stations[task.dropoff_station]

        task.status = "COMPLETED"
        r.status = "IDLE"
        r.current_task_id = None
        r.phase = "NONE"
        self.reserver.release_robot(robot_id)
        return None

    def mark_task_failed(self, robot_id: str) -> None:
        r = self.robots.get(robot_id)
        if not r:
            return
        if r.current_task_id and r.current_task_id in self.tasks:
            self.tasks[r.current_task_id].status = "FAILED"
        r.status = "IDLE"
        r.current_task_id = None
        r.phase = "NONE"
        self.reserver.release_robot(robot_id)

    def should_yield(self, robot_id: str) -> Tuple[bool, str]:
        """Return (True, reason) if robot must yield to another AMR in zone or proximity."""
        r = self.robots.get(robot_id)
        if r is None:
            return False, ""

        for z_name, zone in self.conflict_zones.items():
            owner = self.zone_locks.get(z_name)
            if owner and owner != robot_id and zone.contains(r.x, r.y, margin=0.85):
                return True, f"conflict_zone:{z_name}:owned_by:{owner}"

        for other_id, other in self.robots.items():
            if other_id == robot_id:
                continue
            dist = math.hypot(r.x - other.x, r.y - other.y)
            if dist < self.inter_robot_yield_dist and robot_id > other_id:
                return True, f"proximity_yield:{other_id}:dist={dist:.2f}m"

        return False, ""

    def snapshot(self) -> dict:
        return {
            "robots": {
                rid: {
                    "x": round(r.x, 3),
                    "y": round(r.y, 3),
                    "yaw": round(r.yaw, 3),
                    "battery_pct": round(r.battery_pct, 1),
                    "status": r.status,
                    "task": r.current_task_id,
                    "phase": r.phase,
                }
                for rid, r in sorted(self.robots.items())
            },
            "zone_locks": dict(self.zone_locks),
            "cbs_paths": {rid: list(p) for rid, p in self.cbs_paths.items()},
            "handoff_events": list(self.handoff_events[-10:]),
            "tasks": {
                tid: {
                    "pickup": t.pickup_station,
                    "dropoff": t.dropoff_station,
                    "status": t.status,
                    "robot": t.assigned_robot,
                    "phase": t.phase,
                }
                for tid, t in self.tasks.items()
            },
        }
