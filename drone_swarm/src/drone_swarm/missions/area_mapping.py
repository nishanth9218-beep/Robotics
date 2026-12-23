"""Collaborative Bayesian occupancy & coverage mapping with CRDT gossip merge."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from ..consensus.task_consensus import SwarmTask
from ..math3d import Vec3, clamp
from ..types import ArenaBounds, CylinderObstacle


class OccupancyCoverageGrid:
    """2D occupancy + exploration coverage grid with conflict-free gossip merge."""

    def __init__(self, bounds: ArenaBounds, cell_size_m: float = 4.0) -> None:
        self.bounds = bounds
        self.cell_size_m = cell_size_m
        self.nx = max(1, int(math.ceil((bounds.x_max - bounds.x_min) / cell_size_m)))
        self.ny = max(1, int(math.ceil((bounds.y_max - bounds.y_min) / cell_size_m)))
        self.total_cells = self.nx * self.ny
        # explored_at[idx] >= 0.0 means explored at that timestamp; -1.0 means unknown
        self.explored_at: List[float] = [-1.0] * self.total_cells
        self.log_odds: List[float] = [0.0] * self.total_cells
        self._dirty_indices: set[int] = set()

    def idx(self, ix: int, iy: int) -> int:
        return iy * self.nx + ix

    def cell_center(self, ix: int, iy: int) -> Vec3:
        x = self.bounds.x_min + (ix + 0.5) * self.cell_size_m
        y = self.bounds.y_min + (iy + 0.5) * self.cell_size_m
        return Vec3(x, y, 0.0)

    def world_to_cell(self, pos: Vec3) -> Tuple[int, int]:
        ix = int(clamp((pos.x - self.bounds.x_min) / self.cell_size_m, 0, self.nx - 1))
        iy = int(clamp((pos.y - self.bounds.y_min) / self.cell_size_m, 0, self.ny - 1))
        return ix, iy

    def observe_footprint(
        self,
        drone_pos: Vec3,
        sensor_radius_m: float,
        obstacles: Sequence[CylinderObstacle],
        now_s: float,
    ) -> int:
        """Mark cells within sensor_radius_m as explored and update occupancy log-odds."""
        newly_explored = 0
        min_ix = max(0, int((drone_pos.x - sensor_radius_m - self.bounds.x_min) / self.cell_size_m))
        max_ix = min(self.nx - 1, int((drone_pos.x + sensor_radius_m - self.bounds.x_min) / self.cell_size_m))
        min_iy = max(0, int((drone_pos.y - sensor_radius_m - self.bounds.y_min) / self.cell_size_m))
        max_iy = min(self.ny - 1, int((drone_pos.y + sensor_radius_m - self.bounds.y_min) / self.cell_size_m))

        r_sq = sensor_radius_m * sensor_radius_m
        for iy in range(min_iy, max_iy + 1):
            cy = self.bounds.y_min + (iy + 0.5) * self.cell_size_m
            dy = cy - drone_pos.y
            for ix in range(min_ix, max_ix + 1):
                cx = self.bounds.x_min + (ix + 0.5) * self.cell_size_m
                dx = cx - drone_pos.x
                if dx * dx + dy * dy > r_sq:
                    continue
                k = self.idx(ix, iy)
                if self.explored_at[k] < 0.0:
                    newly_explored += 1
                self.explored_at[k] = max(self.explored_at[k], now_s)

                occupied = any(
                    (cx - o.center_xy[0]) ** 2 + (cy - o.center_xy[1]) ** 2 <= (o.radius_m + 0.5 * self.cell_size_m) ** 2
                    for o in obstacles
                )
                delta = 0.85 if occupied else -0.45
                self.log_odds[k] = clamp(self.log_odds[k] + delta, -4.0, 4.0)
                self._dirty_indices.add(k)
        return newly_explored

    def pop_gossip_deltas(self, max_items: int = 64) -> List[Tuple[int, float, float]]:
        """Export recently updated cells for mesh broadcast."""
        if not self._dirty_indices:
            return []
        batch: List[Tuple[int, float, float]] = []
        while self._dirty_indices and len(batch) < max_items:
            k = self._dirty_indices.pop()
            batch.append((k, round(self.explored_at[k], 2), round(self.log_odds[k], 2)))
        return batch

    def merge_deltas(self, deltas: Sequence[Tuple[int, float, float]]) -> int:
        """CRDT idempotent max-timestamp + log-odds merge from a peer drone."""
        new_cells = 0
        for k, ts, lo in deltas:
            if k < 0 or k >= self.total_cells:
                continue
            if ts > self.explored_at[k]:
                if self.explored_at[k] < 0.0:
                    new_cells += 1
                self.explored_at[k] = ts
                # Blend log-odds toward higher-confidence observation
                if abs(lo) > abs(self.log_odds[k]):
                    self.log_odds[k] = clamp(lo, -4.0, 4.0)
        return new_cells

    def coverage_pct(self) -> float:
        explored = sum(1 for t in self.explored_at if t >= 0.0)
        return 100.0 * explored / max(1, self.total_cells)

    def unexplored_cells(self) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        for iy in range(self.ny):
            for ix in range(self.nx):
                if self.explored_at[self.idx(ix, iy)] < 0.0:
                    out.append((ix, iy))
        return out


class CollaborativeMapper:
    """Generates frontier sector tasks and boustrophedon/nearest-cell guidance."""

    def __init__(
        self,
        bounds: ArenaBounds,
        cell_size_m: float = 4.0,
        sensor_radius_m: float = 11.0,
        sector_splits: int = 4,
    ) -> None:
        self.grid = OccupancyCoverageGrid(bounds=bounds, cell_size_m=cell_size_m)
        self.sensor_radius_m = sensor_radius_m
        self.sector_splits = sector_splits

    def build_sector_tasks(self, cruise_z: float) -> List[SwarmTask]:
        """Partition remaining unexplored cells into dynamic coarse sectors for CBBA."""
        nx, ny = self.grid.nx, self.grid.ny
        sx_step = max(1, math.ceil(nx / self.sector_splits))
        sy_step = max(1, math.ceil(ny / self.sector_splits))

        tasks: List[SwarmTask] = []
        for sy in range(self.sector_splits):
            iy0 = sy * sy_step
            iy1 = min(ny, (sy + 1) * sy_step)
            if iy0 >= iy1:
                continue
            for sx in range(self.sector_splits):
                ix0 = sx * sx_step
                ix1 = min(nx, (sx + 1) * sx_step)
                if ix0 >= ix1:
                    continue
                unexplored_pts: List[Vec3] = []
                total = 0
                for iy in range(iy0, iy1):
                    for ix in range(ix0, ix1):
                        total += 1
                        if self.grid.explored_at[self.grid.idx(ix, iy)] < 0.0:
                            unexplored_pts.append(self.grid.cell_center(ix, iy))
                if not unexplored_pts:
                    continue
                cx = sum(p.x for p in unexplored_pts) / len(unexplored_pts)
                cy = sum(p.y for p in unexplored_pts) / len(unexplored_pts)
                priority = 0.6 + 0.8 * (len(unexplored_pts) / max(1, total))
                tasks.append(
                    SwarmTask(
                        task_id=f"sector_{sx}_{sy}",
                        position=Vec3(cx, cy, cruise_z),
                        priority=priority,
                    )
                )
        return tasks

    def compute_waypoint(
        self,
        ego_pos: Vec3,
        assigned_task: Optional[SwarmTask],
        cruise_z: float,
    ) -> Vec3:
        """Select the best unexplored target cell inside the assigned sector (or globally)."""
        nx, ny = self.grid.nx, self.grid.ny
        sx_step = max(1, math.ceil(nx / self.sector_splits))
        sy_step = max(1, math.ceil(ny / self.sector_splits))

        candidates: List[Vec3] = []
        if assigned_task is not None and assigned_task.task_id.startswith("sector_"):
            _, sx_s, sy_s = assigned_task.task_id.split("_")
            sx, sy = int(sx_s), int(sy_s)
            ix0, ix1 = sx * sx_step, min(nx, (sx + 1) * sx_step)
            iy0, iy1 = sy * sy_step, min(ny, (sy + 1) * sy_step)
            for iy in range(iy0, iy1):
                for ix in range(ix0, ix1):
                    if self.grid.explored_at[self.grid.idx(ix, iy)] < 0.0:
                        c = self.grid.cell_center(ix, iy)
                        candidates.append(Vec3(c.x, c.y, cruise_z))

        if not candidates:
            for ix, iy in self.grid.unexplored_cells():
                c = self.grid.cell_center(ix, iy)
                candidates.append(Vec3(c.x, c.y, cruise_z))

        if not candidates:
            # Mapping complete: hold station
            return Vec3(ego_pos.x, ego_pos.y, cruise_z)

        # Nearest unexplored cell inside sector for smooth sweep
        best = min(candidates, key=lambda p: ego_pos.dist_xy(p))
        return best
