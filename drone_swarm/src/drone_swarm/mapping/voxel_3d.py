"""Onboard 3D Voxel Occupancy + ESDF Mapping & CRDT Frontier Extraction.

Models a Voxblox/FIESTA-style sparse 3D voxel hash grid:
- Log-odds occupancy updates along 3D LiDAR/depth rays
- Local 3D Euclidean Signed Distance Field (ESDF) distance & gradient queries
- 3D frontier clustering (known-free voxels adjacent to unknown 3D space)
- Conflict-free replicated delta synchronization over Zenoh gossip
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..math3d import Vec3, clamp
from ..types import ArenaBounds, CylinderObstacle, NarrowWindow, WallBox

VoxelKey = Tuple[int, int, int]


@dataclass(frozen=True)
class Frontier3D:
    frontier_id: str
    centroid: Vec3
    unknown_neighbors: int
    priority: float = 1.0


def _point_in_window(p: Vec3, windows: Sequence[NarrowWindow]) -> bool:
    for w in windows:
        dx = p.x - w.center.x
        dy = p.y - w.center.y
        dz = p.z - w.center.z
        nx, ny = w.normal_xy
        # Tangent perpendicular to normal in XY
        tx, ty = -ny, nx
        along = abs(dx * nx + dy * ny)
        across = abs(dx * tx + dy * ty)
        if along <= 0.5 * w.wall_thickness_m + 0.35 and across <= 0.5 * w.width_m and abs(dz) <= 0.5 * w.height_m:
            return True
    return False


def point_in_static_obstacle(
    p: Vec3,
    walls: Sequence[WallBox],
    cylinders: Sequence[CylinderObstacle] = (),
    windows: Sequence[NarrowWindow] = (),
) -> bool:
    if windows and _point_in_window(p, windows):
        return False
    for w in walls:
        if w.x_min <= p.x <= w.x_max and w.y_min <= p.y <= w.y_max and w.z_min <= p.z <= w.z_max:
            return True
    for c in cylinders:
        if p.z <= c.height_m and (p.x - c.center_xy[0]) ** 2 + (p.y - c.center_xy[1]) ** 2 <= c.radius_m ** 2:
            return True
    return False


class VoxelMap3D:
    """Sparse 3D voxel occupancy map with local ESDF and frontier detection."""

    def __init__(
        self,
        bounds: ArenaBounds = ArenaBounds(),
        voxel_size_m: float = 2.0,
        occ_thresh: float = 0.4,
        free_thresh: float = -0.35,
    ) -> None:
        self.bounds = bounds
        self.voxel_size_m = voxel_size_m
        self.occ_thresh = occ_thresh
        self.free_thresh = free_thresh
        self.log_odds: Dict[VoxelKey, float] = {}
        self.updated_at: Dict[VoxelKey, float] = {}
        self.occupied_set: Set[VoxelKey] = set()
        self.free_set: Set[VoxelKey] = set()
        self._dirty: Set[VoxelKey] = set()

        self.nx = max(1, int(math.ceil((bounds.x_max - bounds.x_min) / voxel_size_m)))
        self.ny = max(1, int(math.ceil((bounds.y_max - bounds.y_min) / voxel_size_m)))
        self.nz = max(1, int(math.ceil((bounds.z_max - 0.0) / voxel_size_m)))
        self.total_voxels = self.nx * self.ny * self.nz

    def world_to_key(self, p: Vec3) -> VoxelKey:
        ix = int(clamp(math.floor((p.x - self.bounds.x_min) / self.voxel_size_m), 0, self.nx - 1))
        iy = int(clamp(math.floor((p.y - self.bounds.y_min) / self.voxel_size_m), 0, self.ny - 1))
        iz = int(clamp(math.floor(p.z / self.voxel_size_m), 0, self.nz - 1))
        return (ix, iy, iz)

    def key_to_world(self, key: VoxelKey) -> Vec3:
        ix, iy, iz = key
        return Vec3(
            self.bounds.x_min + (ix + 0.5) * self.voxel_size_m,
            self.bounds.y_min + (iy + 0.5) * self.voxel_size_m,
            (iz + 0.5) * self.voxel_size_m,
        )

    def _update_voxel(self, key: VoxelKey, delta_lo: float, now_s: float) -> None:
        lo = clamp(self.log_odds.get(key, 0.0) + delta_lo, -4.5, 4.5)
        self.log_odds[key] = lo
        self.updated_at[key] = max(self.updated_at.get(key, -1.0), now_s)
        self._dirty.add(key)
        if lo >= self.occ_thresh:
            self.occupied_set.add(key)
            self.free_set.discard(key)
        elif lo <= self.free_thresh:
            self.free_set.add(key)
            self.occupied_set.discard(key)
        else:
            self.occupied_set.discard(key)
            self.free_set.discard(key)

    def update_raycast_scan(
        self,
        sensor_pos: Vec3,
        walls: Sequence[WallBox],
        cylinders: Sequence[CylinderObstacle] = (),
        windows: Sequence[NarrowWindow] = (),
        now_s: float = 0.0,
        max_range_m: float = 14.0,
        num_azimuth: int = 24,
        elevations_deg: Sequence[float] = (-18.0, 0.0, 18.0),
    ) -> int:
        """Cast 3D LiDAR/depth rays and update free + occupied voxels."""
        new_count = 0
        step_m = 0.65 * self.voxel_size_m
        self_key = self.world_to_key(sensor_pos)
        if self_key not in self.log_odds:
            new_count += 1
        self._update_voxel(self_key, -0.7, now_s)

        for elev in elevations_deg:
            el_r = math.radians(elev)
            ce, se = math.cos(el_r), math.sin(el_r)
            for k in range(num_azimuth):
                az = (2.0 * math.pi * k) / num_azimuth
                dir_v = Vec3(ce * math.cos(az), ce * math.sin(az), se)
                dist = step_m
                visited_keys: Set[VoxelKey] = set()
                while dist <= max_range_m:
                    pt = sensor_pos + dir_v * dist
                    if (
                        pt.x < self.bounds.x_min
                        or pt.x > self.bounds.x_max
                        or pt.y < self.bounds.y_min
                        or pt.y > self.bounds.y_max
                        or pt.z < 0.2
                        or pt.z > self.bounds.z_max
                    ):
                        break
                    vk = self.world_to_key(pt)
                    if point_in_static_obstacle(pt, walls, cylinders, windows):
                        if vk not in self.log_odds:
                            new_count += 1
                        self._update_voxel(vk, 1.1, now_s)
                        break
                    if vk not in visited_keys:
                        visited_keys.add(vk)
                        if vk not in self.log_odds:
                            new_count += 1
                        self._update_voxel(vk, -0.55, now_s)
                    dist += step_m
        return new_count

    def query_esdf(self, pos: Vec3, search_radius_m: float = 6.0) -> Tuple[float, Vec3]:
        """Compute local 3D ESDF distance and outward gradient from occupied voxels."""
        if not self.occupied_set:
            return (search_radius_m, Vec3(0.0, 0.0, 0.0))

        center_k = self.world_to_key(pos)
        rad_vox = max(1, int(math.ceil(search_radius_m / self.voxel_size_m)))
        best_dist_sq = search_radius_m * search_radius_m
        nearest_vec: Optional[Vec3] = None

        cx, cy, cz = center_k
        for dx in range(-rad_vox, rad_vox + 1):
            ix = cx + dx
            if ix < 0 or ix >= self.nx:
                continue
            for dy in range(-rad_vox, rad_vox + 1):
                iy = cy + dy
                if iy < 0 or iy >= self.ny:
                    continue
                for dz in range(-rad_vox, rad_vox + 1):
                    iz = cz + dz
                    if iz < 0 or iz >= self.nz:
                        continue
                    vk = (ix, iy, iz)
                    if vk not in self.occupied_set:
                        continue
                    vc = self.key_to_world(vk)
                    d_sq = (pos - vc).norm_sq()
                    if d_sq < best_dist_sq:
                        best_dist_sq = d_sq
                        nearest_vec = pos - vc

        if nearest_vec is None:
            return (search_radius_m, Vec3(0.0, 0.0, 0.0))

        dist = math.sqrt(best_dist_sq) - 0.5 * self.voxel_size_m
        grad = nearest_vec.normalized()
        return (dist, grad)

    def extract_frontiers(
        self,
        cluster_cell_size_m: float = 8.0,
        min_z_m: float = 2.0,
        max_z_m: float = 14.0,
    ) -> List[Frontier3D]:
        """Cluster 3D frontier voxels (known-free adjacent to unknown) into tasks."""
        frontier_voxels: List[Vec3] = []
        neighbor_offsets = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))

        for vk in self.free_set:
            ix, iy, iz = vk
            wp = self.key_to_world(vk)
            if wp.z < min_z_m or wp.z > max_z_m:
                continue
            for ox, oy, oz in neighbor_offsets:
                nk = (ix + ox, iy + oy, iz + oz)
                if not (0 <= nk[0] < self.nx and 0 <= nk[1] < self.ny and 0 <= nk[2] < self.nz):
                    continue
                if nk not in self.log_odds:
                    frontier_voxels.append(wp)
                    break

        if not frontier_voxels:
            return []

        buckets: Dict[Tuple[int, int, int], List[Vec3]] = {}
        for p in frontier_voxels:
            bk = (
                int(math.floor((p.x - self.bounds.x_min) / cluster_cell_size_m)),
                int(math.floor((p.y - self.bounds.y_min) / cluster_cell_size_m)),
                int(math.floor(p.z / max(4.0, cluster_cell_size_m))),
            )
            buckets.setdefault(bk, []).append(p)

        out: List[Frontier3D] = []
        for bk, pts in sorted(buckets.items()):
            n = len(pts)
            centroid = Vec3(
                sum(p.x for p in pts) / n,
                sum(p.y for p in pts) / n,
                clamp(sum(p.z for p in pts) / n, min_z_m + 1.0, max_z_m - 1.0),
            )
            out.append(
                Frontier3D(
                    frontier_id=f"f3d_{bk[0]}_{bk[1]}_{bk[2]}",
                    centroid=centroid,
                    unknown_neighbors=n,
                    priority=min(2.0, 0.7 + 0.05 * n),
                )
            )
        return out

    def pop_deltas(self, max_items: int = 120) -> List[Tuple[int, int, int, float, float]]:
        out: List[Tuple[int, int, int, float, float]] = []
        while self._dirty and len(out) < max_items:
            k = self._dirty.pop()
            out.append(
                (k[0], k[1], k[2], round(self.updated_at[k], 2), round(self.log_odds[k], 2))
            )
        return out

    def merge_deltas(self, deltas: Sequence[Tuple[int, int, int, float, float]]) -> int:
        """Idempotent CRDT voxel merge."""
        added = 0
        for ix, iy, iz, ts, lo in deltas:
            k = (int(ix), int(iy), int(iz))
            if ts > self.updated_at.get(k, -1.0):
                if k not in self.log_odds:
                    added += 1
                self.updated_at[k] = ts
                self.log_odds[k] = clamp(float(lo), -4.5, 4.5)
                if self.log_odds[k] >= self.occ_thresh:
                    self.occupied_set.add(k)
                    self.free_set.discard(k)
                elif self.log_odds[k] <= self.free_thresh:
                    self.free_set.add(k)
                    self.occupied_set.discard(k)
                else:
                    self.occupied_set.discard(k)
                    self.free_set.discard(k)
        return added

    def explored_pct(self) -> float:
        return 100.0 * (len(self.free_set) + len(self.occupied_set)) / max(1, self.total_voxels)
