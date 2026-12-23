"""Communication-aware relay placement & corner-hopping path planner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ..comms.rf_propagation import RfChannelModel
from ..mapping.voxel_3d import VoxelMap3D, point_in_static_obstacle
from ..math3d import Vec3
from ..types import ArenaBounds, JammerZone, WallBox


@dataclass(frozen=True)
class RelayAssignment:
    relay_drone_id: int
    scout_drone_id: int
    relay_waypoint: Vec3
    min_chain_rssi_dbm: float


class CommunicationAwarePlanner:
    """Monitors wall-attenuated RSSI and places corner Relay drones automatically.

    When a deep scout drone turns around a concrete wall corner or enters an
    attenuated corridor so its direct RSSI to the rest of the swarm drops below
    `relay_trigger_dbm`, an available peer switches to `RELAY` and moves to the
    3D corner waypoint maximizing the bottleneck RSSI:
        min(RSSI(relay, scout), max_{b in backbone} RSSI(relay, b)).
    """

    def __init__(
        self,
        rf_model: Optional[RfChannelModel] = None,
        relay_trigger_dbm: float = -73.0,
    ) -> None:
        self.rf_model = rf_model or RfChannelModel()
        self.relay_trigger_dbm = relay_trigger_dbm

    def find_endangered_scout(
        self,
        positions: Dict[int, Vec3],
        walls: Sequence[WallBox],
        jammers: Sequence[JammerZone] = (),
    ) -> Optional[Tuple[int, float]]:
        """Return (drone_id, best_rssi_dbm) for the weakest-connected scout if < trigger."""
        ids = sorted(positions.keys())
        if len(ids) < 3:
            return None
        weakest_id: Optional[int] = None
        weakest_best_rssi = 1e9
        for did in ids:
            best_peer_rssi = -150.0
            for pid in ids:
                if pid == did:
                    continue
                lq = self.rf_model.evaluate_link(positions[did], positions[pid], walls, jammers)
                if lq.rssi_dbm > best_peer_rssi:
                    best_peer_rssi = lq.rssi_dbm
            if best_peer_rssi < self.relay_trigger_dbm and best_peer_rssi < weakest_best_rssi:
                weakest_best_rssi = best_peer_rssi
                weakest_id = did
        if weakest_id is None:
            return None
        return (weakest_id, weakest_best_rssi)

    def compute_optimal_relay_waypoint(
        self,
        scout_pos: Vec3,
        backbone_positions: Sequence[Vec3],
        walls: Sequence[WallBox],
        bounds: ArenaBounds,
        jammers: Sequence[JammerZone] = (),
        voxel_map: Optional[VoxelMap3D] = None,
        altitude_z: float = 7.0,
    ) -> Tuple[Vec3, float]:
        """Search free 3D corner candidates for the maximum bottleneck RSSI relay pose."""
        if not backbone_positions:
            return (scout_pos, -120.0)

        # Anchor candidate search around midpoint, bounding wall corners, and line-of-sight offsets
        nearest_bb = min(backbone_positions, key=lambda p: p.dist_to(scout_pos))
        mid = (scout_pos + nearest_bb) * 0.5
        candidates: List[Vec3] = [Vec3(mid.x, mid.y, altitude_z)]

        # Add building-corner candidates (just outside every wall corner)
        margin = 2.4
        for w in walls:
            for cx in (w.x_min - margin, w.x_max + margin):
                for cy in (w.y_min - margin, w.y_max + margin):
                    if bounds.x_min + 1.5 <= cx <= bounds.x_max - 1.5 and bounds.y_min + 1.5 <= cy <= bounds.y_max - 1.5:
                        candidates.append(Vec3(cx, cy, altitude_z))

        # Local grid refinement around midpoint
        for dx in (-8.0, -4.0, 0.0, 4.0, 8.0):
            for dy in (-8.0, -4.0, 0.0, 4.0, 8.0):
                px = max(bounds.x_min + 2.0, min(bounds.x_max - 2.0, mid.x + dx))
                py = max(bounds.y_min + 2.0, min(bounds.y_max - 2.0, mid.y + dy))
                candidates.append(Vec3(px, py, altitude_z))

        best_pt = Vec3(mid.x, mid.y, altitude_z)
        best_score = -1e9
        for cand in candidates:
            if point_in_static_obstacle(cand, walls):
                continue
            if voxel_map is not None:
                esdf_d, _ = voxel_map.query_esdf(cand, search_radius_m=3.0)
                if esdf_d < 1.0:
                    continue
            lq_scout = self.rf_model.evaluate_link(cand, scout_pos, walls, jammers)
            best_bb_rssi = max(
                self.rf_model.evaluate_link(cand, bb, walls, jammers).rssi_dbm
                for bb in backbone_positions
            )
            bottleneck = min(lq_scout.rssi_dbm, best_bb_rssi)
            if bottleneck > best_score:
                best_score = bottleneck
                best_pt = cand

        return (best_pt, round(best_score, 2))
