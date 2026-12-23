"""Physics-based indoor/urban RF path-loss, wall attenuation, and jammer model."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from ..math3d import Vec3
from ..types import JammerZone, WallBox


@dataclass(frozen=True)
class LinkQuality:
    rssi_dbm: float
    distance_m: float
    wall_hits: int
    jammer_loss_db: float
    packet_loss_prob: float
    connected: bool


def segment_intersects_aabb(p0: Vec3, p1: Vec3, box: WallBox) -> bool:
    """Slab-method 3D line-segment vs axis-aligned bounding box intersection."""
    d = p1 - p0
    t_min = 0.0
    t_max = 1.0

    for origin, delta, bmin, bmax in (
        (p0.x, d.x, box.x_min, box.x_max),
        (p0.y, d.y, box.y_min, box.y_max),
        (p0.z, d.z, box.z_min, box.z_max),
    ):
        if abs(delta) < 1e-9:
            if origin < bmin or origin > bmax:
                return False
        else:
            inv_d = 1.0 / delta
            t1 = (bmin - origin) * inv_d
            t2 = (bmax - origin) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False
    return True


def _point_to_segment_dist(pt: Vec3, a: Vec3, b: Vec3) -> float:
    ab = b - a
    len_sq = ab.norm_sq()
    if len_sq < 1e-12:
        return pt.dist_to(a)
    t = max(0.0, min(1.0, (pt - a).dot(ab) / len_sq))
    proj = a + ab * t
    return pt.dist_to(proj)


class RfChannelModel:
    """Models 2.4 GHz tactical mesh RSSI through concrete walls & RF jammers."""

    def __init__(
        self,
        tx_power_dbm: float = 20.0,
        ref_loss_1m_db: float = 40.0,
        path_loss_exp: float = 2.2,
        sensitivity_dbm: float = -84.0,
    ) -> None:
        self.tx_power_dbm = tx_power_dbm
        self.ref_loss_1m_db = ref_loss_1m_db
        self.path_loss_exp = path_loss_exp
        self.sensitivity_dbm = sensitivity_dbm

    def evaluate_link(
        self,
        pos_a: Vec3,
        pos_b: Vec3,
        walls: Sequence[WallBox] = (),
        jammers: Sequence[JammerZone] = (),
    ) -> LinkQuality:
        dist = max(0.5, pos_a.dist_to(pos_b))
        fspl = self.ref_loss_1m_db + 10.0 * self.path_loss_exp * math.log10(dist)

        wall_hits = 0
        wall_loss = 0.0
        for w in walls:
            if segment_intersects_aabb(pos_a, pos_b, w):
                wall_hits += 1
                wall_loss += w.rf_attenuation_db

        jam_loss = 0.0
        for j in jammers:
            if not j.active:
                continue
            d_seg = _point_to_segment_dist(j.center, pos_a, pos_b)
            if d_seg < j.radius_m:
                jam_loss += j.jam_power_db * (1.0 - (d_seg / j.radius_m) ** 2)

        rssi = self.tx_power_dbm - fspl - wall_loss - jam_loss
        margin = rssi - self.sensitivity_dbm
        connected = margin >= 0.0

        # Smooth logistic PER curve around receiver sensitivity threshold
        if margin >= 10.0:
            per = 0.01
        elif margin <= -6.0:
            per = 1.0
        else:
            per = 1.0 / (1.0 + math.exp(0.65 * margin))

        return LinkQuality(
            rssi_dbm=round(rssi, 2),
            distance_m=round(dist, 2),
            wall_hits=wall_hits,
            jammer_loss_db=round(jam_loss, 2),
            packet_loss_prob=round(per, 4),
            connected=connected,
        )
