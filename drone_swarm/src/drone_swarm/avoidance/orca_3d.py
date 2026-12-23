"""3D Optimal Reciprocal Collision Avoidance (ORCA / Velocity Obstacles).

Implements the 3D RVO2/ORCA algorithm (van den Berg et al.):
- Pairwise 3D truncated Velocity Obstacle half-plane construction
- Cooperative reciprocal (alpha = 0.5) avoidance for healthy peer drones
- Non-cooperative (alpha = 1.0) avoidance for offline/emergency-landing drones
  and static cylindrical obstacles
- Exact incremental 3D linear programming (LP1 -> LP2 -> LP3) with minimum
  penetration slack fallback (LP4) for dense multi-agent intersections.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple

from ..math3d import Vec3, clamp
from ..types import CylinderObstacle

_EPS = 1e-6


@dataclass(frozen=True)
class OrcaPlane:
    """3D half-space constraint: (v - point) . normal >= 0."""

    point: Vec3
    normal: Vec3


@dataclass(frozen=True)
class NeighborAgent:
    """Neighbor kinematic state for ORCA constraint generation."""

    drone_id: int
    position: Vec3
    velocity: Vec3
    radius_m: float
    cooperative: bool = True


def _any_perp_unit(v: Vec3) -> Vec3:
    """Return a deterministic unit vector perpendicular to v."""
    ref = Vec3(0.0, 0.0, 1.0) if abs(v.z) < 0.9 else Vec3(1.0, 0.0, 0.0)
    c = v.cross(ref)
    if c.norm_sq() < 1e-12:
        c = v.cross(Vec3(0.0, 1.0, 0.0))
    return c.normalized()


def _linear_program_1(
    planes: Sequence[OrcaPlane],
    plane_no: int,
    line_point: Vec3,
    line_dir: Vec3,
    radius: float,
    opt_vel: Vec3,
    direction_opt: bool,
) -> Tuple[bool, Vec3]:
    """Optimize along a 3D line inside sphere(0, radius) and planes[:plane_no]."""
    dot_p = line_point.dot(line_dir)
    disc = dot_p * dot_p + radius * radius - line_point.norm_sq()
    if disc < 0.0:
        return False, Vec3()
    sqrt_disc = math.sqrt(disc)
    t_left = -dot_p - sqrt_disc
    t_right = -dot_p + sqrt_disc

    for i in range(plane_no):
        p = planes[i]
        denom = line_dir.dot(p.normal)
        num = (p.point - line_point).dot(p.normal)
        if abs(denom) <= _EPS:
            if num > 0.0:
                return False, Vec3()
            continue
        t = num / denom
        if denom >= 0.0:
            t_left = max(t_left, t)
        else:
            t_right = min(t_right, t)
        if t_left > t_right + 1e-9:
            return False, Vec3()

    if direction_opt:
        t = t_right if opt_vel.dot(line_dir) > 0.0 else t_left
    else:
        t = line_dir.dot(opt_vel - line_point)
        t = clamp(t, t_left, t_right)

    return True, line_point + line_dir * t


def _linear_program_2(
    planes: Sequence[OrcaPlane],
    plane_no: int,
    radius: float,
    opt_vel: Vec3,
    direction_opt: bool,
) -> Tuple[bool, Vec3]:
    """Optimize inside the 2D plane of planes[plane_no] subject to planes[:plane_no]."""
    cur = planes[plane_no]
    dist_origin = cur.point.dot(cur.normal)
    if abs(dist_origin) > radius:
        return False, Vec3()

    plane_radius_sq = max(0.0, radius * radius - dist_origin * dist_origin)
    plane_center = cur.normal * dist_origin

    if direction_opt:
        proj_dir = opt_vel - cur.normal * opt_vel.dot(cur.normal)
        if proj_dir.norm_sq() <= _EPS:
            result = plane_center
        else:
            result = plane_center + proj_dir.normalized() * math.sqrt(plane_radius_sq)
    else:
        t = (cur.point - opt_vel).dot(cur.normal)
        result = opt_vel + cur.normal * t
        if result.norm_sq() > radius * radius:
            in_plane = result - plane_center
            if in_plane.norm_sq() > _EPS:
                result = plane_center + in_plane.normalized() * math.sqrt(plane_radius_sq)
            else:
                result = plane_center

    for i in range(plane_no):
        pi = planes[i]
        if pi.normal.dot(pi.point - result) <= 1e-9:
            continue
        cross = cur.normal.cross(pi.normal)
        if cross.norm_sq() <= _EPS:
            return False, result
        line_dir = cross.normalized()
        line_normal = line_dir.cross(cur.normal)
        denom = pi.normal.dot(line_normal)
        if abs(denom) <= _EPS:
            return False, result
        t = (pi.point - cur.point).dot(pi.normal) / denom
        line_point = cur.point + line_normal * t
        ok, new_res = _linear_program_1(
            planes, i, line_point, line_dir, radius, opt_vel, direction_opt
        )
        if not ok:
            return False, result
        result = new_res

    return True, result


def _linear_program_3(
    planes: Sequence[OrcaPlane],
    radius: float,
    opt_vel: Vec3,
    direction_opt: bool = False,
) -> Tuple[int, Vec3]:
    """Incremental 3D half-space projection within sphere(0, radius)."""
    if direction_opt:
        result = opt_vel.normalized() * radius
    elif opt_vel.norm_sq() > radius * radius:
        result = opt_vel.normalized() * radius
    else:
        result = opt_vel

    for i, p in enumerate(planes):
        if p.normal.dot(p.point - result) > 1e-9:
            temp = result
            ok, new_res = _linear_program_2(planes, i, radius, opt_vel, direction_opt)
            if not ok:
                return i, temp
            result = new_res

    return len(planes), result


def _linear_program_4(
    planes: Sequence[OrcaPlane],
    begin_plane: int,
    radius: float,
    result: Vec3,
) -> Vec3:
    """Fallback when 3D constraints are infeasible: minimize maximum constraint violation."""
    distance = 0.0
    for i in range(begin_plane, len(planes)):
        p = planes[i]
        violation = p.normal.dot(p.point - result)
        if violation <= distance:
            continue

        proj_planes: List[OrcaPlane] = []
        for j in range(i):
            pj = planes[j]
            cross = p.normal.cross(pj.normal)
            if cross.norm_sq() <= _EPS:
                if p.normal.dot(pj.normal) > 0.0:
                    continue
                point = 0.5 * (p.point + pj.point)
            else:
                line_normal = p.normal.cross(cross)
                denom = pj.normal.dot(line_normal)
                if abs(denom) <= _EPS:
                    continue
                point = p.point + line_normal * ((pj.point - p.point).dot(pj.normal) / denom)
            proj_normal = (pj.normal - p.normal).normalized()
            if proj_normal.norm_sq() > _EPS:
                proj_planes.append(OrcaPlane(point=point, normal=proj_normal))

        temp = result
        _, new_res = _linear_program_3(proj_planes, radius, p.normal, direction_opt=True)
        # Keep previous solution if fallback failed to improve
        if p.normal.dot(p.point - new_res) <= p.normal.dot(p.point - temp):
            result = new_res
        distance = p.normal.dot(p.point - result)
    return result


class Orca3DSolver:
    """Computes collision-free 3D velocity commands for a quadcopter."""

    def __init__(
        self,
        safety_radius_m: float = 2.2,
        time_horizon_s: float = 3.5,
        obstacle_horizon_s: float = 2.5,
        max_speed_mps: float = 6.5,
        max_vertical_speed_mps: float = 2.5,
        sense_range_m: float = 25.0,
    ) -> None:
        self.safety_radius_m = safety_radius_m
        self.time_horizon_s = time_horizon_s
        self.obstacle_horizon_s = obstacle_horizon_s
        self.max_speed_mps = max_speed_mps
        self.max_vertical_speed_mps = max_vertical_speed_mps
        self.sense_range_m = sense_range_m

    def compute_neighbor_plane(
        self,
        ego_pos: Vec3,
        ego_vel: Vec3,
        ego_radius: float,
        neighbor: NeighborAgent,
        dt: float = 0.05,
    ) -> OrcaPlane:
        """Construct the 3D ORCA half-plane for one neighbor drone."""
        rel_pos = neighbor.position - ego_pos
        rel_vel = ego_vel - neighbor.velocity
        dist_sq = rel_pos.norm_sq()
        combined_radius = max(self.safety_radius_m, ego_radius + neighbor.radius_m)
        combined_radius_sq = combined_radius * combined_radius
        inv_tau = 1.0 / max(self.time_horizon_s, 0.1)

        if dist_sq > combined_radius_sq:
            # No current collision: project onto truncated 3D VO cone
            w = rel_vel - rel_pos * inv_tau
            w_len_sq = w.norm_sq()
            dot_wp = w.dot(rel_pos)

            if dot_wp < 0.0 and dot_wp * dot_wp > combined_radius_sq * w_len_sq:
                # Closest to cutoff sphere
                w_len = math.sqrt(w_len_sq)
                unit_w = w / w_len if w_len > _EPS else (-rel_pos).normalized()
                normal = unit_w
                u = unit_w * (combined_radius * inv_tau - w_len)
            else:
                # Closest to lateral cone surface
                dist = math.sqrt(dist_sq)
                p_hat = rel_pos / dist
                sin_theta = clamp(combined_radius / dist, 0.0, 0.9999)
                cos_theta = math.sqrt(max(0.0, 1.0 - sin_theta * sin_theta))

                v_par = rel_vel.dot(p_hat)
                v_perp_vec = rel_vel - p_hat * v_par
                v_perp_norm = v_perp_vec.norm()
                e_perp = (
                    v_perp_vec / v_perp_norm
                    if v_perp_norm > _EPS
                    else _any_perp_unit(p_hat)
                )
                normal = (e_perp * cos_theta - p_hat * sin_theta).normalized()
                signed_dist = rel_vel.dot(normal)
                u = normal * (-signed_dist)
        else:
            # Already within safety sphere: strong separation recovery
            inv_dt = 1.0 / max(dt, 0.25)
            w = rel_vel - rel_pos * inv_dt
            w_len = w.norm()
            unit_w = w / w_len if w_len > _EPS else (-rel_pos).normalized()
            if unit_w.norm_sq() < _EPS:
                unit_w = Vec3(0.0, 0.0, 1.0)
            normal = unit_w
            u = unit_w * (combined_radius * inv_dt - w_len)

        # Responsibility factor: 0.5 if neighbor is healthy & cooperative, 1.0 if offline/emergency
        alpha = 0.5 if neighbor.cooperative else 1.0
        point = ego_vel + u * alpha
        return OrcaPlane(point=point, normal=normal)

    def compute_obstacle_plane(
        self,
        ego_pos: Vec3,
        ego_vel: Vec3,
        ego_radius: float,
        obs: CylinderObstacle,
        dt: float = 0.05,
    ) -> Optional[OrcaPlane]:
        """Construct non-cooperative 2D-extruded VO plane for a cylindrical obstacle."""
        if ego_pos.z > obs.height_m + 1.5:
            return None
        obs_pos_xy = Vec3(obs.center_xy[0], obs.center_xy[1], ego_pos.z)
        dist_xy = ego_pos.dist_xy(obs_pos_xy)
        eff_radius = obs.radius_m + ego_radius + 0.6
        if dist_xy > self.sense_range_m + obs.radius_m:
            return None

        # Non-cooperative static obstacle in XY plane
        saved_horizon = self.time_horizon_s
        self.time_horizon_s = self.obstacle_horizon_s
        plane = self.compute_neighbor_plane(
            ego_pos=ego_pos,
            ego_vel=Vec3(ego_vel.x, ego_vel.y, 0.0),
            ego_radius=ego_radius + 0.6,
            neighbor=NeighborAgent(
                drone_id=-1,
                position=obs_pos_xy,
                velocity=Vec3(),
                radius_m=obs.radius_m,
                cooperative=False,
            ),
            dt=dt,
        )
        self.time_horizon_s = saved_horizon
        # Flatten obstacle normal strictly in XY so drones steer laterally without diving
        flat_n = Vec3(plane.normal.x, plane.normal.y, 0.0).normalized()
        if flat_n.norm_sq() < _EPS:
            flat_n = Vec3(ego_pos.x - obs.center_xy[0], ego_pos.y - obs.center_xy[1], 0.0).normalized()
        return OrcaPlane(point=Vec3(plane.point.x, plane.point.y, 0.0), normal=flat_n)

    def compute_safe_velocity(
        self,
        ego_pos: Vec3,
        ego_vel: Vec3,
        preferred_vel: Vec3,
        neighbors: Sequence[NeighborAgent],
        obstacles: Sequence[CylinderObstacle] = (),
        ego_radius: float = 0.65,
        z_bounds: Tuple[float, float] = (3.0, 25.0),
        dt: float = 0.05,
    ) -> Vec3:
        """Solve 3D ORCA constraints to find the closest collision-free velocity to preferred_vel."""
        planes: List[OrcaPlane] = []

        # Static obstacle constraints first (non-negotiable)
        for obs in obstacles:
            op = self.compute_obstacle_plane(ego_pos, ego_vel, ego_radius, obs, dt=dt)
            if op is not None:
                planes.append(op)

        num_static = len(planes)

        # Neighbor drone constraints sorted nearest-first for priority
        nearby = [
            n for n in neighbors if ego_pos.dist_to(n.position) <= self.sense_range_m
        ]
        nearby.sort(key=lambda n: ego_pos.dist_to(n.position))
        for n in nearby:
            planes.append(self.compute_neighbor_plane(ego_pos, ego_vel, ego_radius, n, dt=dt))

        # Altitude floor/ceiling soft-hard planes
        z_lo, z_hi = z_bounds
        if ego_pos.z < z_lo + 0.8:
            planes.append(OrcaPlane(point=Vec3(0.0, 0.0, max(0.0, (z_lo - ego_pos.z) * 1.5)), normal=Vec3(0.0, 0.0, 1.0)))
        if ego_pos.z > z_hi - 0.8:
            planes.append(OrcaPlane(point=Vec3(0.0, 0.0, min(0.0, (z_hi - ego_pos.z) * 1.5)), normal=Vec3(0.0, 0.0, -1.0)))

        clamped_pref = preferred_vel.clamp_norm(self.max_speed_mps)
        clamped_pref = Vec3(
            clamped_pref.x,
            clamped_pref.y,
            clamp(clamped_pref.z, -self.max_vertical_speed_mps, self.max_vertical_speed_mps),
        )

        fail_idx, vel = _linear_program_3(planes, self.max_speed_mps, clamped_pref, direction_opt=False)
        if fail_idx < len(planes):
            vel = _linear_program_4(planes, max(num_static, fail_idx), self.max_speed_mps, vel)

        # If symmetric congestion stalls progress (<55% of preferred speed), yield right 90 deg
        pref_xy = math.hypot(clamped_pref.x, clamped_pref.y)
        if nearby and pref_xy > 0.6 and math.hypot(vel.x, vel.y) < 0.55 * pref_xy:
            alt_pref = Vec3(clamped_pref.y, -clamped_pref.x, clamped_pref.z).clamp_norm(
                self.max_speed_mps
            )
            fail_idx2, vel2 = _linear_program_3(planes, self.max_speed_mps, alt_pref, direction_opt=False)
            if fail_idx2 < len(planes):
                vel2 = _linear_program_4(planes, max(num_static, fail_idx2), self.max_speed_mps, vel2)
            if vel2.norm_sq() > vel.norm_sq():
                vel = vel2

        return Vec3(
            vel.x,
            vel.y,
            clamp(vel.z, -self.max_vertical_speed_mps, self.max_vertical_speed_mps),
        ).clamp_norm(self.max_speed_mps)
