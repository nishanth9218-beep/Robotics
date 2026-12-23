"""Decentralized dynamic encirclement & pursuit of a moving target."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

from ..consensus.estimator_consensus import TargetEstimate
from ..consensus.task_consensus import SwarmTask
from ..math3d import Vec3


class TargetEncirclementPlanner:
    """Computes evenly spaced perimeter orbit slots around the CEKF target estimate.

    When a drone drops offline, `alive_ids` shrinks from M to M-1 and slots
    automatically re-space by 2*pi/(M-1) radians so surviving drones close
    the coverage gap around the moving target without central coordination.
    """

    def __init__(
        self,
        orbit_radius_m: float = 12.0,
        angular_speed_rad_s: float = 0.35,
        lookahead_s: float = 0.75,
    ) -> None:
        self.orbit_radius_m = orbit_radius_m
        self.angular_speed_rad_s = angular_speed_rad_s
        self.lookahead_s = lookahead_s

    def build_orbit_tasks(
        self,
        estimate: TargetEstimate,
        alive_ids: Sequence[int],
        cruise_z: float,
        now_s: float,
    ) -> List[SwarmTask]:
        count = max(1, len(alive_ids))
        pred_center = estimate.position + estimate.velocity * self.lookahead_s
        base_angle = self.angular_speed_rad_s * now_s

        tasks: List[SwarmTask] = []
        for k in range(count):
            theta = base_angle + (2.0 * math.pi * k) / count
            sx = pred_center.x + self.orbit_radius_m * math.cos(theta)
            sy = pred_center.y + self.orbit_radius_m * math.sin(theta)
            tasks.append(
                SwarmTask(
                    task_id=f"orbit_{count}_{k}",
                    position=Vec3(sx, sy, cruise_z),
                    priority=1.0,
                )
            )
        return tasks

    def compute_preferred_velocity(
        self,
        ego_pos: Vec3,
        assigned_task: Optional[SwarmTask],
        estimate: TargetEstimate,
        cruise_z: float,
        max_speed_mps: float = 6.5,
    ) -> Vec3:
        if assigned_task is None:
            target_pt = Vec3(estimate.position.x, estimate.position.y, cruise_z)
        else:
            target_pt = Vec3(assigned_task.position.x, assigned_task.position.y, cruise_z)

        err = target_pt - ego_pos
        # Feedforward target velocity + proportional pursuit
        vel_cmd = err * 1.4 + Vec3(estimate.velocity.x, estimate.velocity.y, 0.0)
        return vel_cmd.clamp_norm(max_speed_mps)
