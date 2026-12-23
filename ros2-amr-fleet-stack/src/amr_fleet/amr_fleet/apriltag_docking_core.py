"""Closed-loop SE(2) AprilTag visual servoing controller for < 5 mm dock alignment."""

from __future__ import annotations

from dataclasses import dataclass
import math


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class DockingStepResult:
    vx: float
    wz: float
    docked: bool
    range_err_m: float
    lateral_err_m: float
    yaw_err_rad: float


class AprilTagDockingController:
    """Two-stage non-holonomic visual servoing controller (< 5 mm dock alignment)."""

    def __init__(
        self,
        target_standoff_m: float = 0.25,
        pos_tolerance_m: float = 0.004,  # 4 mm (< 5 mm spec)
        yaw_tolerance_rad: float = 0.02,
        kp_x: float = 0.85,
        kp_w: float = 2.6,
        max_vx: float = 0.22,
        max_wz: float = 0.85,
    ) -> None:
        self.target_standoff_m = target_standoff_m
        self.pos_tolerance_m = pos_tolerance_m
        self.yaw_tolerance_rad = yaw_tolerance_rad
        self.kp_x = kp_x
        self.kp_w = kp_w
        self.max_vx = max_vx
        self.max_wz = max_wz

    def compute_velocity(
        self,
        tag_x_m: float,
        tag_y_m: float,
        tag_yaw_rad: float,
    ) -> DockingStepResult:
        """Compute (vx, wz) from AprilTag pose in base_footprint frame (+X forward, +Y left)."""
        yaw_err = _wrap(tag_yaw_rad)
        c = math.cos(yaw_err)
        s = math.sin(yaw_err)

        # Target standoff point in robot frame: target_standoff_m in front of tag normal
        goal_x = tag_x_m - self.target_standoff_m * c
        goal_y = tag_y_m - self.target_standoff_m * s

        # Robot lateral offset from the tag's normal centerline
        lat_centerline_err = -tag_x_m * s + tag_y_m * c
        range_err = tag_x_m - self.target_standoff_m

        if (
            abs(range_err) <= self.pos_tolerance_m
            and abs(tag_y_m) <= self.pos_tolerance_m
            and abs(yaw_err) <= self.yaw_tolerance_rad
        ):
            return DockingStepResult(0.0, 0.0, True, range_err, tag_y_m, yaw_err)

        # If already near standoff with residual lateral offset, back up slightly onto centerline
        if goal_x < 0.02 and abs(lat_centerline_err) > self.pos_tolerance_m:
            vx = -0.08
            wz = max(-self.max_wz, min(self.max_wz, -2.5 * lat_centerline_err))
            return DockingStepResult(vx, wz, False, range_err, tag_y_m, yaw_err)

        # Final in-place yaw alignment once (goal_x, goal_y) is within 4 mm
        if math.hypot(goal_x, goal_y) <= self.pos_tolerance_m:
            wz = max(-self.max_wz, min(self.max_wz, 2.0 * yaw_err))
            return DockingStepResult(0.0, wz, False, range_err, tag_y_m, yaw_err)

        # Carrot point blends standoff target with centerline alignment so rover enters straight
        carrot_dist = max(0.08, min(0.35, 0.5 * goal_x))
        carrot_x = tag_x_m - (self.target_standoff_m + carrot_dist) * c
        carrot_y = tag_y_m - (self.target_standoff_m + carrot_dist) * s
        if carrot_x < 0.04:
            carrot_x, carrot_y = goal_x, goal_y

        heading_err = math.atan2(carrot_y, max(0.04, carrot_x))
        dist_goal = math.hypot(goal_x, goal_y)
        vx = min(self.max_vx, max(0.02, self.kp_x * dist_goal * max(0.15, math.cos(heading_err))))
        wz = max(-self.max_wz, min(self.max_wz, self.kp_w * heading_err))

        return DockingStepResult(
            vx=vx,
            wz=wz,
            docked=False,
            range_err_m=range_err,
            lateral_err_m=tag_y_m,
            yaw_err_rad=yaw_err,
        )
