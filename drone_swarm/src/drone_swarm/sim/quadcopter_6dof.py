"""Cascaded 6-DOF quadcopter flight dynamics matching PX4 Offboard response."""

from __future__ import annotations

import math

from ..math3d import Vec3, clamp, wrap_angle
from ..types import ArenaBounds, DroneHealth, DroneTelemetry


class Quadcopter6DOF:
    """Simulates a PX4 x500-class quadcopter with velocity-attitude inner loop.

    Features finite thrust-to-weight saturation, tilt angle limits, aerodynamic
    drag, wind disturbance, battery discharge, and realistic fault modes
    (OFFLINE free-fall/power-cut or MOTOR_DEGRADED controlled emergency landing).
    """

    def __init__(
        self,
        drone_id: int,
        initial_pos: Vec3,
        mass_kg: float = 1.8,
        max_accel_xy: float = 8.0,
        max_accel_z: float = 5.5,
        tau_vel_s: float = 0.22,
        drag_coeff: float = 0.18,
    ) -> None:
        self.drone_id = drone_id
        self.position = initial_pos
        self.velocity = Vec3()
        self.roll_rad = 0.0
        self.pitch_rad = 0.0
        self.yaw_rad = 0.0
        self.battery_pct = 100.0
        self.health = DroneHealth.ALIVE

        self.mass_kg = mass_kg
        self.max_accel_xy = max_accel_xy
        self.max_accel_z = max_accel_z
        self.tau_vel_s = tau_vel_s
        self.drag_coeff = drag_coeff
        self._seq = 0

    def step(
        self,
        vel_cmd: Vec3,
        dt: float,
        bounds: ArenaBounds,
        wind: Vec3 = Vec3(),
    ) -> None:
        if self.health == DroneHealth.OFFLINE:
            # Power cut / dead link: ballistic drop to ground, zero control authority
            if self.position.z > 0.0:
                vz = max(-12.0, self.velocity.z - 9.81 * dt)
                vx = self.velocity.x * math.exp(-0.8 * dt)
                vy = self.velocity.y * math.exp(-0.8 * dt)
                self.velocity = Vec3(vx, vy, vz)
                next_z = max(0.0, self.position.z + self.velocity.z * dt)
                self.position = Vec3(
                    clamp(self.position.x + self.velocity.x * dt, bounds.x_min, bounds.x_max),
                    clamp(self.position.y + self.velocity.y * dt, bounds.y_min, bounds.y_max),
                    next_z,
                )
                if next_z <= 0.0:
                    self.velocity = Vec3()
            return

        if self.health == DroneHealth.EMERGENCY_LAND:
            # Controlled vertical descent (50% motor authority)
            target_v = Vec3(0.0, 0.0, -1.5)
        else:
            target_v = vel_cmd

        # Cascaded velocity controller -> desired acceleration -> tilt-limited thrust
        ax = (target_v.x - self.velocity.x) / self.tau_vel_s - self.drag_coeff * (
            self.velocity.x - wind.x
        )
        ay = (target_v.y - self.velocity.y) / self.tau_vel_s - self.drag_coeff * (
            self.velocity.y - wind.y
        )
        az = (target_v.z - self.velocity.z) / self.tau_vel_s - self.drag_coeff * (
            self.velocity.z - wind.z
        )

        # Clamp horizontal acceleration (max ~39 deg tilt)
        a_xy = math.hypot(ax, ay)
        if a_xy > self.max_accel_xy:
            scale = self.max_accel_xy / a_xy
            ax *= scale
            ay *= scale
        az = clamp(az, -self.max_accel_z, self.max_accel_z)

        # Semi-implicit Euler integration
        self.velocity = Vec3(
            self.velocity.x + ax * dt,
            self.velocity.y + ay * dt,
            self.velocity.z + az * dt,
        )
        new_z = self.position.z + self.velocity.z * dt
        if self.health != DroneHealth.EMERGENCY_LAND:
            new_z = clamp(new_z, 0.2, bounds.z_max)
        else:
            new_z = max(0.0, new_z)
            if new_z <= 0.0:
                self.velocity = Vec3()

        self.position = Vec3(
            clamp(self.position.x + self.velocity.x * dt, bounds.x_min, bounds.x_max),
            clamp(self.position.y + self.velocity.y * dt, bounds.y_min, bounds.y_max),
            new_z,
        )

        # Attitude visualization derived from specific force
        g = 9.81
        self.pitch_rad = clamp(ax / g, -0.65, 0.65)
        self.roll_rad = clamp(-ay / g, -0.65, 0.65)
        speed_xy = math.hypot(self.velocity.x, self.velocity.y)
        if speed_xy > 0.35:
            desired_yaw = math.atan2(self.velocity.y, self.velocity.x)
            err = wrap_angle(desired_yaw - self.yaw_rad)
            self.yaw_rad = wrap_angle(self.yaw_rad + clamp(err, -2.5 * dt, 2.5 * dt))

        # Battery discharge (~0.08% per sec hover + dynamic flight draw)
        power_factor = 1.0 + 0.04 * self.velocity.norm_sq()
        self.battery_pct = max(0.0, self.battery_pct - 0.08 * power_factor * dt)

    def telemetry(self, now_s: float) -> DroneTelemetry:
        self._seq += 1
        return DroneTelemetry(
            drone_id=self.drone_id,
            position=self.position,
            velocity=self.velocity,
            yaw_rad=self.yaw_rad,
            battery_pct=self.battery_pct,
            armed=self.health != DroneHealth.OFFLINE,
            offboard=self.health == DroneHealth.ALIVE,
            health=self.health,
            timestamp=now_s,
            seq=self._seq,
        )
