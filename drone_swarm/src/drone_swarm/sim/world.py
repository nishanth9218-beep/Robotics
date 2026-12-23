"""3D swarm arena, static obstacle towers, and evasive moving ground target."""

from __future__ import annotations

import math
import random
from typing import List, Optional, Tuple

from ..math3d import Vec3
from ..types import ArenaBounds, CylinderObstacle, TargetGroundTruth


class MovingTarget:
    """Ground UGV / convoy target executing an evasive figure-8 / patrol trajectory."""

    def __init__(
        self,
        amplitude_x: float = 28.0,
        amplitude_y: float = 20.0,
        omega_rad_s: float = 0.09,
    ) -> None:
        self.amplitude_x = amplitude_x
        self.amplitude_y = amplitude_y
        self.omega = omega_rad_s

    def state_at(self, t_s: float) -> TargetGroundTruth:
        w = self.omega
        x = self.amplitude_x * math.sin(w * t_s)
        y = self.amplitude_y * math.sin(2.0 * w * t_s)
        vx = self.amplitude_x * w * math.cos(w * t_s)
        vy = self.amplitude_y * 2.0 * w * math.cos(2.0 * w * t_s)
        return TargetGroundTruth(
            position=Vec3(x, y, 0.0),
            velocity=Vec3(vx, vy, 0.0),
            timestamp=t_s,
        )


class SwarmWorld:
    """Encapsulates arena geometry, obstacles, moving target, and sensor model."""

    def __init__(
        self,
        bounds: ArenaBounds = ArenaBounds(),
        obstacles: Optional[List[CylinderObstacle]] = None,
        target: Optional[MovingTarget] = None,
        target_sensor_range_m: float = 34.0,
        measurement_noise_std_m: float = 0.45,
        seed: int = 101,
    ) -> None:
        self.bounds = bounds
        self.obstacles = (
            obstacles
            if obstacles is not None
            else [
                CylinderObstacle("tower_nw", (-22.0, 20.0), radius_m=3.2, height_m=22.0),
                CylinderObstacle("tower_ne", (24.0, 18.0), radius_m=3.5, height_m=22.0),
                CylinderObstacle("tower_sw", (-20.0, -22.0), radius_m=3.0, height_m=22.0),
                CylinderObstacle("tower_se", (22.0, -20.0), radius_m=3.2, height_m=22.0),
            ]
        )
        self.target = target or MovingTarget()
        self.target_sensor_range_m = target_sensor_range_m
        self.measurement_noise_std_m = measurement_noise_std_m
        self._rng = random.Random(seed)

    def sense_target(self, drone_pos: Vec3, now_s: float) -> Optional[Vec3]:
        """Return noisy 2D/3D target detection if drone is within sensor range."""
        truth = self.target.state_at(now_s)
        if drone_pos.dist_xy(truth.position) > self.target_sensor_range_m:
            return None
        nx = self._rng.gauss(0.0, self.measurement_noise_std_m)
        ny = self._rng.gauss(0.0, self.measurement_noise_std_m)
        return Vec3(truth.position.x + nx, truth.position.y + ny, 0.0)

    def spawn_positions(self, num_drones: int, altitude_m: float = 10.0, stagger_m: float = 0.6) -> List[Vec3]:
        """Generate collision-free initial ring / launchpad spawn positions."""
        positions: List[Vec3] = []
        radius = 12.0 if num_drones <= 6 else 16.0
        for i in range(num_drones):
            theta = (2.0 * math.pi * i) / num_drones
            positions.append(
                Vec3(
                    radius * math.cos(theta),
                    radius * math.sin(theta),
                    altitude_m + i * stagger_m,
                )
            )
        return positions
