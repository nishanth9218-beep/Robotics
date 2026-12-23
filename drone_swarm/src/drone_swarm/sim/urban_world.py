"""GPS-denied 3D indoor/urban exploration arena with concrete walls, narrow windows, and RF jammers."""

from __future__ import annotations

import math
from typing import List, Optional

from ..math3d import Vec3
from ..types import ArenaBounds, JammerZone, NarrowWindow, WallBox


class UrbanIndoorWorld:
    """60m x 60m x 16m GPS-denied urban/indoor compound.

    Features:
    - Concrete interior & courtyard walls (12-15 dB RF attenuation) creating
      L-shaped corners where deep scouts lose line-of-sight unless a Relay
      drone holds the corner.
    - Narrow vertical windows (0.56 m wide < 0.76 m wingspan) requiring
      SE(3) dynamic knife-edge roll flight.
    - Toggleable RF jammer zone.
    """

    def __init__(self) -> None:
        self.bounds = ArenaBounds(
            x_min=-30.0,
            x_max=30.0,
            y_min=-30.0,
            y_max=30.0,
            z_min=1.5,
            z_max=16.0,
        )
        # Concrete walls dividing the compound into courtyard + West wing + North/East bunkers
        self.walls: List[WallBox] = [
            # West wing vertical divider with north/south passages
            WallBox("wall_west_lower", -10.5, -9.5, -28.0, -4.0, 0.0, 14.0, rf_attenuation_db=24.0),
            WallBox("wall_west_upper", -10.5, -9.5, 4.0, 22.0, 0.0, 14.0, rf_attenuation_db=24.0),
            # East bunker L-corner wall (forces corner relay when scouts enter NE room)
            WallBox("wall_east_vert", 9.5, 10.5, -2.0, 24.0, 0.0, 14.0, rf_attenuation_db=26.0),
            WallBox("wall_east_horiz", 10.5, 26.0, 7.5, 8.5, 0.0, 14.0, rf_attenuation_db=26.0),
            # South corridor baffle
            WallBox("wall_south_baffle", -4.0, 18.0, -14.5, -13.5, 0.0, 14.0, rf_attenuation_db=22.0),
        ]
        # Narrow windows (< 0.76 m drone wingspan) embedded in walls / portals
        self.windows: List[NarrowWindow] = [
            NarrowWindow(
                window_id="win_west_portal",
                center=Vec3(-10.0, 0.0, 6.0),
                normal_xy=(-1.0, 0.0),
                width_m=0.56,
                height_m=1.50,
            ),
            NarrowWindow(
                window_id="win_east_slit",
                center=Vec3(18.0, 8.0, 6.5),
                normal_xy=(0.0, 1.0),
                width_m=0.56,
                height_m=1.50,
            ),
        ]
        self.jammers: List[JammerZone] = [
            JammerZone(
                jammer_id="jammer_ne",
                center=Vec3(18.0, -10.0, 6.0),
                radius_m=15.0,
                jam_power_db=28.0,
                active=False,
            )
        ]

    def spawn_positions(self, num_drones: int, base_z: float = 5.5) -> List[Vec3]:
        """Spawn drones in central staging courtyard (all GPS-denied VIO)."""
        spawns: List[Vec3] = []
        r = 5.5
        for i in range(num_drones):
            ang = (2.0 * math.pi * i) / num_drones
            spawns.append(Vec3(r * math.cos(ang), r * math.sin(ang), base_z + 0.4 * (i % 3)))
        return spawns
