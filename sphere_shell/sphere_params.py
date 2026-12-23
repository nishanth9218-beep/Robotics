"""Parametric sizing and bounding-box calculator for a 3D-printed interlocking sphere."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SphereSpec:
    outer_diameter_mm: float = 500.0
    wall_thickness_mm: float = 6.0
    printer_x_mm: float = 260.0
    printer_y_mm: float = 260.0
    printer_z_mm: float = 255.0
    cap_angle_deg: float = 28.0
    sectors_per_hemisphere: int = 8
    clearance_mm: float = 0.25

    @property
    def r_out(self) -> float:
        return self.outer_diameter_mm / 2.0

    @property
    def r_in(self) -> float:
        return self.r_out - self.wall_thickness_mm


def analyze_split(spec: SphereSpec) -> dict:
    tc = math.radians(spec.cap_angle_deg)
    dphi = 2.0 * math.pi / spec.sectors_per_hemisphere

    cap_diameter = 2.0 * spec.r_out * math.sin(tc)
    cap_shell_height = spec.r_out * (1.0 - math.cos(tc))
    cap_total_height = cap_shell_height + 10.0  # includes inner bayonet locking skirt

    r_min = spec.r_in * math.sin(tc) - 10.0  # includes inner bayonet lip
    sector_x = spec.r_out - r_min * math.cos(dphi / 2.0) + 4.0
    sector_y = 2.0 * spec.r_out * math.sin(dphi / 2.0) + 6.0
    sector_z = spec.r_out * math.cos(tc) + 6.0  # includes equatorial bayonet hook

    shell_vol_cm3 = (2.0 / 3.0) * math.pi * (spec.r_out**3 - spec.r_in**3) / 1000.0

    return {
        "parts_per_hemisphere_shell": 1 + spec.sectors_per_hemisphere,
        "parts_full_sphere_shell": 2 * (1 + spec.sectors_per_hemisphere),
        "dovetail_clips_per_hemisphere": spec.sectors_per_hemisphere,
        "dovetail_clips_full_sphere": 2 * spec.sectors_per_hemisphere,
        "locking_pins_full_sphere": 4,
        "cap_bbox_mm": (round(cap_diameter, 2), round(cap_diameter, 2), round(cap_total_height, 2)),
        "sector_bbox_mm": (round(sector_x, 2), round(sector_y, 2), round(sector_z, 2)),
        "hemisphere_shell_volume_cm3": round(shell_vol_cm3, 1),
        "full_sphere_shell_volume_cm3": round(2.0 * shell_vol_cm3, 1),
    }


if __name__ == "__main__":
    summary = analyze_split(SphereSpec())
    for k, v in summary.items():
        print(f"{k}: {v}")
