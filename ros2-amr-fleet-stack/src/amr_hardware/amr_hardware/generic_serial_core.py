"""Hardware-agnostic serial protocol & differential-drive kinematics for any MCU.

Allows any low-cost microcontroller (Arduino, RP2040/Pico, ESP32, STM32) to talk
to ROS 2 over USB-UART without requiring micro-ROS firmware:
  Host -> MCU:  VEL <wl_rad_s> <wr_rad_s>\n
  MCU  -> Host: ENC <left_ticks> <right_ticks> <ax> <ay> <az> <gx> <gy> <gz>\n
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple


@dataclass(frozen=True)
class McuTelemetry:
    left_ticks: int
    right_ticks: int
    ax: float = 0.0
    ay: float = 0.0
    az: float = 9.81
    gx: float = 0.0
    gy: float = 0.0
    gz: float = 0.0


def twist_to_wheel_speeds(
    vx: float,
    wz: float,
    wheel_radius: float = 0.08,
    wheel_separation: float = 0.36,
    max_wheel_rad_s: float = 18.0,
) -> Tuple[float, float]:
    """Convert planar (vx, wz) to clamped (wl, wr) wheel angular speeds in rad/s."""
    wl = (vx - 0.5 * wz * wheel_separation) / wheel_radius
    wr = (vx + 0.5 * wz * wheel_separation) / wheel_radius
    wl = max(-max_wheel_rad_s, min(max_wheel_rad_s, wl))
    wr = max(-max_wheel_rad_s, min(max_wheel_rad_s, wr))
    return wl, wr


def format_vel_command(wl_rad_s: float, wr_rad_s: float) -> str:
    return f"VEL {wl_rad_s:.4f} {wr_rad_s:.4f}\n"


def parse_mcu_line(line: str) -> Optional[McuTelemetry]:
    """Parse 'ENC <l> <r> [ax ay az gx gy gz]' telemetry line from MCU."""
    parts = line.strip().split()
    if not parts or parts[0] != "ENC" or len(parts) not in (3, 9):
        return None
    try:
        l_ticks = int(parts[1])
        r_ticks = int(parts[2])
        if len(parts) == 9:
            ax, ay, az, gx, gy, gz = (float(x) for x in parts[3:])
            return McuTelemetry(l_ticks, r_ticks, ax, ay, az, gx, gy, gz)
        return McuTelemetry(l_ticks, r_ticks)
    except ValueError:
        return None


class DiffDriveOdometryIntegrator:
    """Integrates wheel encoder ticks into planar pose and twist."""

    def __init__(
        self,
        wheel_radius: float = 0.08,
        wheel_separation: float = 0.36,
        ticks_per_rev: float = 2048.0,
    ) -> None:
        self.wheel_radius = wheel_radius
        self.wheel_separation = wheel_separation
        self.rad_per_tick = (2.0 * math.pi) / ticks_per_rev
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self._prev_left: Optional[int] = None
        self._prev_right: Optional[int] = None

    def update(self, left_ticks: int, right_ticks: int, dt: float) -> Tuple[float, float, float, float, float]:
        """Return (x, y, yaw, vx, vyaw) after integrating new encoder counts."""
        if self._prev_left is None or self._prev_right is None or dt <= 0.0:
            self._prev_left = left_ticks
            self._prev_right = right_ticks
            return self.x, self.y, self.yaw, 0.0, 0.0

        dl = (left_ticks - self._prev_left) * self.rad_per_tick * self.wheel_radius
        dr = (right_ticks - self._prev_right) * self.rad_per_tick * self.wheel_radius
        self._prev_left = left_ticks
        self._prev_right = right_ticks

        ds = 0.5 * (dr + dl)
        dyaw = (dr - dl) / self.wheel_separation
        mid_yaw = self.yaw + 0.5 * dyaw
        self.x += ds * math.cos(mid_yaw)
        self.y += ds * math.sin(mid_yaw)
        self.yaw = (self.yaw + dyaw + math.pi) % (2.0 * math.pi) - math.pi

        return self.x, self.y, self.yaw, ds / dt, dyaw / dt
