#!/usr/bin/env python3
"""Generates a 2D occupancy grid PGM + YAML matching warehouse.sdf geometry."""

import math
from pathlib import Path

RESOLUTION = 0.05  # m / pixel
WIDTH_M = 22.0     # x in [-11.0, 11.0]
HEIGHT_M = 18.0    # y in [-9.0, 9.0]
ORIGIN_X = -11.0
ORIGIN_Y = -9.0

COLS = int(round(WIDTH_M / RESOLUTION))   # 440
ROWS = int(round(HEIGHT_M / RESOLUTION))  # 360


def world_to_grid(wx: float, wy: float) -> tuple[int, int]:
    gx = int(round((wx - ORIGIN_X) / RESOLUTION))
    gy = int(round((wy - ORIGIN_Y) / RESOLUTION))
    return gx, gy


def fill_box(grid: bytearray, cx: float, cy: float, sx: float, sy: float, yaw: float = 0.0, val: int = 0) -> None:
    half_x = sx / 2.0
    half_y = sy / 2.0
    bound = math.hypot(half_x, half_y) + RESOLUTION
    cos_y = math.cos(-yaw)
    sin_y = math.sin(-yaw)

    x0 = max(0, int((cx - bound - ORIGIN_X) / RESOLUTION))
    x1 = min(COLS - 1, int((cx + bound - ORIGIN_X) / RESOLUTION))
    y0 = max(0, int((cy - bound - ORIGIN_Y) / RESOLUTION))
    y1 = min(ROWS - 1, int((cy + bound - ORIGIN_Y) / RESOLUTION))

    for gy in range(y0, y1 + 1):
        wy = ORIGIN_Y + gy * RESOLUTION
        row_idx = (ROWS - 1 - gy) * COLS  # PGM top-down
        for gx in range(x0, x1 + 1):
            wx = ORIGIN_X + gx * RESOLUTION
            dx = wx - cx
            dy = wy - cy
            lx = cos_y * dx - sin_y * dy
            ly = sin_y * dx + cos_y * dy
            if abs(lx) <= half_x and abs(ly) <= half_y:
                grid[row_idx + gx] = val


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    # 254 = free space, 0 = occupied
    grid = bytearray([254] * (COLS * ROWS))

    # Perimeter walls (matching warehouse.sdf)
    fill_box(grid, 0.0, 8.1, 20.4, 0.2)
    fill_box(grid, 0.0, -8.1, 20.4, 0.2)
    fill_box(grid, 10.1, 0.0, 0.2, 16.0)
    fill_box(grid, -10.1, 0.0, 0.2, 16.0)

    # Storage Racks (West x=-3.0, East x=3.5)
    for rx in (-3.0, 3.5):
        for ry in (4.5, 0.0, -4.5):
            fill_box(grid, rx, ry, 3.6, 1.0)

    # Static pallets
    fill_box(grid, -7.5, 6.0, 1.1, 0.9, yaw=0.2)
    fill_box(grid, 7.8, -5.8, 1.1, 0.9, yaw=-0.35)

    pgm_path = out_dir / "warehouse_map.pgm"
    with pgm_path.open("wb") as f:
        header = f"P5\n{COLS} {ROWS}\n255\n".encode("ascii")
        f.write(header)
        f.write(grid)

    yaml_path = out_dir / "warehouse_map.yaml"
    yaml_path.write_text(
        f"image: warehouse_map.pgm\n"
        f"mode: trinary\n"
        f"resolution: {RESOLUTION}\n"
        f"origin: [{ORIGIN_X}, {ORIGIN_Y}, 0.0]\n"
        f"negate: 0\n"
        f"occupied_thresh: 0.65\n"
        f"free_thresh: 0.25\n"
    )
    print(f"Generated {pgm_path} ({COLS}x{ROWS}) and {yaml_path}")


if __name__ == "__main__":
    main()
