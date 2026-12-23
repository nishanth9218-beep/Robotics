from __future__ import annotations

import torch

CLASS_NAMES: tuple[str, ...] = (
    "free",                  # 0
    "construction_barrier",  # 1
    "bicycle",               # 2
    "bus",                   # 3
    "car",                   # 4
    "construction_vehicle",  # 5
    "two_wheeler",           # 6
    "pedestrian",            # 7
    "traffic_cone",          # 8
    "auto_rickshaw",         # 9
    "truck",                 # 10
    "driveable_surface",     # 11
    "unmarked_road_edge",    # 12
    "sidewalk",              # 13
    "terrain",               # 14
    "manmade",               # 15
    "vegetation",            # 16
    "livestock_animal",      # 17
)

CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}

# Semantic RGB palette (normalized 0..1) for geometrically consistent 6-cam rendering
CLASS_COLORS: dict[int, tuple[float, float, float]] = {
    0: (0.0, 0.0, 0.0),
    1: (0.95, 0.45, 0.10),   # orange/white barricade
    2: (0.20, 0.70, 0.90),   # bicycle
    3: (0.85, 0.25, 0.25),   # bus
    4: (0.15, 0.45, 0.85),   # car
    5: (0.90, 0.75, 0.15),   # construction vehicle
    6: (0.35, 0.85, 0.75),   # two_wheeler
    7: (0.95, 0.25, 0.65),   # pedestrian
    8: (1.00, 0.55, 0.05),   # traffic cone
    9: (0.10, 0.75, 0.30),   # auto_rickshaw (green/yellow)
    10: (0.45, 0.35, 0.65),  # truck
    11: (0.22, 0.23, 0.25),  # driveable_surface (asphalt)
    12: (0.48, 0.40, 0.30),  # unmarked_road_edge (dirt/gravel)
    13: (0.55, 0.55, 0.58),  # sidewalk
    14: (0.40, 0.35, 0.25),  # terrain
    15: (0.60, 0.62, 0.65),  # manmade
    16: (0.18, 0.48, 0.20),  # vegetation
    17: (0.78, 0.62, 0.48),  # livestock_animal
}

# Classes treated as non-drivable collision obstacles by MPC
OBSTACLE_CLASS_IDS: frozenset[int] = frozenset({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 17})

# Vulnerable / erratic road users requiring larger MPC uncertainty inflation
VRU_ERRATIC_CLASS_IDS: frozenset[int] = frozenset({2, 6, 7, 9, 17})

# Unstructured Indian road edge-case classes tracked specifically during IDD fine-tuning
UNSTRUCTURED_EDGE_CASE_IDS: tuple[int, ...] = (1, 6, 7, 9, 12, 17)


def build_class_weight_tensor(
    weight_overrides: dict[str, float] | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Builds a per-class loss weight tensor of length len(CLASS_NAMES)."""
    default_w = float((weight_overrides or {}).get("default", 1.0))
    weights = torch.full((len(CLASS_NAMES),), default_w, dtype=torch.float32, device=device)
    weights[0] = 0.25  # down-weight free space dominance
    if weight_overrides:
        for name, val in weight_overrides.items():
            if name in CLASS_TO_ID:
                weights[CLASS_TO_ID[name]] = float(val)
    return weights
