"""Shared constants matching cpp/include/locomotion/types.hpp exactly."""
from __future__ import annotations

import numpy as np

NUM_LEGS = 4
JOINTS_PER_LEG = 3
NUM_JOINTS = 12

SIM_DT = 0.002       # 500 Hz physics & low-level C++ loop
CONTROL_HZ = 500.0
HISTORY_LEN = 25     # 50 ms @ 500 Hz
HIST_FEAT_DIM = 57
BASE_OBS_DIM = 45
RMA_LATENT_DIM = 8
RMA_AUX_DIM = 4      # [friction, slope_x, slope_y, payload_kg]
PRIV_ENV_DIM = 14    # [friction(1), slope(2), payload_kg(1), payload_com(2), motor_scale(4), foot_contacts(4)]
KIN_FEAT_DIM = 24
HEIGHT_MAP_NX = 11
HEIGHT_MAP_NY = 9
HEIGHT_MAP_DIM = HEIGHT_MAP_NX * HEIGHT_MAP_NY  # 99
TERRAIN_LATENT_DIM = 16
ACTOR_INPUT_DIM = BASE_OBS_DIM + RMA_LATENT_DIM + TERRAIN_LATENT_DIM  # 69

DEFAULT_JOINT_POS = np.array(
    [0.0, 0.75, -1.50] * 4,
    dtype=np.float32,
)

KP = np.array([40.0, 45.0, 45.0] * 4, dtype=np.float32)
KD = np.array([1.0, 1.2, 1.2] * 4, dtype=np.float32)
MAX_TORQUE_NM = np.array([28.0, 35.0, 42.0] * 4, dtype=np.float32)
ACTION_SCALE = 0.35

HIP_X = np.array([0.190, 0.190, -0.190, -0.190], dtype=np.float32)
HIP_Y = np.array([-0.055, 0.055, -0.055, 0.055], dtype=np.float32)
THIGH_Y_OFFSET = np.array([-0.082, 0.082, -0.082, 0.082], dtype=np.float32)
L_THIGH = 0.210
L_CALF = 0.210

# Local height-map sampling grid in robot yaw-aligned frame (11 x 9 = 99 points)
HMAP_XS = np.linspace(-0.55, 0.95, HEIGHT_MAP_NX, dtype=np.float32)
HMAP_YS = np.linspace(-0.45, 0.45, HEIGHT_MAP_NY, dtype=np.float32)
