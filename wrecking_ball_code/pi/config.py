"""All tunable numbers in one place.
(SIM)     = value from the paper's simulation
(ASSUMED) = guess: the official page does not publish it. Measure at the Dec 16 practice slots and replace."""
import math

# ---- serial link to the motion ESP32 ----
SERIAL_PORT = "/dev/ttyUSB0"
SERIAL_BAUD = 115200
CMD_HZ = 50
LINK_STALE_S = 0.3            # telemetry older than this -> FAULT

# ---- camera / vision ----
FRAME_W, FRAME_H = 640, 480
HFOV_DEG = 102.0              # Camera Module 3 Wide
CONE_H_M = 0.30               # (ASSUMED) cone height
SHELL_R = 0.325             # rolling radius (m), same as firmware
LANE_W_M = 1.35               # (ASSUMED) lane width; re-measured automatically in S1
EXPOSURE_LOCK_AFTER_S = 3.0   # lock exposure/white balance this long after start
HSV_YELLOW = [((20, 100, 80), (35, 255, 255))]
HSV_RED = [((0, 100, 80), (10, 255, 255)), ((170, 100, 80), (179, 255, 255))]
SEAM_X0, SEAM_X1 = 310, 330   # px columns hidden by the hemisphere joint (tune on the real shell)
ROI_Y0 = 0                    # ignore image rows above this (0 = use all)
MIN_CONE_H_PX = 15
ASPECT_MIN, ASPECT_MAX = 1.1, 3.5   # cone blob height/width; boxes (obstacles) are ~1.0
FILL_MIN = 0.30               # blob area / bounding box (a cone silhouette is ~0.5)
PAIR_DIST_TOL_M = 0.6         # red+yellow cones this close in range form a gate/pair
MIN_LANE_W, MAX_LANE_W = 0.8, 3.0

# ---- steering ----
K_H = 1.0                     # yaw-rate command (rad/s) per rad of heading error (tune)
W_MAX = 0.8
LOOKAHEAD_MIN_M, LOOKAHEAD_MAX_M = 0.8, 3.0

# ---- speeds (m/s) ----
V_S1, V_S2, V_S3 = 1.0, 0.6, 0.7      # (SIM paper)
V_APPROACH, V_CROSS, V_FIN = 0.8, 1.1, 1.0
V_LOST = 0.3                  # creep speed while the lane is not visible
LOST_MAX_M = 2.0              # distance we creep blind before stopping
LOST_MAX_M_S3 = 3.0           # in the plowing zone obstacles hide cones: keep PLOWING speed this far, straight
PRESLOW_M = 1.0               # start the next sector's speed this far early
ACC_LIM = 1.0                 # must match ACC_LIM in esp32_motion.ino

# ---- the turn: "yellow cone dead ahead with no red partner -> turn now" (direction/size ASSUMED, confirm from the track map) ----
TURN_ENABLED = True
TURN_DIR = "right"            # yellow = LEFT boundary; if it blocks the way ahead, the track bends right
TURN_TRIGGER_M = 2.5          # start turning when that cone is this close
TURN_FRONT_LAT_M = 0.5        # 'in front' = within this lateral offset of the camera axis
V_TURN = 0.6                  # speed through the turn
TURN_W = 0.6                  # yaw rate during the turn (rad/s)
TURN_MIN_S, TURN_MAX_S = 0.4, 4.0

# ---- sectors (odometry, metres from start; official page) ----
X_S2, X_S3, X_S4, X_FINISH = 15.0, 35.0, 55.0, 75.0
FINISH_OVERRUN_M = 1.0        # keep rolling this far past 75 m, then stop

# ---- pendulum gauntlet (ALL ASSUMED, measure at the venue) ----
X_PENDULUM = 65.0             # track position of the pendulum plane
DANGER_LEN_M = 1.15           # robot dia + bob dia + margins (paper)
STANDOFF_M = 0.8              # wait this far before the danger zone
SAFE_SIDE = "left"            # wait/cross in the left half, go when the bob is in the right half
LANE_OFFSET_M = 0.5           # lateral shift toward the safe side during S4
BOB_MARGIN = 0.025            # fraction of swing amplitude kept clear
BOB_DIFF_THR = 25
BOB_MIN_AREA = 150
BOB_WARMUP_S = 3.0
BOB_T_RANGE = (1.5, 6.0)      # search range for the swing period (s)
BOB_MIN_AMP_PX = 30
CAM_LATENCY_S = 0.10          # (ASSUMED) timestamp test required

# ---- logging ----
LOG_DIR = "/home/pi/runs"
