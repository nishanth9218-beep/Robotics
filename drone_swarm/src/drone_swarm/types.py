"""Core domain types for the decentralized multi-drone swarm."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from .math3d import Vec3


class MissionMode(str, Enum):
    MAPPING = "mapping"
    TRACKING = "tracking"


class DroneHealth(str, Enum):
    ALIVE = "ALIVE"
    SUSPECTED = "SUSPECTED"
    OFFLINE = "OFFLINE"
    EMERGENCY_LAND = "EMERGENCY_LAND"


class FaultType(str, Enum):
    OFFLINE = "OFFLINE"
    MOTOR_DEGRADED = "MOTOR_DEGRADED"
    COMMS_PARTITION = "COMMS_PARTITION"
    RF_JAMMING = "RF_JAMMING"


class DroneRole(str, Enum):
    SCOUT = "SCOUT"
    RELAY = "RELAY"
    SLALOM = "SLALOM"
    OFFLINE = "OFFLINE"


@dataclass(frozen=True)
class WallBox:
    """Axis-aligned 3D indoor/urban structural wall with RF attenuation."""

    wall_id: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float = 0.0
    z_max: float = 16.0
    rf_attenuation_db: float = 12.0


@dataclass(frozen=True)
class NarrowWindow:
    """Narrow vertical gap/window requiring SE(3) dynamic knife-edge roll flight."""

    window_id: str
    center: Vec3
    normal_xy: Tuple[float, float]  # unit direction of passage through window
    width_m: float = 0.56           # narrower than drone horizontal wingspan (~0.75 m)
    height_m: float = 1.40
    wall_thickness_m: float = 0.6


@dataclass(frozen=True)
class JammerZone:
    """Localized RF jamming sphere degrading link SNR inside radius_m."""

    jammer_id: str
    center: Vec3
    radius_m: float = 18.0
    jam_power_db: float = 28.0
    active: bool = True


@dataclass
class DroneTelemetry:
    """Observed kinematic and health state of a quadcopter (ENU frame)."""

    drone_id: int
    position: Vec3
    velocity: Vec3
    yaw_rad: float = 0.0
    battery_pct: float = 100.0
    armed: bool = True
    offboard: bool = True
    health: DroneHealth = DroneHealth.ALIVE
    timestamp: float = 0.0
    seq: int = 0


@dataclass
class CylinderObstacle:
    """Static vertical obstacle (building, tower, tree, or no-fly column)."""

    obstacle_id: str
    center_xy: Tuple[float, float]
    radius_m: float
    height_m: float = 30.0


@dataclass(frozen=True)
class ArenaBounds:
    x_min: float = -50.0
    x_max: float = 50.0
    y_min: float = -50.0
    y_max: float = 50.0
    z_min: float = 3.0
    z_max: float = 25.0


@dataclass
class FaultEvent:
    """Scheduled or runtime fault injected into a drone."""

    trigger_time_s: float
    drone_id: int
    fault_type: FaultType
    duration_s: Optional[float] = None
    applied: bool = False


@dataclass
class TargetGroundTruth:
    position: Vec3
    velocity: Vec3
    timestamp: float = 0.0


@dataclass
class SwarmMetrics:
    """Quantitative metrics collected across a simulation run."""

    min_inter_drone_dist_m: float = float("inf")
    collision_count: int = 0
    near_miss_count: int = 0
    area_coverage_pct: float = 0.0
    mean_tracking_error_m: float = 0.0
    max_tracking_error_m: float = 0.0
    fault_detection_latencies_s: Dict[int, float] = field(default_factory=dict)
    reroute_recovery_times_s: Dict[int, float] = field(default_factory=dict)
    mavlink_packets_sent: int = 0
    mavlink_packets_received: int = 0
    mavlink_packets_dropped: int = 0
    consensus_epochs: int = 0
