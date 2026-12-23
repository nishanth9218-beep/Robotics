"""SE(3) Geometric Tracking Controller for aggressive slalom & narrow-gap flight.

Implements Lee, Leoky, McClamroch (2010) geometric control on SE(3) with
dynamic knife-edge roll tilting (60-75 deg) to fly through vertical gaps/windows
narrower than the quadcopter's horizontal wingspan.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from ..math3d import (
    Matrix,
    Vec3,
    clamp,
    euler_to_rot,
    mat_eye,
    mat_mul,
    mat_sub,
    mat_transpose,
    rot_col,
    rot_from_cols,
    rot_mul_vec,
    rot_orthonormalize,
    rot_to_euler,
    so3_hat,
    so3_vee,
)
from ..types import NarrowWindow


@dataclass
class QuadcopterSE3State:
    position: Vec3
    velocity: Vec3
    rotation: Matrix        # R in SO(3), body -> world
    omega_body: Vec3        # angular velocity in body frame (rad/s)


@dataclass(frozen=True)
class SE3ControlOutput:
    thrust_n: float
    moment_body: Vec3
    desired_rotation: Matrix
    desired_roll_rad: float
    attitude_error_norm: float


@dataclass(frozen=True)
class NarrowGapPlan:
    window: NarrowWindow
    entry_point: Vec3
    exit_point: Vec3
    knife_edge_roll_rad: float
    passage_speed_mps: float


class SE3GeometricController:
    """Lee et al. SE(3) geometric controller with knife-edge window traversal."""

    def __init__(
        self,
        mass_kg: float = 1.8,
        gravity: float = 9.81,
        kp: Vec3 = Vec3(8.5, 8.5, 11.0),
        kv: Vec3 = Vec3(5.2, 5.2, 6.4),
        kR: Vec3 = Vec3(3.8, 3.8, 1.8),
        k_omega: Vec3 = Vec3(0.55, 0.55, 0.30),
        wingspan_m: float = 0.76,
        frame_height_m: float = 0.22,
    ) -> None:
        self.mass_kg = mass_kg
        self.g = gravity
        self.kp = kp
        self.kv = kv
        self.kR = kR
        self.k_omega = k_omega
        self.wingspan_m = wingspan_m
        self.frame_height_m = frame_height_m
        # Diagonal inertia tensor J (kg*m^2)
        self.J = [
            [0.022, 0.0, 0.0],
            [0.0, 0.022, 0.0],
            [0.0, 0.0, 0.040],
        ]

    def required_roll_for_window(self, window: NarrowWindow, margin_m: float = 0.06) -> float:
        """Compute minimum knife-edge roll angle so effective span < window.width_m."""
        target_span = max(self.frame_height_m + 0.02, window.width_m - margin_m)
        if self.wingspan_m <= target_span:
            return 0.0
        # Solve w_span * cos(phi) + h_frame * sin(phi) <= target_span
        for deg in range(15, 84):
            phi = math.radians(deg)
            eff = self.wingspan_m * math.cos(phi) + self.frame_height_m * math.sin(phi)
            if eff <= target_span:
                return phi
        return math.radians(78.0)

    def plan_narrow_gap(
        self,
        window: NarrowWindow,
        entry_dist_m: float = 3.2,
        exit_dist_m: float = 3.2,
    ) -> NarrowGapPlan:
        nx, ny = window.normal_xy
        n_vec = Vec3(nx, ny, 0.0).normalized()
        roll_rad = self.required_roll_for_window(window)
        return NarrowGapPlan(
            window=window,
            entry_point=window.center - n_vec * entry_dist_m,
            exit_point=window.center + n_vec * exit_dist_m,
            knife_edge_roll_rad=roll_rad,
            passage_speed_mps=5.5,
        )

    def compute_control(
        self,
        state: QuadcopterSE3State,
        pos_ref: Vec3,
        vel_ref: Vec3,
        acc_ref: Vec3,
        yaw_ref: float = 0.0,
        knife_edge_roll_rad: float = 0.0,
        passage_dir_xy: Vec3 | None = None,
    ) -> SE3ControlOutput:
        e_p = state.position - pos_ref
        e_v = state.velocity - vel_ref

        f_des = Vec3(
            -self.kp.x * e_p.x - self.kv.x * e_v.x + self.mass_kg * acc_ref.x,
            -self.kp.y * e_p.y - self.kv.y * e_v.y + self.mass_kg * acc_ref.y,
            -self.kp.z * e_p.z - self.kv.z * e_v.z + self.mass_kg * (self.g + acc_ref.z),
        )

        if abs(knife_edge_roll_rad) > 0.08 and passage_dir_xy is not None:
            # Knife-edge body frame: align b1 along window passage direction, tilt b3 by roll_rad!
            b1_d = Vec3(passage_dir_xy.x, passage_dir_xy.y, 0.0).normalized()
            if b1_d.norm_sq() < 1e-6:
                b1_d = Vec3(math.cos(yaw_ref), math.sin(yaw_ref), 0.0)
            up = Vec3(0.0, 0.0, 1.0)
            left = up.cross(b1_d).normalized()
            # Rotate b3 from +up toward left by knife_edge_roll_rad
            b3_d = (up * math.cos(knife_edge_roll_rad) + left * math.sin(knife_edge_roll_rad)).normalized()
            b2_d = b3_d.cross(b1_d).normalized()
            b1_d = b2_d.cross(b3_d).normalized()
            R_d = rot_from_cols(b1_d, b2_d, b3_d)
        else:
            b3_d = f_des.normalized() if f_des.norm_sq() > 1e-6 else Vec3(0.0, 0.0, 1.0)
            b1_c = Vec3(math.cos(yaw_ref), math.sin(yaw_ref), 0.0)
            b2_d = b3_d.cross(b1_c).normalized()
            if b2_d.norm_sq() < 1e-6:
                b2_d = Vec3(0.0, 1.0, 0.0)
            b1_d = b2_d.cross(b3_d).normalized()
            R_d = rot_from_cols(b1_d, b2_d, b3_d)

        R_t = mat_transpose(state.rotation)
        Rd_t = mat_transpose(R_d)
        err_mat = mat_sub(mat_mul(Rd_t, state.rotation), mat_mul(R_t, R_d))
        e_R = so3_vee(err_mat) * 0.5
        e_w = state.omega_body  # omega_d approx 0 for setpoint regulation

        J_w = Vec3(
            self.J[0][0] * state.omega_body.x,
            self.J[1][1] * state.omega_body.y,
            self.J[2][2] * state.omega_body.z,
        )
        coriolis = state.omega_body.cross(J_w)
        moment = Vec3(
            -self.kR.x * e_R.x - self.k_omega.x * e_w.x + coriolis.x,
            -self.kR.y * e_R.y - self.k_omega.y * e_w.y + coriolis.y,
            -self.kR.z * e_R.z - self.k_omega.z * e_w.z + coriolis.z,
        )

        b3 = rot_col(state.rotation, 2)
        thrust = max(0.0, min(42.0, f_des.dot(b3)))
        des_roll, _, _ = rot_to_euler(R_d)

        return SE3ControlOutput(
            thrust_n=thrust,
            moment_body=moment,
            desired_rotation=R_d,
            desired_roll_rad=des_roll,
            attitude_error_norm=e_R.norm(),
        )


class RigidBodyQuadcopterSE3:
    """Full 6-DOF rigid-body quadcopter on SE(3) for slalom & narrow-window flight."""

    def __init__(
        self,
        initial_pos: Vec3,
        initial_vel: Vec3 = Vec3(),
        mass_kg: float = 1.8,
        wingspan_m: float = 0.76,
        frame_height_m: float = 0.22,
    ) -> None:
        self.mass_kg = mass_kg
        self.wingspan_m = wingspan_m
        self.frame_height_m = frame_height_m
        self.J_diag = Vec3(0.022, 0.022, 0.040)
        self.state = QuadcopterSE3State(
            position=initial_pos,
            velocity=initial_vel,
            rotation=mat_eye(3, 1.0),
            omega_body=Vec3(),
        )

    def effective_horizontal_width(self) -> float:
        """Projected horizontal width orthogonal to forward flight direction b1."""
        roll, _, _ = rot_to_euler(self.state.rotation)
        return self.wingspan_m * abs(math.cos(roll)) + self.frame_height_m * abs(math.sin(roll))

    def step(self, ctrl: SE3ControlOutput, dt: float) -> None:
        s = self.state
        b3 = rot_col(s.rotation, 2)
        accel = b3 * (ctrl.thrust_n / self.mass_kg) - Vec3(0.0, 0.0, 9.81) - s.velocity * 0.12

        s.velocity = s.velocity + accel * dt
        s.position = s.position + s.velocity * dt

        J_w = Vec3(
            self.J_diag.x * s.omega_body.x,
            self.J_diag.y * s.omega_body.y,
            self.J_diag.z * s.omega_body.z,
        )
        tau_net = ctrl.moment_body - s.omega_body.cross(J_w)
        alpha_b = Vec3(
            tau_net.x / self.J_diag.x,
            tau_net.y / self.J_diag.y,
            tau_net.z / self.J_diag.z,
        )
        s.omega_body = s.omega_body + alpha_b * dt

        # R_{k+1} = R_k * (I + hat(omega)*dt), orthonormalized onto SO(3)
        w_hat = so3_hat(s.omega_body * dt)
        step_mat = [
            [1.0 + w_hat[0][0], w_hat[0][1], w_hat[0][2]],
            [w_hat[1][0], 1.0 + w_hat[1][1], w_hat[1][2]],
            [w_hat[2][0], w_hat[2][1], 1.0 + w_hat[2][2]],
        ]
        s.rotation = rot_orthonormalize(mat_mul(s.rotation, step_mat))
