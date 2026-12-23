"""Procedural MuJoCo MJCF model for 0.02 mm clearance USB-C blind insertion."""

from __future__ import annotations


def build_usbc_mjcf(clearance_m: float = 0.00002) -> str:
    """Build a self-contained MuJoCo XML string for a 0.02 mm radial clearance USB-C cell.

    Coordinate convention:
      +Z up, receptacle top rim at z = 0.015 m, cavity floor at z = 0.0085 m (6.5 mm deep).
      USB-C plug nominal shell: 8.34 mm (X) x 2.56 mm (Y) x 6.65 mm (Z), with 0.25 mm tip chamfer.
      Receptacle inner cavity has radial clearance = clearance_m (default 0.02 mm) on all 4 walls.
    """
    plug_hx = 0.00417  # 8.34 mm / 2
    plug_hy = 0.00128  # 2.56 mm / 2
    plug_hz = 0.003325  # 6.65 mm / 2 (bottom tip sits at plug_body z - plug_hz)

    chamfer_hx = plug_hx - 0.00022
    chamfer_hy = plug_hy - 0.00022
    chamfer_hz = 0.00025

    wall_t = 0.0020
    wall_hz = 0.00325  # 6.5 mm cavity depth
    cavity_top_z = 0.015
    cavity_mid_z = cavity_top_z - wall_hz
    cavity_floor_z = cavity_top_z - 2.0 * wall_hz

    inner_x = plug_hx + clearance_m
    inner_y = plug_hy + clearance_m
    x_wall_cx = inner_x + wall_t * 0.5
    y_wall_cy = inner_y + wall_t * 0.5
    span_x = inner_x + wall_t
    span_y = inner_y + wall_t

    # Beveled entrance lip around the receptacle mouth (captures physical edge contact moments)
    lip_offset = 0.00045
    lip_hz = 0.00022
    lip_z = cavity_top_z + lip_hz

    return f"""<mujoco model="usbc_002mm_assembly">
  <compiler angle="radian" inertiafromgeom="auto"/>
  <option timestep="0.00025" integrator="implicitfast" solver="Newton"
          iterations="80" noslip_iterations="12" tolerance="1e-10" impratio="10.0"/>

  <default>
    <joint damping="0.15" armature="0.002"/>
    <geom condim="4" friction="0.16 0.004 0.001"
          solref="0.002 1.0" solimp="0.992 0.9995 0.00005 0.5 2"/>
    <default class="visual">
      <geom contype="0" conaffinity="0" group="2" density="0" mass="0"/>
    </default>
    <default class="collision">
      <geom contype="1" conaffinity="1" group="3"/>
    </default>
  </default>

  <asset>
    <material name="steel_mat" rgba="0.72 0.75 0.79 1.0" metallic="0.85" roughness="0.25"/>
    <material name="socket_mat" rgba="0.16 0.20 0.26 1.0" metallic="0.4" roughness="0.5"/>
    <material name="housing_mat" rgba="0.28 0.32 0.38 0.55" metallic="0.2" roughness="0.6"/>
    <material name="table_mat" rgba="0.88 0.90 0.92 1.0" roughness="0.8"/>
  </asset>

  <worldbody>
    <light pos="0.05 0.05 0.25" dir="-0.2 -0.2 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="worktable" type="plane" size="0.2 0.2 0.01" material="table_mat"
          contype="0" conaffinity="0" group="2"/>

    <!-- Fixed USB-C Receptacle Assembly (pose is perturbed at reset via body_pos/quat) -->
    <body name="receptacle" pos="0 0 0">
      <geom name="socket_base" class="collision" type="box"
            pos="0 0 {cavity_floor_z - 0.002:.6f}" size="{span_x:.6f} {span_y:.6f} 0.002"
            material="socket_mat" rgba="0.2 0.25 0.32 0.5"/>
      <!-- Receptacle top rim (flush flat guide face around 0.02 mm cavity) -->
      <geom name="socket_wall_px" class="collision" type="box"
            pos="{x_wall_cx:.6f} 0 {cavity_mid_z:.6f}" size="{wall_t * 0.5:.6f} {span_y:.6f} {wall_hz:.6f}"
            material="housing_mat" rgba="0.25 0.35 0.50 0.45"/>
      <geom name="socket_wall_nx" class="collision" type="box"
            pos="{-x_wall_cx:.6f} 0 {cavity_mid_z:.6f}" size="{wall_t * 0.5:.6f} {span_y:.6f} {wall_hz:.6f}"
            material="housing_mat" rgba="0.25 0.35 0.50 0.45"/>
      <geom name="socket_wall_py" class="collision" type="box"
            pos="0 {y_wall_cy:.6f} {cavity_mid_z:.6f}" size="{inner_x:.6f} {wall_t * 0.5:.6f} {wall_hz:.6f}"
            material="housing_mat" rgba="0.25 0.35 0.50 0.45"/>
      <geom name="socket_wall_ny" class="collision" type="box"
            pos="0 {-y_wall_cy:.6f} {cavity_mid_z:.6f}" size="{inner_x:.6f} {wall_t * 0.5:.6f} {wall_hz:.6f}"
            material="housing_mat" rgba="0.25 0.35 0.50 0.45"/>

      <!-- Visual representation of receptacle -->
      <geom class="visual" type="box" pos="0 0 {cavity_floor_z - 0.002:.6f}"
            size="{span_x:.6f} {span_y:.6f} 0.002" material="socket_mat"/>
      <site name="socket_center_site" pos="0 0 {cavity_floor_z:.6f}" size="0.0005" rgba="0 1 0 0.5" group="4"/>
    </body>

    <!-- 6-DOF Cartesian Impedance-Controlled Wrist + USB-C Plug -->
    <body name="ee_wrist" pos="0 0 0.021">
      <inertial pos="0 0 0" mass="0.35" diaginertia="0.00018 0.00018 0.00012"/>
      <joint name="wx" type="slide" axis="1 0 0" damping="1.5"/>
      <joint name="wy" type="slide" axis="0 1 0" damping="1.5"/>
      <joint name="wz" type="slide" axis="0 0 1" damping="2.0"/>
      <joint name="wrx" type="hinge" axis="1 0 0" damping="0.03"/>
      <joint name="wry" type="hinge" axis="0 1 0" damping="0.03"/>
      <joint name="wrz" type="hinge" axis="0 0 1" damping="0.02"/>

      <site name="ft_sensor_site" pos="0 0 0" size="0.001" rgba="1 0.5 0 0.5" group="4"/>

      <!-- Plug Grip Collar (Visual) -->
      <geom name="plug_grip_vis" class="visual" type="box" pos="0 0 0.007"
            size="0.006 0.0032 0.0045" material="socket_mat"/>
      <!-- USB-C Metal Shell (Visual) -->
      <geom name="plug_shell_vis" class="visual" type="box" pos="0 0 {-plug_hz:.6f}"
            size="{plug_hx:.6f} {plug_hy:.6f} {plug_hz:.6f}" material="steel_mat"/>

      <!-- USB-C Metal Shell (Collision) + 3-stage smooth tapered Chamfered Tip (0.02 mm barrel clearance) -->
      <geom name="plug_shell_col" class="collision" type="box" pos="0 0 {-plug_hz + 0.00030:.6f}"
            size="{plug_hx:.6f} {plug_hy:.6f} {plug_hz - 0.00030:.6f}"
            rgba="0.8 0.82 0.85 0.5" mass="0.025"/>
      <geom name="plug_chamfer_mid1" class="collision" type="box" pos="0 0 {-2.0 * plug_hz + 0.00050:.6f}"
            size="{plug_hx - 0.00008:.6f} {plug_hy - 0.00008:.6f} 0.00010"
            rgba="0.9 0.75 0.35 0.5" mass="0.001"/>
      <geom name="plug_chamfer_mid2" class="collision" type="box" pos="0 0 {-2.0 * plug_hz + 0.00030:.6f}"
            size="{plug_hx - 0.00016:.6f} {plug_hy - 0.00016:.6f} 0.00010"
            rgba="0.9 0.72 0.32 0.5" mass="0.001"/>
      <geom name="plug_tip_chamfer" class="collision" type="box" pos="0 0 {-2.0 * plug_hz + 0.00010:.6f}"
            size="{chamfer_hx:.6f} {chamfer_hy:.6f} 0.00010"
            rgba="0.9 0.7 0.3 0.5" mass="0.001"/>
      <site name="plug_tip_site" pos="0 0 {-2.0 * plug_hz:.6f}" size="0.0004" rgba="1 0 0 0.6" group="4"/>
    </body>
  </worldbody>

  <actuator>
    <motor name="act_fx" joint="wx" gear="1" ctrlrange="-40 40"/>
    <motor name="act_fy" joint="wy" gear="1" ctrlrange="-40 40"/>
    <motor name="act_fz" joint="wz" gear="1" ctrlrange="-40 40"/>
    <motor name="act_tx" joint="wrx" gear="1" ctrlrange="-5 5"/>
    <motor name="act_ty" joint="wry" gear="1" ctrlrange="-5 5"/>
    <motor name="act_tz" joint="wrz" gear="1" ctrlrange="-5 5"/>
  </actuator>

  <sensor>
    <force name="wrist_force" site="ft_sensor_site"/>
    <torque name="wrist_torque" site="ft_sensor_site"/>
  </sensor>
</mujoco>
"""
