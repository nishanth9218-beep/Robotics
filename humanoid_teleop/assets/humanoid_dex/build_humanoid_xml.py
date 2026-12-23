"""Generates the canonical MuJoCo humanoid_dex/model.xml asset.

Follows MuJoCo Asset Construction & Best Practices:
- Strictly SI units (meters, kg, seconds, radians)
- +Z up, +X forward, +Y left, -Y right
- Zero-transform semantic root body ('pelvis') with NO freejoint in model.xml
- Visual geoms in group="2" (contype=0, conaffinity=0, density=0, mass=0)
- Collision geoms in group="3" (semi-transparent rgba, calibrated masses)
- Affordance/tracking sites in group="4" (semi-transparent rgba)
- Adjacent-link contact exclusions while keeping cross-limb self-collisions active
"""

from __future__ import annotations

import pathlib
import textwrap


def _leg_xml(side: str, y_sign: int) -> str:
  y = 0.100 * y_sign
  hip_roll_range = "-0.45 0.45"
  ankle_roll_range = "-0.45 0.45"
  foot_site_y = 0.045
  return f"""
      <!-- {side.upper()} LEG (6 DoF) -->
      <body name="{side}_thigh" pos="0 {y:.3f} -0.050">
        <joint name="{side}_hip_yaw" type="hinge" axis="0 0 1" range="-0.55 0.55"
               damping="3.0" armature="0.03" frictionloss="0.2"/>
        <joint name="{side}_hip_roll" type="hinge" axis="1 0 0" range="{hip_roll_range}"
               damping="3.5" armature="0.03" frictionloss="0.2"/>
        <joint name="{side}_hip_pitch" type="hinge" axis="0 1 0" range="-1.85 1.15"
               damping="4.0" armature="0.04" frictionloss="0.25"/>
        <geom name="{side}_hip_vis" class="visual" type="sphere" pos="0 0 0" size="0.062" material="joint_accent"/>
        <geom name="{side}_thigh_vis" class="visual" type="capsule" fromto="0 0 -0.02 0 0 -0.38"
              size="0.058" material="armor_dark"/>
        <geom name="{side}_thigh_col" class="collision" type="capsule" fromto="0 0 -0.02 0 0 -0.38"
              size="0.058" mass="6.2"/>

        <body name="{side}_shin" pos="0 0 -0.400">
          <joint name="{side}_knee_pitch" type="hinge" axis="0 1 0" range="0.0 2.30"
                 damping="3.5" armature="0.035" frictionloss="0.2"/>
          <geom name="{side}_knee_vis" class="visual" type="cylinder" pos="0 0 0"
                quat="0.707107 0.707107 0 0" size="0.046 0.038" material="joint_accent"/>
          <geom name="{side}_shin_vis" class="visual" type="capsule" fromto="0 0 -0.02 0 0 -0.37"
                size="0.046" material="armor_slate"/>
          <geom name="{side}_shin_col" class="collision" type="capsule" fromto="0 0 -0.02 0 0 -0.37"
                size="0.046" mass="3.8"/>

          <body name="{side}_foot" pos="0 0 -0.400">
            <joint name="{side}_ankle_pitch" type="hinge" axis="0 1 0" range="-0.85 0.85"
                   damping="2.0" armature="0.015" frictionloss="0.1"/>
            <joint name="{side}_ankle_roll" type="hinge" axis="1 0 0" range="{ankle_roll_range}"
                   damping="1.5" armature="0.012" frictionloss="0.1"/>
            <geom name="{side}_ankle_vis" class="visual" type="sphere" pos="0 0 0" size="0.036" material="joint_accent"/>
            <geom name="{side}_foot_vis" class="visual" type="box" pos="0.045 0 -0.028"
                  size="0.115 0.052 0.022" material="rubber_sole"/>
            <geom name="{side}_foot_col" class="foot_collision" type="box" pos="0.045 0 -0.028"
                  size="0.115 0.052 0.022" mass="1.35"/>
            <site name="{side}_foot_sole_site" group="4" type="box" pos="0.045 0 -0.050"
                  size="0.110 0.048 0.004" rgba="0.15 0.80 0.85 0.35"/>
            <site name="{side}_foot_toe_in" group="4" type="sphere" pos="0.155 {-y_sign * foot_site_y:.3f} -0.050"
                  size="0.008" rgba="0.15 0.80 0.85 0.35"/>
            <site name="{side}_foot_toe_out" group="4" type="sphere" pos="0.155 {y_sign * foot_site_y:.3f} -0.050"
                  size="0.008" rgba="0.15 0.80 0.85 0.35"/>
            <site name="{side}_foot_heel_in" group="4" type="sphere" pos="-0.065 {-y_sign * foot_site_y:.3f} -0.050"
                  size="0.008" rgba="0.15 0.80 0.85 0.35"/>
            <site name="{side}_foot_heel_out" group="4" type="sphere" pos="-0.065 {y_sign * foot_site_y:.3f} -0.050"
                  size="0.008" rgba="0.15 0.80 0.85 0.35"/>
          </body>
        </body>
      </body>"""


def _finger_xml(
    side: str,
    y_sign: int,
    fname: str,
    pos_xyz: tuple[float, float, float],
    prox_len: float,
    dist_len: float,
    radius: float,
    axis_str: str,
    mcp_range: str,
    pip_range: str,
    is_thumb: bool = False,
) -> str:
  px, py, pz = pos_xyz
  j1_name = f"{side}_{fname}_cmc_flex" if is_thumb else f"{side}_{fname}_mcp_flex"
  j2_name = f"{side}_{fname}_mcp_flex" if is_thumb else f"{side}_{fname}_pip_flex"
  dir_x = 0.015 if is_thumb else 0.0
  # Thumb naturally rests slightly forward (+X) and down (-Z)
  fromto_p = f"0 0 0 {dir_x:.4f} 0 {-prox_len:.4f}"
  dist_pos = f"{dir_x:.4f} 0 {-prox_len:.4f}"
  fromto_d = f"0 0 0 {0.5 * dir_x:.4f} 0 {-dist_len:.4f}"
  tip_pos = f"{0.5 * dir_x:.4f} 0 {-dist_len:.4f}"
  return f"""
            <body name="{side}_{fname}_prox" pos="{px:.4f} {py:.4f} {pz:.4f}">
              <joint name="{j1_name}" type="hinge" axis="{axis_str}" range="{mcp_range}"
                     damping="0.08" armature="0.001" frictionloss="0.005"/>
              <geom name="{side}_{fname}_prox_vis" class="visual" type="capsule"
                    fromto="{fromto_p}" size="{radius:.4f}" material="hand_titanium"/>
              <geom name="{side}_{fname}_prox_col" class="finger_collision" type="capsule"
                    fromto="{fromto_p}" size="{radius:.4f}" mass="0.018"/>
              <body name="{side}_{fname}_dist" pos="{dist_pos}">
                <joint name="{j2_name}" type="hinge" axis="{axis_str}" range="{pip_range}"
                       damping="0.06" armature="0.0008" frictionloss="0.005"/>
                <geom name="{side}_{fname}_dist_vis" class="visual" type="capsule"
                      fromto="{fromto_d}" size="{radius * 0.88:.4f}" material="rubber_sole"/>
                <geom name="{side}_{fname}_dist_col" class="finger_collision" type="capsule"
                      fromto="{fromto_d}" size="{radius * 0.88:.4f}" mass="0.012"/>
                <site name="{side}_{fname}_tip" group="4" type="sphere" pos="{tip_pos}"
                      size="0.006" rgba="0.95 0.25 0.25 0.40"/>
              </body>
            </body>"""


def _arm_xml(side: str, y_sign: int) -> str:
  sy = 0.215 * y_sign
  # Left arm (+Y) abducts with +shoulder_roll; Right arm (-Y) abducts with -shoulder_roll
  s_roll_range = "-0.35 2.55" if y_sign > 0 else "-2.55 0.35"
  # Left palm faces -Y -> fingers curl around -X; Right palm faces +Y -> fingers curl around +X
  finger_axis = f"{-y_sign} 0 0"
  thumb_axis = f"{-0.85 * y_sign:.2f} 0.52 0"
  # Finger X positions along palm (thumb at +X, pinky at -X)
  palm_y_in = -0.006 * y_sign
  fingers = [
      ("thumb", (0.036, palm_y_in, -0.032), 0.028, 0.024, 0.0085, thumb_axis, "0.0 1.25", "0.0 1.35", True),
      ("index", (0.027, 0.0, -0.084), 0.034, 0.028, 0.0072, finger_axis, "0.0 1.55", "0.0 1.65", False),
      ("middle", (0.009, 0.0, -0.086), 0.037, 0.030, 0.0072, finger_axis, "0.0 1.55", "0.0 1.65", False),
      ("ring", (-0.009, 0.0, -0.084), 0.034, 0.028, 0.0068, finger_axis, "0.0 1.55", "0.0 1.65", False),
      ("pinky", (-0.027, 0.0, -0.080), 0.028, 0.023, 0.0062, finger_axis, "0.0 1.55", "0.0 1.65", False),
  ]
  fingers_xml = "\n".join(
      _finger_xml(side, y_sign, fn, p, pl, dl, r, ax, mr, pr, th)
      for (fn, p, pl, dl, r, ax, mr, pr, th) in fingers
  )
  # Wrist camera looking along palm normal / forward-down grasp direction
  cam_xyaxes = "0 1 0 1 0 0" if y_sign > 0 else "0 -1 0 -1 0 0"

  return f"""
      <!-- {side.upper()} ARM + 5-FINGER HAND (7 + 10 = 17 DoF) -->
      <body name="{side}_upper_arm" pos="0 {sy:.3f} 0.360">
        <joint name="{side}_shoulder_pitch" type="hinge" axis="0 1 0" range="-2.90 1.55"
               damping="2.2" armature="0.02" frictionloss="0.1"/>
        <joint name="{side}_shoulder_roll" type="hinge" axis="1 0 0" range="{s_roll_range}"
               damping="2.2" armature="0.02" frictionloss="0.1"/>
        <joint name="{side}_shoulder_yaw" type="hinge" axis="0 0 1" range="-1.80 1.80"
               damping="1.8" armature="0.015" frictionloss="0.08"/>
        <site name="{side}_shoulder_site" group="4" type="sphere" pos="0 0 0"
              size="0.025" rgba="0.15 0.80 0.85 0.35"/>
        <geom name="{side}_shoulder_vis" class="visual" type="sphere" pos="0 0 0"
              size="0.048" material="joint_accent"/>
        <geom name="{side}_upper_arm_vis" class="visual" type="capsule" fromto="0 0 -0.02 0 0 -0.26"
              size="0.042" material="armor_slate"/>
        <geom name="{side}_upper_arm_col" class="collision" type="capsule" fromto="0 0 -0.02 0 0 -0.26"
              size="0.042" mass="2.1"/>

        <body name="{side}_forearm" pos="0 0 -0.280">
          <joint name="{side}_elbow_pitch" type="hinge" axis="0 1 0" range="-2.35 0.0"
                 damping="1.8" armature="0.015" frictionloss="0.08"/>
          <site name="{side}_elbow_site" group="4" type="sphere" pos="0 0 0"
                size="0.022" rgba="0.15 0.80 0.85 0.35"/>
          <geom name="{side}_elbow_vis" class="visual" type="cylinder" pos="0 0 0"
                quat="0.707107 0.707107 0 0" size="0.036 0.030" material="joint_accent"/>
          <geom name="{side}_forearm_vis" class="visual" type="capsule" fromto="0 0 -0.02 0 0 -0.23"
                size="0.034" material="armor_dark"/>
          <geom name="{side}_forearm_col" class="collision" type="capsule" fromto="0 0 -0.02 0 0 -0.23"
                size="0.034" mass="1.4"/>

          <body name="{side}_palm" pos="0 0 -0.250">
            <joint name="{side}_wrist_yaw" type="hinge" axis="0 0 1" range="-1.50 1.50"
                   damping="0.6" armature="0.005" frictionloss="0.03"/>
            <joint name="{side}_wrist_pitch" type="hinge" axis="0 1 0" range="-1.20 1.20"
                   damping="0.6" armature="0.005" frictionloss="0.03"/>
            <joint name="{side}_wrist_roll" type="hinge" axis="1 0 0" range="-1.20 1.20"
                   damping="0.5" armature="0.004" frictionloss="0.02"/>
            <camera name="{side}_wrist_cam" pos="0.045 {-0.020 * y_sign:.3f} -0.035"
                    xyaxes="{cam_xyaxes}" fovy="70"/>
            <geom name="{side}_wrist_vis" class="visual" type="sphere" pos="0 0 0"
                  size="0.026" material="joint_accent"/>
            <geom name="{side}_palm_vis" class="visual" type="box" pos="0 0 -0.042"
                  size="0.038 0.012 0.040" material="hand_titanium"/>
            <geom name="{side}_palm_col" class="collision" type="box" pos="0 0 -0.042"
                  size="0.038 0.012 0.040" mass="0.38" rgba="0.95 0.55 0.15 0.45"/>
            <site name="{side}_wrist_site" group="4" type="sphere" pos="0 0 -0.045"
                  size="0.016" rgba="0.95 0.25 0.25 0.40"/>
{fingers_xml}
          </body>
        </body>
      </body>"""


def build_actuators_and_excludes() -> tuple[str, str, str]:
  actuators = []
  excludes = []

  def add_pos(name: str, kp: float, ctrlrange: str, forcerange: str) -> None:
    actuators.append(
        f'    <position name="{name}_act" joint="{name}" kp="{kp}" '
        f'ctrlrange="{ctrlrange}" forcerange="{forcerange}"/>'
    )

  for side in ("left", "right"):
    add_pos(f"{side}_hip_yaw", 320, "-0.55 0.55", "-160 160")
    add_pos(f"{side}_hip_roll", 380, "-0.45 0.45", "-200 200")
    add_pos(f"{side}_hip_pitch", 450, "-1.85 1.15", "-240 240")
    add_pos(f"{side}_knee_pitch", 450, "0.0 2.30", "-240 240")
    add_pos(f"{side}_ankle_pitch", 260, "-0.85 0.85", "-140 140")
    add_pos(f"{side}_ankle_roll", 200, "-0.45 0.45", "-100 100")

    excludes.extend([
        f'    <exclude name="{side}_pelvis_thigh" body1="pelvis" body2="{side}_thigh"/>',
        f'    <exclude name="{side}_thigh_shin" body1="{side}_thigh" body2="{side}_shin"/>',
        f'    <exclude name="{side}_shin_foot" body1="{side}_shin" body2="{side}_foot"/>',
    ])

  add_pos("waist_yaw", 320, "-0.85 0.85", "-160 160")
  add_pos("waist_pitch", 360, "-0.55 0.90", "-180 180")
  add_pos("waist_roll", 320, "-0.45 0.45", "-160 160")
  add_pos("neck_yaw", 45, "-1.05 1.05", "-25 25")
  add_pos("neck_pitch", 45, "-0.60 0.60", "-25 25")

  excludes.extend([
      '    <exclude name="pelvis_torso" body1="pelvis" body2="torso"/>',
      '    <exclude name="torso_head" body1="torso" body2="head"/>',
      '    <exclude name="left_right_thigh_clear" body1="left_thigh" body2="right_thigh"/>',
  ])

  for side, y_sign in (("left", 1), ("right", -1)):
    s_roll_range = "-0.35 2.55" if y_sign > 0 else "-2.55 0.35"
    add_pos(f"{side}_shoulder_pitch", 180, "-2.90 1.55", "-110 110")
    add_pos(f"{side}_shoulder_roll", 180, s_roll_range, "-110 110")
    add_pos(f"{side}_shoulder_yaw", 140, "-1.80 1.80", "-80 80")
    add_pos(f"{side}_elbow_pitch", 160, "-2.35 0.0", "-90 90")
    add_pos(f"{side}_wrist_yaw", 55, "-1.50 1.50", "-30 30")
    add_pos(f"{side}_wrist_pitch", 55, "-1.20 1.20", "-30 30")
    add_pos(f"{side}_wrist_roll", 45, "-1.20 1.20", "-25 25")

    excludes.extend([
        f'    <exclude name="{side}_torso_uarm" body1="torso" body2="{side}_upper_arm"/>',
        f'    <exclude name="{side}_uarm_farm" body1="{side}_upper_arm" body2="{side}_forearm"/>',
        f'    <exclude name="{side}_farm_palm" body1="{side}_forearm" body2="{side}_palm"/>',
    ])

    finger_specs = (
        ("thumb", "cmc_flex", "mcp_flex", "0.0 1.25", "0.0 1.35"),
        ("index", "mcp_flex", "pip_flex", "0.0 1.55", "0.0 1.65"),
        ("middle", "mcp_flex", "pip_flex", "0.0 1.55", "0.0 1.65"),
        ("ring", "mcp_flex", "pip_flex", "0.0 1.55", "0.0 1.65"),
        ("pinky", "mcp_flex", "pip_flex", "0.0 1.55", "0.0 1.65"),
    )
    for fn, j1, j2, r1, r2 in finger_specs:
      add_pos(f"{side}_{fn}_{j1}", 8.0, r1, "-6.0 6.0")
      add_pos(f"{side}_{fn}_{j2}", 6.0, r2, "-5.0 5.0")
      excludes.append(
          f'    <exclude name="{side}_palm_{fn}_p" body1="{side}_palm" body2="{side}_{fn}_prox"/>'
      )
      excludes.append(
          f'    <exclude name="{side}_{fn}_p_d" body1="{side}_{fn}_prox" body2="{side}_{fn}_dist"/>'
      )
    # Adjacent fingers at MCP can graze each other when flexed; exclude direct neighbors
    for f1, f2 in (("index", "middle"), ("middle", "ring"), ("ring", "pinky")):
      excludes.append(
          f'    <exclude name="{side}_{f1}_{f2}_p" body1="{side}_{f1}_prox" body2="{side}_{f2}_prox"/>'
      )
      excludes.append(
          f'    <exclude name="{side}_{f1}_{f2}_d" body1="{side}_{f1}_dist" body2="{side}_{f2}_dist"/>'
      )

  # Sensors for balance/teleop feedback
  sensors = [
      '    <subtreecom name="whole_body_com" body="pelvis"/>',
      '    <subtreelinvel name="pelvis_linvel" body="pelvis"/>',
      '    <gyro name="pelvis_gyro" site="pelvis_site"/>',
      '    <accelerometer name="pelvis_accel" site="pelvis_site"/>',
      '    <framepos name="left_wrist_pos" objtype="site" objname="left_wrist_site"/>',
      '    <framequat name="left_wrist_quat" objtype="site" objname="left_wrist_site"/>',
      '    <framepos name="right_wrist_pos" objtype="site" objname="right_wrist_site"/>',
      '    <framequat name="right_wrist_quat" objtype="site" objname="right_wrist_site"/>',
      '    <touch name="left_foot_touch" site="left_foot_sole_site"/>',
      '    <touch name="right_foot_touch" site="right_foot_sole_site"/>',
  ]
  return "\n".join(excludes), "\n".join(actuators), "\n".join(sensors)


def generate_xml() -> str:
  excludes_xml, actuators_xml, sensors_xml = build_actuators_and_excludes()
  # Home keyframe (51 joints): slight athletic knee bend (-0.18 hip, +0.36 knee, -0.18 ankle),
  # slight elbow bend (-0.42), slight shoulder abduction (±0.12)
  leg_home = "0 0 -0.18 0.36 -0.18 0"
  waist_neck_home = "0 0 0 0 0"
  left_arm_home = "-0.12 0.14 0 -0.45 0 0 0"
  right_arm_home = "-0.12 -0.14 0 -0.45 0 0 0"
  hand_home = "0.20 0.15 " + " ".join(["0.15 0.15"] * 4)
  qpos_home = " ".join([
      leg_home,
      leg_home,
      waist_neck_home,
      left_arm_home,
      hand_home,
      right_arm_home,
      hand_home,
  ])

  xml = f"""<mujoco model="humanoid_dex">
  <compiler angle="radian" autolimits="true"/>

  <default>
    <default class="humanoid_dex">
      <joint damping="1.0" armature="0.01" frictionloss="0.05"/>
      <default class="visual">
        <geom group="2" contype="0" conaffinity="0" density="0" mass="0"/>
      </default>
      <default class="collision">
        <geom group="3" contype="1" conaffinity="1" condim="4"
              friction="0.9 0.02 0.005" solref="0.005 1"
              solimp="0.95 0.99 0.001" rgba="0.20 0.75 0.35 0.45"/>
      </default>
      <default class="foot_collision">
        <geom group="3" contype="1" conaffinity="1" condim="6"
              friction="1.15 0.02 0.01" solref="0.004 1"
              solimp="0.95 0.99 0.001" rgba="0.90 0.80 0.15 0.50"/>
      </default>
      <default class="finger_collision">
        <geom group="3" contype="1" conaffinity="1" condim="4"
              friction="1.0 0.03 0.005" solref="0.004 1"
              solimp="0.95 0.99 0.001" rgba="0.95 0.55 0.15 0.45"/>
      </default>
    </default>
  </default>

  <asset>
    <material name="armor_slate" rgba="0.22 0.25 0.30 1.0" metallic="0.55" roughness="0.35"/>
    <material name="armor_dark" rgba="0.11 0.12 0.15 1.0" metallic="0.35" roughness="0.50"/>
    <material name="joint_accent" rgba="0.88 0.45 0.14 1.0" metallic="0.70" roughness="0.28"/>
    <material name="hand_titanium" rgba="0.58 0.62 0.67 1.0" metallic="0.80" roughness="0.25"/>
    <material name="rubber_sole" rgba="0.08 0.09 0.10 1.0" metallic="0.05" roughness="0.85"/>
    <material name="visor_glass" rgba="0.06 0.18 0.28 1.0" metallic="0.90" roughness="0.10"/>
  </asset>

  <worldbody>
    <!-- Root body: semantic name, zero transform, NO freejoint -->
    <body name="pelvis" childclass="humanoid_dex">
      <geom name="pelvis_vis" class="visual" type="box" pos="0 0 0.010"
            size="0.075 0.115 0.065" material="armor_dark"/>
      <geom name="pelvis_col" class="collision" type="box" pos="0 0 0.010"
            size="0.075 0.115 0.065" mass="7.8"/>
      <site name="pelvis_site" group="4" type="sphere" pos="0 0 0"
            size="0.025" rgba="0.15 0.80 0.85 0.35"/>
{_leg_xml("left", 1)}
{_leg_xml("right", -1)}

      <!-- TORSO + HEAD + DUAL ARMS -->
      <body name="torso" pos="0 0 0.085">
        <joint name="waist_yaw" type="hinge" axis="0 0 1" range="-0.85 0.85"
               damping="3.0" armature="0.025" frictionloss="0.15"/>
        <joint name="waist_pitch" type="hinge" axis="0 1 0" range="-0.55 0.90"
               damping="3.5" armature="0.03" frictionloss="0.15"/>
        <joint name="waist_roll" type="hinge" axis="1 0 0" range="-0.45 0.45"
               damping="3.0" armature="0.025" frictionloss="0.15"/>
        <geom name="abdomen_vis" class="visual" type="cylinder" pos="0 0 0.090"
              size="0.090 0.085" material="armor_dark"/>
        <geom name="chest_vis" class="visual" type="box" pos="0.005 0 0.280"
              size="0.095 0.165 0.130" material="armor_slate"/>
        <geom name="abdomen_col" class="collision" type="cylinder" pos="0 0 0.090"
              size="0.090 0.085" mass="7.5"/>
        <geom name="chest_col" class="collision" type="box" pos="0.005 0 0.280"
              size="0.095 0.165 0.130" mass="14.5"/>
        <site name="chest_site" group="4" type="sphere" pos="0.010 0 0.280"
              size="0.028" rgba="0.15 0.80 0.85 0.35"/>

        <body name="head" pos="0 0 0.440">
          <joint name="neck_yaw" type="hinge" axis="0 0 1" range="-1.05 1.05"
                 damping="0.5" armature="0.004" frictionloss="0.02"/>
          <joint name="neck_pitch" type="hinge" axis="0 1 0" range="-0.60 0.60"
                 damping="0.5" armature="0.004" frictionloss="0.02"/>
          <camera name="head_cam" pos="0.095 0 0.095" xyaxes="0 -1 0 0.25 0 0.968" fovy="78"/>
          <geom name="neck_vis" class="visual" type="cylinder" pos="0 0 0.020"
                size="0.038 0.030" material="armor_dark"/>
          <geom name="head_vis" class="visual" type="ellipsoid" pos="0.005 0 0.105"
                size="0.095 0.080 0.105" material="armor_slate"/>
          <geom name="visor_vis" class="visual" type="box" pos="0.072 0 0.112"
                size="0.032 0.062 0.028" material="visor_glass"/>
          <geom name="head_col" class="collision" type="ellipsoid" pos="0.005 0 0.105"
                size="0.095 0.080 0.105" mass="3.8"/>
          <site name="head_site" group="4" type="sphere" pos="0.030 0 0.110"
                size="0.024" rgba="0.15 0.80 0.85 0.35"/>
        </body>
{_arm_xml("left", 1)}
{_arm_xml("right", -1)}
      </body>
    </body>
  </worldbody>

  <contact>
{excludes_xml}
  </contact>

  <actuator>
{actuators_xml}
  </actuator>

  <sensor>
{sensors_xml}
  </sensor>

  <keyframe>
    <key name="home" qpos="{qpos_home}" ctrl="{qpos_home}"/>
  </keyframe>
</mujoco>
"""
  return xml


if __name__ == "__main__":
  out_path = pathlib.Path(__file__).resolve().parent / "model.xml"
  out_path.write_text(generate_xml(), encoding="utf-8")
  print(f"Wrote {out_path}")
