"""Procedural MuJoCo MJCF model for Snap-Fit DDR5 RAM DIMM insertion with dual retention latches."""

from __future__ import annotations


def build_ddr5_mjcf() -> str:
    """Build a MuJoCo XML model of a DDR5 DIMM + motherboard slot with spring-loaded side latches."""
    return """<mujoco model="ddr5_snap_fit_assembly">
  <compiler angle="radian" inertiafromgeom="auto"/>
  <option timestep="0.00025" integrator="implicitfast" solver="Newton"
          iterations="80" noslip_iterations="10" tolerance="1e-10" impratio="8.0"/>

  <default>
    <joint damping="0.2" armature="0.003"/>
    <geom condim="4" friction="0.18 0.005 0.001"
          solref="0.003 1.0" solimp="0.98 0.998 0.0002 0.5 2"/>
    <default class="visual">
      <geom contype="0" conaffinity="0" group="2" density="0" mass="0"/>
    </default>
    <default class="collision">
      <geom contype="1" conaffinity="1" group="3"/>
    </default>
  </default>

  <asset>
    <material name="pcb_green" rgba="0.08 0.36 0.18 1.0" roughness="0.5"/>
    <material name="gold_pins" rgba="0.88 0.72 0.22 1.0" metallic="0.9" roughness="0.2"/>
    <material name="slot_plastic" rgba="0.14 0.16 0.20 1.0" roughness="0.6"/>
    <material name="latch_white" rgba="0.86 0.88 0.90 1.0" roughness="0.4"/>
  </asset>

  <worldbody>
    <light pos="0.0 0.05 0.35" dir="0 -0.1 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="motherboard_plane" type="plane" size="0.25 0.25 0.01" rgba="0.10 0.28 0.16 1"
          contype="0" conaffinity="0" group="2"/>

    <!-- Fixed DDR5 Motherboard Connector Slot -->
    <body name="ddr5_slot" pos="0 0 0">
      <!-- Rigid bottom PCB contact stop at z = 0.0040 m -->
      <geom name="slot_floor" class="collision" type="box"
            pos="0 0 0.0020" size="0.072 0.0045 0.0020"
            material="slot_plastic" rgba="0.15 0.17 0.22 0.6"/>
      <!-- Y guide rails spanning X in [-62.5 mm, +62.5 mm] (inside end latches) -->
      <geom name="slot_rail_py" class="collision" type="box"
            pos="0 0.00188 0.0075" size="0.0625 0.0010 0.0040"
            rgba="0.2 0.25 0.32 0.45"/>
      <geom name="slot_rail_ny" class="collision" type="box"
            pos="0 -0.00188 0.0075" size="0.0625 0.0010 0.0040"
            rgba="0.2 0.25 0.32 0.45"/>

      <site name="slot_seated_site" pos="0 0 0.0042" size="0.001" rgba="0 1 0 0.5" group="4"/>

      <!-- Left Retention Latch at X = -68.2 mm: tooth positioned so snap occurs at ~1.2 mm PCB clearance -->
      <body name="latch_left" pos="-0.0682 0 0.0050">
        <inertial pos="0 0 0.004" mass="0.015" diaginertia="2e-6 2e-6 2e-6"/>
        <joint name="j_latch_left" type="hinge" axis="0 1 0"
               range="-0.45 0.02" stiffness="2.65" damping="0.05" springref="0.0"/>
        <geom name="latch_left_arm" class="visual" type="box"
              pos="0 0 0.0055" size="0.0018 0.0030 0.0075" material="latch_white"/>
        <geom name="latch_left_tooth" class="collision" type="capsule"
              fromto="0.0012 0 0.0052 0.0025 0 0.0036" size="0.00075"
              rgba="0.9 0.9 0.9 0.6"/>
      </body>

      <!-- Right Retention Latch at X = +68.2 mm -->
      <body name="latch_right" pos="0.0682 0 0.0050">
        <inertial pos="0 0 0.004" mass="0.015" diaginertia="2e-6 2e-6 2e-6"/>
        <joint name="j_latch_right" type="hinge" axis="0 1 0"
               range="-0.02 0.45" stiffness="2.65" damping="0.05" springref="0.0"/>
        <geom name="latch_right_arm" class="visual" type="box"
              pos="0 0 0.0055" size="0.0018 0.0030 0.0075" material="latch_white"/>
        <geom name="latch_right_tooth" class="collision" type="capsule"
              fromto="-0.0012 0 0.0052 -0.0025 0 0.0036" size="0.00075"
              rgba="0.9 0.9 0.9 0.6"/>
      </body>
    </body>

    <!-- 6-DOF Cartesian Impedance Wrist Holding DDR5 RAM Module -->
    <body name="ee_wrist" pos="0 0 0.048">
      <inertial pos="0 0 -0.005" mass="0.40" diaginertia="0.0006 0.0002 0.0006"/>
      <joint name="wx" type="slide" axis="1 0 0" damping="2.0"/>
      <joint name="wy" type="slide" axis="0 1 0" damping="2.0"/>
      <joint name="wz" type="slide" axis="0 0 1" damping="6.0"/>
      <joint name="wrx" type="hinge" axis="1 0 0" damping="0.05"/>
      <joint name="wry" type="hinge" axis="0 1 0" damping="0.05"/>
      <joint name="wrz" type="hinge" axis="0 0 1" damping="0.04"/>

      <!-- Rigidly attached DIMM payload child body: ft_sensor_site measures true wrist-to-DIMM wrench -->
      <body name="dimm_payload" pos="0 0 0">
        <site name="ft_sensor_site" pos="0 0 0" size="0.0015" rgba="1 0.5 0 0.5" group="4"/>

        <!-- DDR5 PCB Visual -->
        <geom name="dimm_pcb_vis" class="visual" type="box"
              pos="0 0 -0.0155" size="0.066675 0.000635 0.015625" material="pcb_green"/>
        <geom name="dimm_pins_vis" class="visual" type="box"
              pos="0 0 -0.0298" size="0.0620 0.00068 0.0014" material="gold_pins"/>

        <!-- Main PCB blade inside slot rails (narrower at top so latches snap back into side notches) -->
        <geom name="dimm_blade_col" class="collision" type="box"
              pos="0 0 -0.0105" size="0.0622 0.00060 0.0105"
              rgba="0.1 0.5 0.25 0.5" mass="0.035"/>
        <!-- Lower snap-fit cam shoulders (X = +-64.8..-65.9 mm, Z_local = -0.0272..-0.0246) -->
        <geom name="dimm_shoulder_left" class="collision" type="capsule"
              fromto="-0.0646 0 -0.0272 -0.0659 0 -0.0246" size="0.00075"
              rgba="0.9 0.7 0.2 0.6" mass="0.003"/>
        <geom name="dimm_shoulder_right" class="collision" type="capsule"
              fromto="0.0646 0 -0.0272 0.0659 0 -0.0246" size="0.00075"
              rgba="0.9 0.7 0.2 0.6" mass="0.003"/>
        <!-- Bottom gold-finger edge inside guide rails (X <= 62.0 mm, clears latches cleanly) -->
        <geom name="dimm_bottom_edge" class="collision" type="box"
              pos="0 0 -0.0295" size="0.0620 0.00048 0.0013"
              rgba="0.9 0.75 0.2 0.5" mass="0.005"/>

        <site name="dimm_bottom_site" pos="0 0 -0.0308" size="0.0008" rgba="1 0 0 0.6" group="4"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="act_fx" joint="wx" gear="1" ctrlrange="-65 65"/>
    <motor name="act_fy" joint="wy" gear="1" ctrlrange="-65 65"/>
    <motor name="act_fz" joint="wz" gear="1" ctrlrange="-65 65"/>
    <motor name="act_tx" joint="wrx" gear="1" ctrlrange="-6 6"/>
    <motor name="act_ty" joint="wry" gear="1" ctrlrange="-6 6"/>
    <motor name="act_tz" joint="wrz" gear="1" ctrlrange="-6 6"/>
  </actuator>

  <sensor>
    <force name="wrist_force" site="ft_sensor_site"/>
    <torque name="wrist_torque" site="ft_sensor_site"/>
  </sensor>
</mujoco>
"""
