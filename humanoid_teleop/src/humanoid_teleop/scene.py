"""Programmatic MuJoCo MjSpec scene builder for humanoid teleoperation."""

from __future__ import annotations

import pathlib
import mujoco
import numpy as np

ASSET_MODEL_XML = (
    pathlib.Path(__file__).resolve().parents[2]
    / "assets"
    / "humanoid_dex"
    / "model.xml"
)


def build_teleop_scene_spec(
    include_workbench: bool = True,
    robot_prefix: str = "h_",
) -> tuple[mujoco.MjSpec, list[str]]:
  """Builds a complete MjSpec scene attaching humanoid_dex with a freejoint.

  Returns (spec, watched_files) so MuJoCo Studio hot-reloads on asset edits.
  """
  spec = mujoco.MjSpec()
  spec.modelname = "humanoid_teleop_scene"
  spec.option.timestep = 0.002
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

  spec.visual.headlight.diffuse = [0.65, 0.65, 0.65]
  spec.visual.headlight.ambient = [0.32, 0.32, 0.32]
  spec.visual.headlight.specular = [0.1, 0.1, 0.1]
  spec.visual.rgba.haze = [0.12, 0.16, 0.22, 1.0]
  spec.visual.global_.azimuth = 140
  spec.visual.global_.elevation = -18

  spec.add_texture(
      type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
      rgb1=[0.22, 0.32, 0.45],
      rgb2=[0.04, 0.06, 0.09],
      width=512,
      height=3072,
  )
  spec.add_texture(
      name="lab_floor_tex",
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      mark=mujoco.mjtMark.mjMARK_EDGE,
      rgb1=[0.16, 0.19, 0.24],
      rgb2=[0.12, 0.14, 0.18],
      markrgb=[0.35, 0.42, 0.52],
      width=300,
      height=300,
  )
  floor_mat = spec.add_material(
      name="lab_floor_mat", texrepeat=[8, 8], texuniform=True, reflectance=0.15
  )
  floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "lab_floor_tex"

  world = spec.worldbody
  world.add_light(
      pos=[1.5, 1.0, 3.2],
      dir=[-0.3, -0.2, -1.0],
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
  )
  world.add_geom(
      name="floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=[0, 0, 0.05],
      material="lab_floor_mat",
      friction=[1.15, 0.02, 0.01],
      condim=6,
  )

  # Load pure humanoid_dex asset and attach with freejoint at standing height
  robot_spec = mujoco.MjSpec.from_file(str(ASSET_MODEL_XML))
  for k in list(robot_spec.keys):
    robot_spec.delete(k)
  robot_root = robot_spec.worldbody.first_body()
  robot_root.add_freejoint(name="pelvis_free")

  # Standing height in home pose: leg length ~0.875 m with 0.36 rad knee bend
  spawn_frame = world.add_frame(pos=[0.0, 0.0, 0.875], quat=[1.0, 0.0, 0.0, 0.0])
  spec.attach(robot_spec, frame=spawn_frame, prefix=robot_prefix)

  if include_workbench:
    bench = world.add_body(name="workbench", pos=[0.62, 0.0, 0.0])
    bench.add_geom(
        name="workbench_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.72],
        size=[0.24, 0.55, 0.02],
        rgba=[0.34, 0.28, 0.22, 1.0],
        friction=[0.9, 0.02, 0.005],
    )
    for lx in (-0.20, 0.20):
      for ly in (-0.50, 0.50):
        bench.add_geom(
            name=f"workbench_leg_{lx:+.2f}_{ly:+.2f}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[lx, ly, 0.35],
            size=[0.022, 0.35, 0.0],
            rgba=[0.18, 0.20, 0.24, 1.0],
        )
    # Graspable target cube on the workbench
    cube = world.add_body(name="target_cube", pos=[0.48, 0.0, 0.775])
    cube.add_freejoint(name="target_cube_free")
    cube.add_geom(
        name="target_cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.032, 0.032, 0.032],
        mass=0.18,
        rgba=[0.92, 0.30, 0.22, 1.0],
        friction=[1.1, 0.02, 0.005],
        condim=4,
    )

  return spec, [str(ASSET_MODEL_XML)]


def detect_robot_prefix(model: mujoco.MjModel) -> str:
  """Detects whether the humanoid robot is attached unprefixed or with 'h_'."""
  if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis") >= 0:
    return ""
  if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "h_pelvis") >= 0:
    return "h_"
  raise KeyError("Could not find humanoid pelvis body ('pelvis' or 'h_pelvis') in MjModel")


def reset_to_standing_pose(model: mujoco.MjModel, data: mujoco.MjData) -> None:
  """Resets robot joints to home standing pose while keeping freejoint at z=0.875."""
  mujoco.mj_resetData(model, data)
  prefix = detect_robot_prefix(model)
  robot_m = mujoco.MjModel.from_xml_path(str(ASSET_MODEL_XML))
  home_51 = robot_m.key_qpos[0].copy()
  from humanoid_teleop.retargeting.retargeter import ALL_51_JOINTS

  for i, jname in enumerate(ALL_51_JOINTS):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{jname}")
    if jid >= 0:
      data.qpos[model.jnt_qposadr[jid]] = home_51[i]
      aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}{jname}_act")
      if aid >= 0:
        data.ctrl[aid] = home_51[i]
  mujoco.mj_forward(model, data)
  # Snap foot sole bottom flush to z=0.001 m
  sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}left_foot_sole_site")
  fj_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}pelvis_free")
  if sid >= 0 and fj_id >= 0:
    qadr = model.jnt_qposadr[fj_id]
    foot_z = float(data.site_xpos[sid, 2])
    data.qpos[qadr + 2] -= foot_z - 0.001
    mujoco.mj_forward(model, data)
