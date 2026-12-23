"""Procedural MuJoCo MjSpec scene builder for 6-DOF VLA irregular-item sorting.

Builds a 6-DOF articulated arm with a parallel-jaw gripper, wrist & overhead
RGB-D cameras, 3 hollow sorting bins (red/left, green/center, blue/right),
and procedurally generated irregular rigid items split into seen (training) and
unseen (zero-shot evaluation) geometry catalogs.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np


COLOR_PALETTE: Dict[str, Tuple[float, float, float]] = {
    "red": (0.86, 0.20, 0.18),
    "green": (0.18, 0.72, 0.30),
    "blue": (0.18, 0.44, 0.88),
}

BIN_SPECS: Dict[str, Tuple[float, float, str]] = {
    "red": (0.24, 0.33, "left"),
    "green": (0.47, 0.00, "center"),
    "blue": (0.24, -0.33, "right"),
}

TRAIN_SHAPES: Tuple[str, ...] = (
    "l_bracket",
    "t_block",
    "stepped_wedge",
    "dumbbell",
)

UNSEEN_SHAPES: Tuple[str, ...] = (
    "cross_gear",
    "jagged_rock",
    "u_clip",
)

ARM_JOINT_NAMES: Tuple[str, ...] = (
    "joint_1_waist",
    "joint_2_shoulder",
    "joint_3_elbow",
    "joint_4_wrist_pitch",
    "joint_5_wrist_roll",
    "joint_6_flange_yaw",
)

GRIPPER_JOINT_NAMES: Tuple[str, ...] = (
    "joint_finger_left",
    "joint_finger_right",
)

# Tucked ready pose behind the pick zone (0% overhead camera occlusion)
Q_HOME = np.array([0.0, -0.4207, 1.9279, 1.6341, 0.0, 0.0], dtype=np.float64)
GRIPPER_OPEN = 0.038
GRIPPER_CLOSED = 0.002

# Pick zone bounds on the table (meters, world frame)
PICK_X_RANGE = (0.23, 0.35)
PICK_Y_RANGE = (-0.17, 0.17)


@dataclasses.dataclass
class SpawnedItem:
    """Metadata describing a spawned irregular item in the scene."""

    body_name: str
    joint_name: str
    color: str
    shape: str
    target_bin: str
    spawn_pos: Tuple[float, float, float]
    spawn_yaw: float
    grasp_height: float  # Optimal Z height for top-down grasp_site


@dataclasses.dataclass
class SceneMeta:
    """Compiled scene metadata returned alongside the MjSpec."""

    items: List[SpawnedItem]
    target_item: SpawnedItem
    instruction: str
    lighting_preset: str = "nominal"


def build_instruction(
    item: SpawnedItem,
    rng: np.random.Generator,
    use_spatial_bin: Optional[bool] = None,
) -> str:
    """Generate a diverse natural language manipulation command."""
    shape_aliases = {
        "l_bracket": ["l-bracket", "angled bracket", "corner piece"],
        "t_block": ["t-block", "t-shaped part", "tee block"],
        "stepped_wedge": ["stepped wedge", "angled wedge", "sloped block"],
        "dumbbell": ["dumbbell part", "barbell piece", "two-lobed part"],
        "cross_gear": ["cross gear", "four-way part", "cross piece"],
        "jagged_rock": ["jagged rock", "rough polyhedron", "faceted stone"],
        "u_clip": ["u-clip", "channel clip", "c-shaped bracket"],
    }
    verbs = ["pick up", "grab", "pick", "take", "lift"]
    place_verbs = ["place it in", "put it in", "sort it into", "drop it into", "move it to"]

    shape_word = str(rng.choice(shape_aliases.get(item.shape, [item.shape])))
    if rng.random() < 0.25:
        obj_phrase = f"the {item.color} irregular item"
    else:
        obj_phrase = f"the {item.color} {shape_word}"

    _, _, side_label = BIN_SPECS[item.target_bin]
    if use_spatial_bin is None:
        use_spatial_bin = bool(rng.random() < 0.35)
    bin_noun = str(rng.choice(["bin", "tray", "basket"]))
    if use_spatial_bin:
        bin_phrase = f"the {side_label} {bin_noun}"
    else:
        bin_phrase = f"the {item.target_bin} {bin_noun}"

    v1 = str(rng.choice(verbs))
    v2 = str(rng.choice(place_verbs))
    return f"{v1} {obj_phrase} and {v2} {bin_phrase}"


def _convex_hull_mesh(
    points: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute a closed triangular surface mesh for a 3D convex point cloud."""
    from scipy.spatial import ConvexHull

    hull = ConvexHull(points)
    centroid = points.mean(axis=0)
    faces = []
    for simplex in hull.simplices:
        p0, p1, p2 = points[simplex[0]], points[simplex[1]], points[simplex[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        if np.dot(normal, p0 - centroid) < 0:
            faces.append([simplex[0], simplex[2], simplex[1]])
        else:
            faces.append([simplex[0], simplex[1], simplex[2]])
    return points.astype(np.float32), np.asarray(faces, dtype=np.int32)


def _add_irregular_geometry(
    spec: mujoco.MjSpec,
    body: mujoco.MjsBody,
    name_prefix: str,
    shape: str,
    rgba: Sequence[float],
    vis_default: mujoco.MjsDefault,
    col_default: mujoco.MjsDefault,
    rng: np.random.Generator,
    scale: float = 1.0,
) -> float:
    """Attach visual and collision geoms for an irregular item.

    Returns the recommended Z grasp height above the table surface.
    """
    col_rgba = [0.20, 0.75, 0.35, 0.45]

    if shape == "l_bracket":
        # Asymmetric L-shape: main spine along +X, shorter leg along +Y
        parts = [
            ([0.008 * scale, -0.008 * scale, 0.018 * scale], [0.032 * scale, 0.011 * scale, 0.018 * scale]),
            ([-0.014 * scale, 0.012 * scale, 0.018 * scale], [0.011 * scale, 0.022 * scale, 0.018 * scale]),
        ]
        for idx, (pos, size) in enumerate(parts):
            body.add_geom(
                vis_default,
                name=f"{name_prefix}_vis_{idx}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos,
                size=size,
                rgba=rgba,
            )
            body.add_geom(
                col_default,
                name=f"{name_prefix}_col_{idx}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos,
                size=size,
                mass=0.045,
                rgba=col_rgba,
            )
        return 0.018 * scale

    if shape == "t_block":
        parts = [
            ([0.0, 0.0, 0.019 * scale], [0.011 * scale, 0.032 * scale, 0.019 * scale]),
            ([0.020 * scale, 0.0, 0.019 * scale], [0.014 * scale, 0.011 * scale, 0.019 * scale]),
        ]
        for idx, (pos, size) in enumerate(parts):
            body.add_geom(
                vis_default,
                name=f"{name_prefix}_vis_{idx}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos,
                size=size,
                rgba=rgba,
            )
            body.add_geom(
                col_default,
                name=f"{name_prefix}_col_{idx}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos,
                size=size,
                mass=0.045,
                rgba=col_rgba,
            )
        return 0.019 * scale

    if shape == "dumbbell":
        # Two asymmetric lobes connected by a narrow graspable shaft
        body.add_geom(
            vis_default,
            name=f"{name_prefix}_vis_shaft",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[-0.024 * scale, 0.0, 0.017 * scale, 0.024 * scale, 0.0, 0.017 * scale],
            size=[0.009 * scale],
            rgba=rgba,
        )
        body.add_geom(
            col_default,
            name=f"{name_prefix}_col_shaft",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[-0.024 * scale, 0.0, 0.017 * scale, 0.024 * scale, 0.0, 0.017 * scale],
            size=[0.009 * scale],
            mass=0.030,
            rgba=col_rgba,
        )
        for idx, (cx, r_xy, hz) in enumerate([(-0.026, 0.017, 0.017), (0.026, 0.015, 0.019)]):
            body.add_geom(
                vis_default,
                name=f"{name_prefix}_vis_end_{idx}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[cx * scale, 0.0, hz * scale],
                size=[r_xy * scale, hz * scale],
                rgba=rgba,
            )
            body.add_geom(
                col_default,
                name=f"{name_prefix}_col_end_{idx}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[cx * scale, 0.0, hz * scale],
                size=[r_xy * scale, hz * scale],
                mass=0.030,
                rgba=col_rgba,
            )
        return 0.018 * scale

    if shape == "stepped_wedge":
        # Asymmetric faceted polyhedron via procedural ConvexHull mesh
        base_pts = np.array(
            [
                [-0.026, -0.018, 0.000],
                [0.028, -0.016, 0.000],
                [0.022, 0.018, 0.000],
                [-0.024, 0.017, 0.000],
                [-0.022, -0.015, 0.038],
                [0.006, -0.014, 0.042],
                [0.024, -0.012, 0.022],
                [0.018, 0.014, 0.024],
                [-0.018, 0.015, 0.038],
            ],
            dtype=np.float64,
        )
        base_pts[:, :2] += rng.uniform(-0.002, 0.002, size=(len(base_pts), 2))
        base_pts *= scale
        verts, faces = _convex_hull_mesh(base_pts)
        mesh_name = f"{name_prefix}_wedge_mesh"
        spec.add_mesh(
            name=mesh_name,
            uservert=verts.flatten(),
            userface=faces.flatten(),
            maxhullvert=64,
        )
        body.add_geom(
            vis_default,
            name=f"{name_prefix}_vis_wedge",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh_name,
            rgba=rgba,
        )
        body.add_geom(
            col_default,
            name=f"{name_prefix}_col_wedge",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh_name,
            mass=0.085,
            rgba=col_rgba,
        )
        return 0.018 * scale

    if shape == "cross_gear":
        # Unseen shape: 4-arm asymmetric cross / gear piece
        parts = [
            ([0.0, 0.0, 0.018 * scale], [0.032 * scale, 0.010 * scale, 0.018 * scale]),
            ([0.004 * scale, 0.0, 0.018 * scale], [0.010 * scale, 0.030 * scale, 0.018 * scale]),
        ]
        for idx, (pos, size) in enumerate(parts):
            body.add_geom(
                vis_default,
                name=f"{name_prefix}_vis_{idx}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos,
                size=size,
                rgba=rgba,
            )
            body.add_geom(
                col_default,
                name=f"{name_prefix}_col_{idx}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos,
                size=size,
                mass=0.045,
                rgba=col_rgba,
            )
        return 0.018 * scale

    if shape == "u_clip":
        # Unseen shape: asymmetric U-channel clip
        parts = [
            ([-0.018 * scale, 0.0, 0.018 * scale], [0.009 * scale, 0.025 * scale, 0.018 * scale]),
            ([0.004 * scale, -0.016 * scale, 0.018 * scale], [0.020 * scale, 0.008 * scale, 0.018 * scale]),
            ([0.004 * scale, 0.016 * scale, 0.018 * scale], [0.020 * scale, 0.008 * scale, 0.018 * scale]),
        ]
        for idx, (pos, size) in enumerate(parts):
            body.add_geom(
                vis_default,
                name=f"{name_prefix}_vis_{idx}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos,
                size=size,
                rgba=rgba,
            )
            body.add_geom(
                col_default,
                name=f"{name_prefix}_col_{idx}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos,
                size=size,
                mass=0.030,
                rgba=col_rgba,
            )
        return 0.018 * scale

    # Unseen shape fallback: jagged_rock (faceted randomized convex polyhedron)
    angles = np.linspace(0, 2 * np.pi, 7, endpoint=False)
    bottom_ring = np.stack(
        [
            0.023 * np.cos(angles) * rng.uniform(0.85, 1.15, size=len(angles)),
            0.017 * np.sin(angles) * rng.uniform(0.85, 1.15, size=len(angles)),
            np.zeros_like(angles),
        ],
        axis=1,
    )
    mid_ring = np.stack(
        [
            0.021 * np.cos(angles + 0.3) * rng.uniform(0.80, 1.15, size=len(angles)),
            0.016 * np.sin(angles + 0.3) * rng.uniform(0.80, 1.15, size=len(angles)),
            np.full_like(angles, 0.026) * rng.uniform(0.85, 1.15, size=len(angles)),
        ],
        axis=1,
    )
    top_pts = np.array(
        [
            [rng.uniform(-0.008, 0.008), rng.uniform(-0.006, 0.006), 0.041],
            [rng.uniform(-0.010, 0.010), rng.uniform(-0.006, 0.006), 0.038],
        ]
    )
    pts = np.vstack([bottom_ring, mid_ring, top_pts]) * scale
    verts, faces = _convex_hull_mesh(pts)
    mesh_name = f"{name_prefix}_rock_mesh"
    spec.add_mesh(
        name=mesh_name,
        uservert=verts.flatten(),
        userface=faces.flatten(),
        maxhullvert=64,
    )
    body.add_geom(
        vis_default,
        name=f"{name_prefix}_vis_rock",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=mesh_name,
        rgba=rgba,
    )
    body.add_geom(
        col_default,
        name=f"{name_prefix}_col_rock",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=mesh_name,
        mass=0.090,
        rgba=col_rgba,
    )
    return 0.018 * scale


def _add_sorting_bin(
    world: mujoco.MjsBody,
    name: str,
    pos_xy: Tuple[float, float],
    rgb: Tuple[float, float, float],
    vis_default: mujoco.MjsDefault,
    col_default: mujoco.MjsDefault,
) -> None:
    """Create a hollow 5-wall sorting bin at tabletop z=0."""
    bx, by = pos_xy
    bin_body = world.add_body(name=name, pos=[bx, by, 0.0])
    hx, hy, wall_h, t = 0.090, 0.090, 0.052, 0.006
    wall_rgba = [rgb[0], rgb[1], rgb[2], 1.0]
    floor_rgba = [rgb[0] * 0.55, rgb[1] * 0.55, rgb[2] * 0.55, 1.0]
    col_rgba = [0.25, 0.55, 0.90, 0.45]

    panels = [
        ("floor", [0.0, 0.0, 0.003], [hx, hy, 0.003], floor_rgba),
        ("front", [hx - t, 0.0, wall_h / 2], [t, hy, wall_h / 2], wall_rgba),
        ("back", [-hx + t, 0.0, wall_h / 2], [t, hy, wall_h / 2], wall_rgba),
        ("left", [0.0, hy - t, wall_h / 2], [hx - 2 * t, t, wall_h / 2], wall_rgba),
        ("right", [0.0, -hy + t, wall_h / 2], [hx - 2 * t, t, wall_h / 2], wall_rgba),
    ]
    for pname, ppos, psize, prgba in panels:
        bin_body.add_geom(
            vis_default,
            name=f"{name}_{pname}_vis",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=ppos,
            size=psize,
            rgba=prgba,
        )
        bin_body.add_geom(
            col_default,
            name=f"{name}_{pname}_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=ppos,
            size=psize,
            rgba=col_rgba,
        )

    bin_body.add_site(
        name=f"{name}_target_site",
        group=4,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.025],
        size=[hx - 2 * t, hy - 2 * t, 0.020],
        rgba=[rgb[0], rgb[1], rgb[2], 0.25],
    )


def _build_6dof_arm(
    spec: mujoco.MjSpec,
    vis_default: mujoco.MjsDefault,
    arm_col_default: mujoco.MjsDefault,
    pad_col_default: mujoco.MjsDefault,
) -> None:
    """Attach the 6-DOF articulated arm + parallel-jaw gripper + wrist camera."""
    world = spec.worldbody

    dark_metal = [0.18, 0.20, 0.23, 1.0]
    light_alloy = [0.76, 0.78, 0.82, 1.0]
    accent_orange = [0.92, 0.42, 0.12, 1.0]
    pad_rubber = [0.12, 0.12, 0.14, 1.0]
    col_vis_rgba = [0.20, 0.75, 0.35, 0.40]

    base = world.add_body(name="arm_base", pos=[0.0, 0.0, 0.0])
    base.add_geom(
        vis_default,
        name="arm_base_vis",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.040],
        size=[0.068, 0.040],
        rgba=dark_metal,
    )
    base.add_geom(
        arm_col_default,
        name="arm_base_col",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.040],
        size=[0.068, 0.040],
        mass=1.8,
        rgba=col_vis_rgba,
    )

    # J1: Waist Yaw (Z)
    l1 = base.add_body(name="link_1", pos=[0.0, 0.0, 0.080])
    l1.add_joint(
        name="joint_1_waist",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0, 0, 1],
        range=[-3.14159, 3.14159],
    )
    l1.add_geom(
        vis_default,
        name="link_1_vis",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.040],
        size=[0.048, 0.040],
        rgba=light_alloy,
    )
    l1.add_geom(
        arm_col_default,
        name="link_1_col",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.040],
        size=[0.048, 0.040],
        mass=1.0,
        rgba=col_vis_rgba,
    )

    # J2: Shoulder Pitch (Y)
    l2 = l1.add_body(name="link_2", pos=[0.0, 0.0, 0.080])
    l2.add_joint(
        name="joint_2_shoulder",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0, 1, 0],
        range=[-1.65, 2.05],
    )
    l2.add_geom(
        vis_default,
        name="link_2_joint_vis",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        fromto=[0.0, -0.042, 0.0, 0.0, 0.042, 0.0],
        size=[0.038],
        rgba=accent_orange,
    )
    l2.add_geom(
        vis_default,
        name="link_2_vis",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.0, 0.0, 0.0, 0.340],
        size=[0.034],
        rgba=light_alloy,
    )
    l2.add_geom(
        arm_col_default,
        name="link_2_col",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.02, 0.0, 0.0, 0.320],
        size=[0.034],
        mass=1.2,
        rgba=col_vis_rgba,
    )

    # J3: Elbow Pitch (Y)
    l3 = l2.add_body(name="link_3", pos=[0.0, 0.0, 0.340])
    l3.add_joint(
        name="joint_3_elbow",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0, 1, 0],
        range=[-2.35, 2.35],
    )
    l3.add_geom(
        vis_default,
        name="link_3_joint_vis",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        fromto=[0.0, -0.036, 0.0, 0.0, 0.036, 0.0],
        size=[0.032],
        rgba=accent_orange,
    )
    l3.add_geom(
        vis_default,
        name="link_3_vis",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.0, 0.0, 0.0, 0.300],
        size=[0.028],
        rgba=light_alloy,
    )
    l3.add_geom(
        arm_col_default,
        name="link_3_col",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.02, 0.0, 0.0, 0.280],
        size=[0.028],
        mass=0.9,
        rgba=col_vis_rgba,
    )

    # J4: Wrist Pitch (Y)
    l4 = l3.add_body(name="link_4", pos=[0.0, 0.0, 0.300])
    l4.add_joint(
        name="joint_4_wrist_pitch",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0, 1, 0],
        range=[-2.60, 2.60],
    )
    l4.add_geom(
        vis_default,
        name="link_4_vis",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.0, 0.0, 0.0, 0.055],
        size=[0.024],
        rgba=dark_metal,
    )
    l4.add_geom(
        arm_col_default,
        name="link_4_col",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.01, 0.0, 0.0, 0.045],
        size=[0.024],
        mass=0.35,
        rgba=col_vis_rgba,
    )

    # J5: Wrist Roll / Tilt (X) - orthogonal to J4 & J6 for singularity-free top-down grasps
    l5 = l4.add_body(name="link_5", pos=[0.0, 0.0, 0.055])
    l5.add_joint(
        name="joint_5_wrist_roll",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[1, 0, 0],
        range=[-2.20, 2.20],
    )
    l5.add_geom(
        vis_default,
        name="link_5_vis",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.0, 0.0, 0.0, 0.045],
        size=[0.021],
        rgba=accent_orange,
    )
    l5.add_geom(
        arm_col_default,
        name="link_5_col",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.01, 0.0, 0.0, 0.035],
        size=[0.021],
        mass=0.25,
        rgba=col_vis_rgba,
    )

    # J6: Tool Flange Yaw (Z) + Parallel-Jaw Gripper + Wrist Camera
    l6 = l5.add_body(name="link_6", pos=[0.0, 0.0, 0.045])
    l6.add_joint(
        name="joint_6_flange_yaw",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0, 0, 1],
        range=[-3.14159, 3.14159],
    )
    l6.add_geom(
        vis_default,
        name="gripper_palm_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.015],
        size=[0.022, 0.054, 0.015],
        rgba=dark_metal,
    )
    l6.add_geom(
        arm_col_default,
        name="gripper_palm_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.015],
        size=[0.022, 0.054, 0.015],
        mass=0.25,
        rgba=col_vis_rgba,
    )

    # Wrist-mounted RGB-D camera: -Z_cam points along +Z of link_6 (down toward grasp_site)
    l6.add_geom(
        vis_default,
        name="wrist_cam_housing",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.036, 0.0, 0.018],
        size=[0.012, 0.022, 0.010],
        rgba=[0.1, 0.1, 0.12, 1.0],
    )
    l6.add_camera(
        name="wrist_cam",
        pos=[0.042, 0.0, 0.030],
        xyaxes=[0, 1, 0, 0.8854, 0, 0.4648],  # Angled ~27.7 deg inward to center grasp_site/fingertips
        fovy=68.0,
    )

    # Grasp TCP site centered between finger pads
    l6.add_site(
        name="grasp_site",
        group=4,
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, 0.090],
        size=[0.008],
        rgba=[0.95, 0.25, 0.25, 0.45],
    )

    # Parallel-jaw fingers sliding along +/- Y
    for side, sign, jname in (
        ("left", 1.0, "joint_finger_left"),
        ("right", -1.0, "joint_finger_right"),
    ):
        fbody = l6.add_body(name=f"finger_{side}", pos=[0.0, sign * 0.006, 0.030])
        fbody.add_joint(
            name=jname,
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[0, sign, 0],
            range=[0.0, 0.042],
            damping=[2.0, 2.0, 2.0],
            armature=0.005,
        )
        fbody.add_geom(
            vis_default,
            name=f"finger_{side}_vis",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.040],
            size=[0.015, 0.006, 0.040],
            rgba=pad_rubber,
        )
        fbody.add_geom(
            pad_col_default,
            name=f"finger_{side}_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.040],
            size=[0.015, 0.006, 0.040],
            mass=0.05,
            rgba=[0.90, 0.80, 0.15, 0.55],
        )

    # Actuators: 6 arm position servos + 2 gripper position servos
    arm_configs = [
        ("act_j1", "joint_1_waist", 260.0, [-80.0, 80.0], [-3.14159, 3.14159]),
        ("act_j2", "joint_2_shoulder", 320.0, [-100.0, 100.0], [-1.65, 2.05]),
        ("act_j3", "joint_3_elbow", 260.0, [-80.0, 80.0], [-2.35, 2.35]),
        ("act_j4", "joint_4_wrist_pitch", 160.0, [-50.0, 50.0], [-2.60, 2.60]),
        ("act_j5", "joint_5_wrist_roll", 120.0, [-40.0, 40.0], [-2.20, 2.20]),
        ("act_j6", "joint_6_flange_yaw", 100.0, [-30.0, 30.0], [-3.14159, 3.14159]),
    ]
    for aname, jname, kp, frange, crange in arm_configs:
        act = spec.add_actuator(
            name=aname,
            target=jname,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
        )
        act.set_to_position(kp=kp, dampratio=1.0)
        act.forcelimited = True
        act.forcerange = frange
        act.ctrllimited = True
        act.ctrlrange = crange

    for aname, jname in (
        ("act_finger_left", "joint_finger_left"),
        ("act_finger_right", "joint_finger_right"),
    ):
        act = spec.add_actuator(
            name=aname,
            target=jname,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
        )
        act.set_to_position(kp=120.0, dampratio=1.0)
        act.forcelimited = True
        act.forcerange = [-35.0, 35.0]
        act.ctrllimited = True
        act.ctrlrange = [0.0, 0.042]

    # Exclude adjacent arm links from self-collision
    pairs = [
        ("arm_base", "link_1"),
        ("link_1", "link_2"),
        ("link_2", "link_3"),
        ("link_3", "link_4"),
        ("link_4", "link_5"),
        ("link_5", "link_6"),
        ("link_6", "finger_left"),
        ("link_6", "finger_right"),
    ]
    for b1, b2 in pairs:
        spec.add_exclude(bodyname1=b1, bodyname2=b2)


def build_scene_spec(
    seed: int = 0,
    num_items: int = 3,
    use_unseen_shapes: bool = False,
    target_index: Optional[int] = None,
    object_scale: float = 1.0,
    camera_res: Tuple[int, int] = (240, 320),
) -> Tuple[mujoco.MjSpec, SceneMeta]:
    """Build a complete MuJoCo MjSpec for 6-DOF VLA pick-sort-and-place.

    Args:
        seed: Random seed controlling item spawns, shapes, colors, and command.
        num_items: Number of distinct colored irregular objects to spawn (1..3).
        use_unseen_shapes: If True, sample from held-out UNSEEN_SHAPES catalog.
        target_index: Optional index in spawned items to select as task target.
        object_scale: Scale multiplier for irregular item dimensions.
        camera_res: (height, width) offscreen framebuffer size.

    Returns:
        Tuple of (compiled-ready MjSpec, SceneMeta).
    """
    rng = np.random.default_rng(seed)
    num_items = int(np.clip(num_items, 1, 3))

    spec = mujoco.MjSpec()
    spec.modelname = "vla_6dof_sorting"
    spec.compiler.degree = False

    # Baseline physics tuning (mujoco-spec-editing)
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.solmix = mujoco.mjtSolMix.mjSOLMIX_SERIES
    spec.option.impratio = 10.0
    spec.option.fricmix = mujoco.mjtFricMix.mjFRICMIX_GEOMETRIC

    # Offscreen framebuffer sizing & default camera
    off_h, off_w = camera_res
    spec.visual.global_.offwidth = max(640, off_w)
    spec.visual.global_.offheight = max(480, off_h)
    spec.visual.global_.azimuth = 140.0
    spec.visual.global_.elevation = -28.0
    spec.visual.headlight.diffuse = [0.55, 0.55, 0.55]
    spec.visual.headlight.ambient = [0.28, 0.28, 0.28]
    spec.visual.headlight.specular = [0.15, 0.15, 0.15]

    spec.default.geom.solref = [0.005, 1.0]
    spec.default.joint.armature = 0.01
    spec.default.joint.damping = [0.5, 0.5, 0.5]

    # Default classes separating visual (group 2) and collision (group 3)
    vis_default = spec.add_default("visual", spec.default)
    vis_default.geom.group = 2
    vis_default.geom.contype = 0
    vis_default.geom.conaffinity = 0
    vis_default.geom.density = 0.0
    vis_default.geom.mass = 0.0

    col_default = spec.add_default("collision", spec.default)
    col_default.geom.group = 3
    col_default.geom.contype = 1
    col_default.geom.conaffinity = 1
    col_default.geom.condim = 4
    col_default.geom.friction = [0.95, 0.02, 0.002]
    col_default.geom.solref = [0.004, 1.0]
    col_default.geom.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

    pad_col_default = spec.add_default("gripper_pad", col_default)
    pad_col_default.geom.condim = 4
    pad_col_default.geom.friction = [1.6, 0.03, 0.003]
    pad_col_default.geom.solref = [0.004, 1.0]

    # Skybox & tabletop checker material
    spec.add_texture(
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.28, 0.36, 0.48],
        rgb2=[0.08, 0.10, 0.14],
        width=256,
        height=1024,
    )
    spec.add_texture(
        name="table_grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.78, 0.76, 0.72],
        rgb2=[0.70, 0.68, 0.64],
        width=256,
        height=256,
    )
    table_mat = spec.add_material(
        name="table_mat",
        texrepeat=[8, 8],
        texuniform=True,
        reflectance=0.05,
    )
    table_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "table_grid"

    world = spec.worldbody

    # Primary & fill lights (randomized during domain randomization)
    world.add_light(
        name="key_light",
        pos=[0.35, 0.25, 1.6],
        dir=[-0.15, -0.15, -1.0],
        diffuse=[0.75, 0.75, 0.72],
        specular=[0.25, 0.25, 0.25],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    world.add_light(
        name="fill_light",
        pos=[-0.4, -0.5, 1.2],
        dir=[0.3, 0.3, -0.8],
        diffuse=[0.30, 0.32, 0.36],
        specular=[0.05, 0.05, 0.05],
        castshadow=False,
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )

    # Workbench tabletop at z=0.0
    world.add_geom(
        vis_default,
        name="tabletop_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.26, 0.0, -0.025],
        size=[0.48, 0.56, 0.025],
        material="table_mat",
    )
    world.add_geom(
        col_default,
        name="tabletop_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.26, 0.0, -0.025],
        size=[0.48, 0.56, 0.025],
        rgba=[0.5, 0.5, 0.5, 0.35],
    )

    # Overhead & side RGB-D cameras
    # Overhead camera centered over pick zone + bins, looking straight down (-Z_cam = -Z_world)
    world.add_camera(
        name="overhead_cam",
        pos=[0.32, 0.0, 0.92],
        xyaxes=[0, -1, 0, 1, 0, 0],  # +X_img = -Y_world (right from robot view), +Y_img = +X_world (forward)
        fovy=54.0,
    )
    world.add_camera(
        name="front_cam",
        pos=[0.85, 0.0, 0.55],
        xyaxes=[0, 1, 0, -0.55, 0, 0.835],
        fovy=48.0,
    )

    # Build 6-DOF robot arm
    _build_6dof_arm(spec, vis_default, col_default, pad_col_default)

    # Build 3 hollow sorting bins
    for b_color, (bx, by, _) in BIN_SPECS.items():
        _add_sorting_bin(
            world=world,
            name=f"bin_{b_color}",
            pos_xy=(bx, by),
            rgb=COLOR_PALETTE[b_color],
            vis_default=vis_default,
            col_default=col_default,
        )

    # Sample distinct colors & shapes for irregular items in pick zone
    colors = list(COLOR_PALETTE.keys())
    rng.shuffle(colors)
    chosen_colors = colors[:num_items]

    shape_pool = UNSEEN_SHAPES if use_unseen_shapes else TRAIN_SHAPES
    chosen_shapes = [str(rng.choice(shape_pool)) for _ in range(num_items)]

    # Rejection-sample well-separated (x, y) spawn positions in pick zone
    spawn_xys: List[Tuple[float, float]] = []
    min_sep = 0.095
    for _ in range(num_items):
        for _attempt in range(100):
            x = float(rng.uniform(*PICK_X_RANGE))
            y = float(rng.uniform(*PICK_Y_RANGE))
            if all(np.hypot(x - ox, y - oy) >= min_sep for ox, oy in spawn_xys):
                spawn_xys.append((x, y))
                break
        else:
            idx = len(spawn_xys)
            spawn_xys.append((0.29, -0.11 + 0.11 * idx))

    items: List[SpawnedItem] = []
    for idx, (color, shape, (sx, sy)) in enumerate(
        zip(chosen_colors, chosen_shapes, spawn_xys)
    ):
        yaw = float(rng.uniform(-np.pi, np.pi))
        quat = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
        bname = f"item_{idx}_{color}_{shape}"
        jname = f"{bname}_free"
        rgb = COLOR_PALETTE[color]

        body = world.add_body(name=bname, pos=[sx, sy, 0.002], quat=quat)
        body.add_freejoint(name=jname)
        grasp_h = _add_irregular_geometry(
            spec=spec,
            body=body,
            name_prefix=bname,
            shape=shape,
            rgba=[rgb[0], rgb[1], rgb[2], 1.0],
            vis_default=vis_default,
            col_default=col_default,
            rng=rng,
            scale=object_scale,
        )
        items.append(
            SpawnedItem(
                body_name=bname,
                joint_name=jname,
                color=color,
                shape=shape,
                target_bin=color,
                spawn_pos=(sx, sy, 0.002),
                spawn_yaw=yaw,
                grasp_height=grasp_h,
            )
        )

    t_idx = int(rng.integers(0, len(items))) if target_index is None else int(target_index) % len(items)
    target_item = items[t_idx]
    instruction = build_instruction(target_item, rng)

    # Set initial home keyframe so resets start smoothly at Q_HOME with open gripper
    qpos0 = [float(x) for x in Q_HOME] + [GRIPPER_OPEN, GRIPPER_OPEN]
    for it in items:
        yaw = it.spawn_yaw
        qpos0.extend([
            it.spawn_pos[0],
            it.spawn_pos[1],
            it.spawn_pos[2],
            float(np.cos(yaw / 2.0)),
            0.0,
            0.0,
            float(np.sin(yaw / 2.0)),
        ])
    ctrl0 = [float(x) for x in Q_HOME] + [GRIPPER_OPEN, GRIPPER_OPEN]
    spec.add_key(name="home", qpos=qpos0, ctrl=ctrl0)

    meta = SceneMeta(
        items=items,
        target_item=target_item,
        instruction=instruction,
    )
    return spec, meta
