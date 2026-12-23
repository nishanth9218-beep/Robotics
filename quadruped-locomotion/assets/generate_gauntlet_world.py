"""Generate MuJoCo simulation worlds for training and the multi-hazard gauntlet."""
from __future__ import annotations

import pathlib
import random
import xml.etree.ElementTree as ET


ASSETS_DIR = pathlib.Path(__file__).resolve().parent


def _indent(elem: ET.Element, level: int = 0) -> None:
    i = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = i + "  "
        if not elem.tail or not elem.tail.strip():
            elem.tail = i
        for child in elem:
            _indent(child, level + 1)
        if not elem.tail or not elem.tail.strip():
            elem.tail = i
    elif level and (not elem.tail or not elem.tail.strip()):
        elem.tail = i


def build_flat_world(out_path: pathlib.Path) -> None:
    root = ET.Element("mujoco", {"model": "quadruped_flat_world"})
    ET.SubElement(root, "include", {"file": "quadruped_12dof.xml"})

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", {"diffuse": "0.6 0.6 0.6", "ambient": "0.25 0.25 0.25"})
    ET.SubElement(visual, "map", {"znear": "0.02", "zfar": "50"})

    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "grid_tex",
            "type": "2d",
            "builtin": "checker",
            "rgb1": "0.18 0.21 0.25",
            "rgb2": "0.24 0.28 0.33",
            "width": "512",
            "height": "512",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {
            "name": "ground_mat",
            "texture": "grid_tex",
            "texrepeat": "30 30",
            "reflectance": "0.08",
        },
    )

    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(
        worldbody,
        "light",
        {"pos": "0 0 6", "dir": "0 0 -1", "diffuse": "0.85 0.85 0.85", "castshadow": "true"},
    )
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "floor",
            "type": "plane",
            "pos": "0 0 0",
            "size": "40 40 0.1",
            "material": "ground_mat",
            "contype": "2",
            "conaffinity": "1",
            "friction": "0.85 0.005 0.0001",
            "condim": "3",
        },
    )

    _indent(root)
    ET.ElementTree(root).write(out_path, encoding="unicode", xml_declaration=True)


def build_gauntlet_world(out_path: pathlib.Path, seed: int = 42) -> None:
    rng = random.Random(seed)
    root = ET.Element("mujoco", {"model": "quadruped_gauntlet_world"})
    ET.SubElement(root, "include", {"file": "quadruped_12dof.xml"})

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", {"diffuse": "0.55 0.55 0.55", "ambient": "0.25 0.25 0.25"})
    ET.SubElement(visual, "map", {"znear": "0.02", "zfar": "60"})

    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "grid_tex",
            "type": "2d",
            "builtin": "checker",
            "rgb1": "0.18 0.21 0.25",
            "rgb2": "0.24 0.28 0.33",
            "width": "512",
            "height": "512",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {
            "name": "ground_mat",
            "texture": "grid_tex",
            "texrepeat": "40 40",
            "reflectance": "0.05",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "oil_mat", "rgba": "0.85 0.68 0.08 0.92", "specular": "1.0", "shininess": "0.95"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "stair_mat", "rgba": "0.35 0.40 0.48 1.0"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "rubble_mat", "rgba": "0.42 0.36 0.30 1.0"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "ramp_mat", "rgba": "0.28 0.46 0.40 1.0"},
    )

    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(
        worldbody,
        "light",
        {"pos": "6 0 8", "dir": "-0.2 0 -1", "diffuse": "0.9 0.9 0.9", "castshadow": "true"},
    )
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "floor",
            "type": "plane",
            "pos": "0 0 0",
            "size": "50 50 0.1",
            "material": "ground_mat",
            "contype": "2",
            "conaffinity": "1",
            "friction": "0.85 0.005 0.0001",
            "condim": "3",
        },
    )

    def add_box(name: str, pos: tuple[float, float, float], size: tuple[float, float, float],
                material: str, friction: str = "0.85 0.005 0.0001", euler: str | None = None) -> None:
        attrs = {
            "name": name,
            "type": "box",
            "pos": f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}",
            "size": f"{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}",
            "material": material,
            "contype": "2",
            "conaffinity": "1",
            "friction": friction,
            "condim": "3",
            "priority": "2",
        }
        if euler is not None:
            attrs["euler"] = euler
        ET.SubElement(worldbody, "geom", attrs)

    # Zone 1: Slippery oil slick (x in [1.2, 3.4], friction = 0.08)
    add_box(
        "oil_slick_1",
        pos=(2.30, 0.0, 0.002),
        size=(1.10, 1.40, 0.002),
        material="oil_mat",
        friction="0.08 0.002 0.0001",
    )

    # Zone 2: Ascending & descending stairs (x in [4.0, 8.2])
    num_steps = 5
    step_run = 0.34
    step_rise = 0.075
    start_x = 4.0
    for i in range(num_steps):
        h = (i + 1) * step_rise
        cx = start_x + (i + 0.5) * step_run
        add_box(
            f"stair_up_{i}",
            pos=(cx, 0.0, h * 0.5),
            size=(step_run * 0.5, 1.40, h * 0.5),
            material="stair_mat",
        )
    plat_x = start_x + num_steps * step_run + 0.45
    plat_h = num_steps * step_rise
    add_box(
        "stair_plateau",
        pos=(plat_x, 0.0, plat_h * 0.5),
        size=(0.45, 1.40, plat_h * 0.5),
        material="stair_mat",
    )
    down_start = plat_x + 0.45
    for i in range(num_steps):
        h = (num_steps - i - 1) * step_rise
        if h <= 0.001:
            continue
        cx = down_start + (i + 0.5) * step_run
        add_box(
            f"stair_down_{i}",
            pos=(cx, 0.0, h * 0.5),
            size=(step_run * 0.5, 1.40, h * 0.5),
            material="stair_mat",
        )

    # Zone 3: Rubble field (x in [8.5, 12.2])
    for idx in range(42):
        rx = rng.uniform(8.5, 12.2)
        ry = rng.uniform(-1.15, 1.15)
        sx = rng.uniform(0.08, 0.18)
        sy = rng.uniform(0.08, 0.18)
        sz = rng.uniform(0.015, 0.042)
        yaw = rng.uniform(-0.8, 0.8)
        roll = rng.uniform(-0.15, 0.15)
        pitch = rng.uniform(-0.15, 0.15)
        fric = "0.55 0.005 0.0001" if idx % 4 != 0 else "0.18 0.004 0.0001"
        add_box(
            f"rubble_{idx}",
            pos=(rx, ry, sz * 0.65),
            size=(sx, sy, sz),
            material="rubble_mat",
            friction=fric,
            euler=f"{roll:.3f} {pitch:.3f} {yaw:.3f}",
        )

    # Zone 4: Sloped ramp up & down (x in [12.8, 16.4], 12 deg incline)
    add_box(
        "ramp_up",
        pos=(13.7, 0.0, 0.14),
        size=(0.95, 1.40, 0.04),
        material="ramp_mat",
        euler="0 -0.20 0",
    )
    add_box(
        "ramp_down",
        pos=(15.5, 0.0, 0.14),
        size=(0.95, 1.40, 0.04),
        material="ramp_mat",
        euler="0 0.20 0",
    )

    _indent(root)
    ET.ElementTree(root).write(out_path, encoding="unicode", xml_declaration=True)


def main() -> None:
    build_flat_world(ASSETS_DIR / "world_flat.xml")
    build_gauntlet_world(ASSETS_DIR / "world_gauntlet.xml")
    print(f"Generated {ASSETS_DIR / 'world_flat.xml'} and {ASSETS_DIR / 'world_gauntlet.xml'}")


if __name__ == "__main__":
    main()
