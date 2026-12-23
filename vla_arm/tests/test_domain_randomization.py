"""Unit tests for sim-to-real DomainRandomizer and lighting presets."""

import numpy as np

from vla_arm.domain_randomization import DomainRandomizer
from vla_arm.scene_builder import build_scene_spec


def test_lighting_randomization_changes_lights_and_headlight():
    spec, meta = build_scene_spec(seed=5, num_items=3)
    model = spec.compile()
    orig_diffuse = model.light_diffuse.copy()
    orig_head = model.vis.headlight.ambient.copy()

    dr = DomainRandomizer(seed=99)
    snap = dr.randomize_scene_lighting(model, extreme=True)
    assert snap.preset == "random_extreme"
    assert not np.allclose(model.light_diffuse, orig_diffuse)
    assert not np.allclose(model.vis.headlight.ambient, orig_head)

    rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
    depth = np.full((64, 64), 0.75, dtype=np.float32)
    rgb_aug, depth_aug = dr.augment_rgbd(rgb, depth, snap)
    assert rgb_aug.dtype == np.uint8 and rgb_aug.shape == (64, 64, 3)
    assert depth_aug.dtype == np.float32 and depth_aug.shape == (64, 64)
    assert np.any(rgb_aug != rgb)
    assert np.any(depth_aug != depth)


def test_unseen_shapes_catalog_differs_from_train_shapes():
    _, meta_train = build_scene_spec(seed=10, num_items=3, use_unseen_shapes=False)
    _, meta_unseen = build_scene_spec(seed=10, num_items=3, use_unseen_shapes=True)
    train_shapes = {it.shape for it in meta_train.items}
    unseen_shapes = {it.shape for it in meta_unseen.items}
    assert train_shapes.isdisjoint(unseen_shapes)
