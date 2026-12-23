"""Unit tests for 6-DOF ArmIKSolver and scene kinematics."""

import numpy as np
import pytest

from vla_arm.kinematics import ArmIKSolver, make_topdown_pose
from vla_arm.scene_builder import BIN_SPECS, Q_HOME, build_scene_spec


def test_ik_converges_across_pick_zone_and_bins():
    spec, meta = build_scene_spec(seed=12, num_items=3)
    model = spec.compile()
    ik = ArmIKSolver(model)

    targets = [
        (0.28, 0.0, 0.22, 0.0),
        (0.25, -0.14, 0.02, -0.8),
        (0.34, 0.15, 0.02, 1.1),
    ]
    for it in meta.items:
        targets.append((it.spawn_pos[0], it.spawn_pos[1], it.grasp_height, it.spawn_yaw))
    for _, (bx, by, _) in BIN_SPECS.items():
        targets.append((bx, by, 0.12, 0.0))

    for x, y, z, yaw in targets:
        p_des, r_des = make_topdown_pose(x, y, z, yaw)
        res = ik.solve(p_des, r_des, q_seed=Q_HOME)
        assert res.converged, f"Failed for ({x}, {y}, {z}, {yaw}): {res}"
        assert res.pos_err_m <= 1.5e-3
        assert res.rot_err_rad <= 2.0e-2
        assert np.all(res.q >= ik.q_min - 1e-6)
        assert np.all(res.q <= ik.q_max + 1e-6)


def test_fk_matches_ik_solution():
    spec, _ = build_scene_spec(seed=3, num_items=2)
    model = spec.compile()
    ik = ArmIKSolver(model)
    p_des, r_des = make_topdown_pose(0.31, -0.09, 0.06, 0.45)
    res = ik.solve(p_des, r_des)
    p_fk, r_fk = ik.fk(res.q)
    assert np.linalg.norm(p_fk - p_des) < 1.5e-3
    assert np.allclose(r_fk[:, 2], [0.0, 0.0, -1.0], atol=2e-2)
