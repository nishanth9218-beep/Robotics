"""Unit tests for LanguageTokenizer, PointCloudVLA, and TemporalEnsembler."""

import numpy as np
import torch

from vla_arm.env import rot6d_to_rotmat, rotmat_to_rot6d
from vla_arm.model import LanguageTokenizer, PointCloudVLA, TemporalEnsembler


def test_vla_forward_train_and_inference():
    tok = LanguageTokenizer(max_len=16)
    ids, mask = tok.encode_batch(
        [
            "pick up the red l-bracket and place it in the red bin",
            "sort the blue jagged rock into the right tray",
        ],
        device=torch.device("cpu"),
    )
    assert ids.shape == (2, 16)
    assert mask.shape == (2, 16)

    model = PointCloudVLA(chunk_size=12, d_model=128)
    oh = torch.rand(2, 3, 96, 128)
    wr = torch.rand(2, 3, 96, 128)
    pcd = torch.rand(2, 64, 6)
    prop = torch.randn(2, 16)
    act_gt = torch.randn(2, 12, 10)
    act_gt[:, :, 9] = torch.rand(2, 12)

    out_train = model(oh, wr, pcd, prop, ids, mask, action_chunk=act_gt)
    assert out_train["actions"].shape == (2, 12, 10)
    assert out_train["mu"].shape == (2, 32)
    assert torch.all((out_train["actions"][:, :, 9] >= 0.0) & (out_train["actions"][:, :, 9] <= 1.0))

    out_eval = model(oh, wr, pcd, prop, ids, mask, action_chunk=None)
    assert out_eval["actions"].shape == (2, 12, 10)


def test_rot6d_orthonormal_roundtrip():
    ang = 0.73
    R = np.array(
        [
            [-np.cos(ang), -np.sin(ang), 0.0],
            [-np.sin(ang), np.cos(ang), 0.0],
            [0.0, 0.0, -1.0],
        ]
    )
    r6 = rotmat_to_rot6d(R)
    R_rec = rot6d_to_rotmat(r6 + np.array([0.05, -0.02, 0.01, 0.03, 0.02, -0.01]))
    assert np.allclose(R_rec @ R_rec.T, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(R_rec), 1.0, atol=1e-6)


def test_temporal_ensembler():
    ens = TemporalEnsembler(chunk_size=4, action_dim=10, k=0.25)
    c1 = np.ones((4, 10), dtype=np.float32) * 1.0
    c2 = np.ones((4, 10), dtype=np.float32) * 2.0
    a1 = ens.update(c1)
    a2 = ens.update(c2)
    assert np.allclose(a1, 1.0)
    assert np.all((a2 > 1.0) & (a2 < 2.0))
