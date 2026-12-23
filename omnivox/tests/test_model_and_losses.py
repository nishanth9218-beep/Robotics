import torch

from omnivox.config import OmniVoxConfig, VoxelGridSpec
from omnivox.data.datasets import IDDUnstructuredDataset, Occ3DNuScenesDataset
from omnivox.data.taxonomy import CLASS_TO_ID, build_class_weight_tensor
from omnivox.losses.occupancy_loss import OmniVoxCriterion
from omnivox.models.omnivox_net import OmniVoxNet


def _tiny_cfg() -> OmniVoxConfig:
    return OmniVoxConfig(
        image_height=64,
        image_width=176,
        voxel_grid=VoxelGridSpec(nx=24, ny=24, nz=4),
        base_channels=16,
        feat_channels=24,
        voxel_hidden_channels=24,
        traj_embed_dim=32,
    )


def test_datasets_produce_structured_and_unstructured_samples():
    cfg = _tiny_cfg()
    occ_ds = Occ3DNuScenesDataset(cfg, num_synthetic=4)
    idd_ds = IDDUnstructuredDataset(cfg, num_synthetic=6)

    s_occ = occ_ds[0]
    assert s_occ["images"].shape == (6, 3, 64, 176)
    assert s_occ["occ_gt"].shape == (4, 24, 24)
    assert s_occ["traj_gt"].shape == (6, 2)

    # Verify unstructured edge-case classes appear across IDD synthetic set
    seen_classes = set()
    for i in range(len(idd_ds)):
        seen_classes.update(idd_ds[i]["occ_gt"].unique().tolist())
    assert CLASS_TO_ID["unmarked_road_edge"] in seen_classes
    assert (
        CLASS_TO_ID["auto_rickshaw"] in seen_classes
        or CLASS_TO_ID["livestock_animal"] in seen_classes
        or CLASS_TO_ID["construction_barrier"] in seen_classes
    )


def test_omnivox_forward_backward_and_loss_decreases():
    torch.manual_seed(42)
    cfg = _tiny_cfg()
    model = OmniVoxNet(cfg)
    ds = IDDUnstructuredDataset(cfg, num_synthetic=2)
    sample = ds[0]

    imgs = sample["images"].unsqueeze(0)
    proj = sample["ego2feat"].unsqueeze(0)
    ego_state = sample["ego_state"].unsqueeze(0)
    occ_gt = sample["occ_gt"].unsqueeze(0)
    flow_gt = sample["flow_gt"].unsqueeze(0)
    traj_gt = sample["traj_gt"].unsqueeze(0)

    weights = build_class_weight_tensor({"auto_rickshaw": 3.5, "livestock_animal": 4.5})
    crit = OmniVoxCriterion(class_weights=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    losses = []
    for _ in range(4):
        opt.zero_grad()
        out = model(imgs, proj, ego_state)
        assert out.occ_logits.shape == (1, cfg.num_classes, 4, 24, 24)
        assert out.bev_flow.shape == (1, 2, 24, 24)
        assert out.trajectories.shape == (1, cfg.num_modes, cfg.horizon_steps, 2)
        assert out.mode_logits.shape == (1, cfg.num_modes)
        loss, _ = crit(out, occ_gt, flow_gt, traj_gt)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0]
