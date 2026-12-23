"""Train or fine-tune the PyTorch PointCloudVLA Action-Chunking Transformer."""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .model import LanguageTokenizer, PointCloudVLA


class VLADemoDataset(Dataset):
    """Action-chunking dataset over episode trajectories with online sim2real aug."""

    def __init__(
        self,
        npz_path: pathlib.Path,
        episode_indices: np.ndarray,
        chunk_size: int = 12,
        augment: bool = False,
    ) -> None:
        raw = np.load(npz_path, allow_pickle=True)
        self.overhead_rgb = raw["overhead_rgb"]
        self.wrist_rgb = raw["wrist_rgb"]
        self.pointcloud = raw["pointcloud"]
        self.proprio = raw["proprio"]
        self.action = raw["action"]
        ep_lengths = raw["ep_lengths"]
        instructions = raw["instructions"]

        self.chunk_size = chunk_size
        self.augment = augment
        self.tokenizer = LanguageTokenizer()

        # Compute episode start/end offsets
        offsets = np.zeros(len(ep_lengths) + 1, dtype=np.int64)
        np.cumsum(ep_lengths, out=offsets[1:])

        self.samples: List[Tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for ep_idx in episode_indices:
            s = int(offsets[ep_idx])
            e = int(offsets[ep_idx + 1])
            ep_acts = self.action[s:e]
            g_col = ep_acts[:, 9]
            closed_idxs = np.where(g_col < 0.5)[0]
            pick_idx = int(closed_idxs[0]) if len(closed_idxs) > 0 else 0
            open_after = np.where((np.arange(len(g_col)) > pick_idx) & (g_col > 0.5))[0]
            place_idx = int(open_after[0]) if len(open_after) > 0 else len(ep_acts) - 1

            pick_xyz = ep_acts[pick_idx, :3].astype(np.float32)
            pick_rot6d = ep_acts[pick_idx, 3:9].astype(np.float32)
            place_xyz = ep_acts[place_idx, :3].astype(np.float32)

            ids, mask = self.tokenizer.encode(str(instructions[ep_idx]))
            for t in range(s, e):
                self.samples.append((t, t - s, e, ids, mask, pick_xyz, pick_rot6d, place_xyz))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        t, t_rel, ep_end, lang_ids, lang_mask, pick_xyz, pick_rot6d, place_xyz = self.samples[idx]

        # Build horizon chunk [t : t + H], padded by final action
        end_idx = min(t + self.chunk_size, ep_end)
        chunk = self.action[t:end_idx]
        if len(chunk) < self.chunk_size:
            pad_n = self.chunk_size - len(chunk)
            pad = np.repeat(chunk[-1:], pad_n, axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)

        # Upweight pick/grasp approach steps (t_rel < 20) 2.5x for sub-5mm grasp accuracy
        phase_weight = np.float32(2.5 if t_rel < 20 else 1.0)

        return {
            "overhead_rgb": torch.from_numpy(self.overhead_rgb[t].transpose(2, 0, 1).copy()),
            "wrist_rgb": torch.from_numpy(self.wrist_rgb[t].transpose(2, 0, 1).copy()),
            "pointcloud": torch.from_numpy(self.pointcloud[t, :256].astype(np.float32)),
            "proprio": torch.from_numpy(self.proprio[t].astype(np.float32)),
            "lang_ids": torch.from_numpy(lang_ids),
            "lang_mask": torch.from_numpy(lang_mask),
            "action_chunk": torch.from_numpy(chunk.astype(np.float32)),
            "phase_weight": torch.tensor(phase_weight, dtype=torch.float32),
            "pick_xyz": torch.from_numpy(pick_xyz.copy()),
            "pick_rot6d": torch.from_numpy(pick_rot6d.copy()),
            "place_xyz": torch.from_numpy(place_xyz.copy()),
        }


def _augment_batch_gpu(
    oh: torch.Tensor,
    wr: torch.Tensor,
    pcd: torch.Tensor,
    augment: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert uint8 images to float32 [0,1] and apply sim-to-real jitter on device."""
    oh_f = oh.float().div_(255.0)
    wr_f = wr.float().div_(255.0)
    if not augment:
        return oh_f, wr_f, pcd

    b = oh_f.shape[0]
    dev = oh_f.device
    bright = torch.empty((b, 1, 1, 1), device=dev).uniform_(0.72, 1.28)
    contrast = torch.empty((b, 1, 1, 1), device=dev).uniform_(0.78, 1.25)
    for img in (oh_f, wr_f):
        mean = img.mean(dim=(-2, -1), keepdim=True)
        img.sub_(mean).mul_(contrast).add_(mean).mul_(bright)
        img.add_(torch.randn_like(img) * 0.02).clamp_(0.0, 1.0)

    pcd_xyz = pcd[:, :, :3] + torch.randn_like(pcd[:, :, :3]) * 0.002
    pcd_rgb = (pcd[:, :, 3:6] * bright.view(b, 1, 1) + torch.randn_like(pcd[:, :, 3:6]) * 0.025).clamp(0.0, 1.0)
    return oh_f, wr_f, torch.cat([pcd_xyz, pcd_rgb], dim=-1)


def compute_vla_loss(
    out: Dict[str, torch.Tensor],
    target_chunk: torch.Tensor,
    kl_weight: float = 0.001,
    phase_weight: torch.Tensor | None = None,
    pick_xyz_gt: torch.Tensor | None = None,
    pick_rot6d_gt: torch.Tensor | None = None,
    place_xyz_gt: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute horizon- and phase-weighted action chunk loss + 3D grounding loss."""
    pred = out["actions"]
    b, h, _ = pred.shape
    step_w = torch.ones((b, h, 1), device=pred.device, dtype=pred.dtype)
    step_w[:, : min(4, h), :] = 2.5
    if phase_weight is not None:
        step_w = step_w * phase_weight.view(b, 1, 1)

    pos_err = F.smooth_l1_loss(
        pred[:, :, :3].contiguous(),
        target_chunk[:, :, :3].contiguous(),
        beta=0.004,
        reduction="none",
    )
    pos_loss = (pos_err * step_w).mean()
    rot_loss = F.l1_loss(
        pred[:, :, 3:9].contiguous(), target_chunk[:, :, 3:9].contiguous()
    )
    grip_err = F.l1_loss(
        pred[:, :, 9:10].contiguous(),
        target_chunk[:, :, 9:10].contiguous(),
        reduction="none",
    )
    grip_loss = (grip_err * step_w).mean()

    ground_loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
    if pick_xyz_gt is not None and "pick_xyz" in out:
        # Supervise pick_xyz strictly during pre-lift frames (t_rel < 20) while item rests on table
        early_mask = (phase_weight > 1.5).float() if phase_weight is not None else torch.ones(b, device=pred.device)
        pick_l = F.smooth_l1_loss(out["pick_xyz"], pick_xyz_gt, beta=0.003, reduction="none").mean(dim=-1)
        denom = early_mask.sum().clamp(min=1.0)
        ground_loss = ground_loss + 20.0 * (pick_l * early_mask).sum() / denom
    if pick_rot6d_gt is not None and "pick_rot6d" in out:
        ground_loss = ground_loss + 1.5 * F.l1_loss(out["pick_rot6d"], pick_rot6d_gt)
    if place_xyz_gt is not None and "place_xyz" in out:
        ground_loss = ground_loss + 10.0 * F.smooth_l1_loss(out["place_xyz"], place_xyz_gt, beta=0.004)

    mu, logvar = out["mu"], out["logvar"]
    kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())

    total = 16.0 * pos_loss + 1.5 * rot_loss + 3.0 * grip_loss + ground_loss + kl_weight * kl
    stats = {
        "total": float(total.item()),
        "pos": float(pos_loss.item()),
        "rot": float(rot_loss.item()),
        "grip": float(grip_loss.item()),
        "ground": float(ground_loss.item()),
        "kl": float(kl.item()),
    }
    return total, stats


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(
    data_path: pathlib.Path,
    checkpoint_path: pathlib.Path,
    epochs: int = 20,
    batch_size: int = 96,
    lr: float = 4e-4,
    chunk_size: int = 12,
    seed: int = 42,
    device_str: str = "auto",
    use_cvae: bool = False,
) -> Dict[str, object]:
    """Train PointCloudVLA and save the lowest validation loss checkpoint."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = select_device(device_str)
    print(f"[train_vla] Using device: {device}")

    raw = np.load(data_path, allow_pickle=True)
    num_eps = len(raw["ep_lengths"])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_eps)
    n_val = max(2, int(round(0.1 * num_eps)))
    val_eps = perm[:n_val]
    train_eps = perm[n_val:]

    train_ds = VLADemoDataset(data_path, train_eps, chunk_size=chunk_size, augment=True)
    val_ds = VLADemoDataset(data_path, val_eps, chunk_size=chunk_size, augment=False)
    print(f"[train_vla] Train samples={len(train_ds)} ({len(train_eps)} eps), Val samples={len(val_ds)} ({len(val_eps)} eps)")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = PointCloudVLA(chunk_size=chunk_size).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train_vla] Model parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    history: List[Dict[str, float]] = []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_pos = 0.0
        n_tr = 0
        for batch in train_loader:
            oh = batch["overhead_rgb"].to(device)
            wr = batch["wrist_rgb"].to(device)
            pcd = batch["pointcloud"].to(device)
            prop = batch["proprio"].to(device)
            lids = batch["lang_ids"].to(device)
            lmask = batch["lang_mask"].to(device)
            act = batch["action_chunk"].to(device)
            pw = batch["phase_weight"].to(device)
            p_xyz = batch["pick_xyz"].to(device)
            p_rot = batch["pick_rot6d"].to(device)
            pl_xyz = batch["place_xyz"].to(device)

            oh, wr, pcd = _augment_batch_gpu(oh, wr, pcd, augment=True)
            out = model(oh, wr, pcd, prop, lids, lmask, action_chunk=(act if use_cvae else None))
            loss, stats = compute_vla_loss(
                out,
                act,
                kl_weight=(0.5 if use_cvae else 0.0),
                phase_weight=pw,
                pick_xyz_gt=p_xyz,
                pick_rot6d_gt=p_rot,
                place_xyz_gt=pl_xyz,
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            bs = len(oh)
            tr_loss += stats["total"] * bs
            tr_pos += stats["pos"] * bs
            n_tr += bs

        scheduler.step()

        model.eval()
        va_loss = 0.0
        va_pos = 0.0
        va_pick_cm = 0.0
        n_va = 0
        n_va_early = 0
        with torch.no_grad():
            for batch in val_loader:
                oh = batch["overhead_rgb"].to(device)
                wr = batch["wrist_rgb"].to(device)
                pcd = batch["pointcloud"].to(device)
                prop = batch["proprio"].to(device)
                lids = batch["lang_ids"].to(device)
                lmask = batch["lang_mask"].to(device)
                act = batch["action_chunk"].to(device)
                pw = batch["phase_weight"].to(device)
                p_xyz = batch["pick_xyz"].to(device)
                p_rot = batch["pick_rot6d"].to(device)
                pl_xyz = batch["place_xyz"].to(device)

                # Evaluate without privileged CVAE action input (inference mode)
                oh, wr, pcd = _augment_batch_gpu(oh, wr, pcd, augment=False)
                out = model(oh, wr, pcd, prop, lids, lmask, action_chunk=None)
                _, stats = compute_vla_loss(
                    out,
                    act,
                    kl_weight=0.0,
                    phase_weight=pw,
                    pick_xyz_gt=p_xyz,
                    pick_rot6d_gt=p_rot,
                    place_xyz_gt=pl_xyz,
                )
                bs = len(oh)
                va_loss += stats["total"] * bs
                va_pos += stats["pos"] * bs
                early = pw > 1.5
                if early.any():
                    xy_err = torch.norm(out["pick_xyz"][early, :2] - p_xyz[early, :2], dim=-1)
                    va_pick_cm += float(xy_err.sum().item()) * 100.0
                    n_va_early += int(early.sum().item())
                n_va += bs

        tr_loss /= max(n_tr, 1)
        tr_pos /= max(n_tr, 1)
        va_loss /= max(n_va, 1)
        va_pos /= max(n_va, 1)
        va_pick_cm /= max(n_va_early, 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "train_pos": tr_pos,
                "val_loss": va_loss,
                "val_pos": va_pos,
            }
        )

        if va_loss < best_val:
            best_val = va_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "chunk_size": chunk_size,
                    "epoch": epoch,
                    "val_loss": va_loss,
                    "val_pos": va_pos,
                },
                checkpoint_path,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:02d}/{epochs} ({elapsed:.1f}s) | "
                f"train_loss={tr_loss:.4f} (pos={tr_pos:.5f}) | "
                f"val_loss={va_loss:.4f} (pos={va_pos:.5f}, pick_xy={va_pick_cm:.2f}cm)"
            )

    summary = {
        "best_val_loss": best_val,
        "epochs": epochs,
        "num_params": n_params,
        "device": str(device),
        "checkpoint": str(checkpoint_path),
        "history": history,
    }
    checkpoint_path.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PointCloudVLA policy.")
    parser.add_argument("--data", type=pathlib.Path, default=pathlib.Path("vla_arm/data/demos.npz"))
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("vla_arm/checkpoints/vla_best.pt"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    train(
        data_path=args.data,
        checkpoint_path=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
