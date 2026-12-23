"""PyTorch Vision-Language-Action (VLA) Action-Chunking Transformer (ACT-VLA).

Fuses:
1. Natural language instruction Transformer encoder
2. Lighting-invariant 3D RGB-D PointCloudEncoder (PointNet++ / EdgeConv)
3. Dual-view RGB CoordConv + SpatialSoftmax encoders with FiLM language conditioning
4. Proprioception encoder (6-DOF joints + EE SE(3) + gripper)
5. ACT-style CVAE Transformer Decoder predicting horizon-H SE(3)+gripper chunks
   with Temporal Ensembling for smooth closed-loop inference.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .pointcloud import PointCloudEncoder


# Canonical vocabulary for compositional manipulation commands + <pad>/<unk>
BASE_VOCAB: Tuple[str, ...] = (
    "<pad>",
    "<unk>",
    "pick",
    "up",
    "grab",
    "take",
    "lift",
    "place",
    "put",
    "sort",
    "drop",
    "move",
    "it",
    "in",
    "into",
    "to",
    "and",
    "the",
    "red",
    "green",
    "blue",
    "left",
    "center",
    "middle",
    "right",
    "bin",
    "tray",
    "basket",
    "l",
    "bracket",
    "angled",
    "corner",
    "piece",
    "t",
    "block",
    "shaped",
    "part",
    "tee",
    "stepped",
    "wedge",
    "sloped",
    "dumbbell",
    "barbell",
    "two",
    "lobed",
    "irregular",
    "item",
    "object",
    "cross",
    "gear",
    "four",
    "way",
    "jagged",
    "rock",
    "rough",
    "polyhedron",
    "faceted",
    "stone",
    "u",
    "clip",
    "channel",
    "c",
)


class LanguageTokenizer:
    """Deterministic word-level tokenizer with fixed maximum length."""

    def __init__(self, max_len: int = 16) -> None:
        self.max_len = max_len
        self.vocab: Dict[str, int] = {tok: i for i, tok in enumerate(BASE_VOCAB)}
        self.pad_id = self.vocab["<pad>"]
        self.unk_id = self.vocab["<unk>"]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> Tuple[np.ndarray, np.ndarray]:
        """Tokenize string into (token_ids[max_len], attention_mask[max_len])."""
        words = re.findall(r"[a-z0-9]+", text.lower())
        ids = np.full(self.max_len, self.pad_id, dtype=np.int64)
        mask = np.zeros(self.max_len, dtype=np.bool_)
        for i, w in enumerate(words[: self.max_len]):
            ids[i] = self.vocab.get(w, self.unk_id)
            mask[i] = True
        if not np.any(mask):
            ids[0] = self.unk_id
            mask[0] = True
        return ids, mask

    def encode_batch(self, texts: Sequence[str], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        ids_list, mask_list = zip(*(self.encode(t) for t in texts))
        ids_t = torch.from_numpy(np.stack(ids_list)).to(device)
        mask_t = torch.from_numpy(np.stack(mask_list)).to(device)
        return ids_t, mask_t


class SpatialSoftmax(nn.Module):
    """Differentiable 2D Spatial Softmax extracting expected (x, y) keypoints."""

    def __init__(self, temperature: float = 1.0) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """Input (B, C, H, W) -> Output (B, C * 2) normalized coordinates in [-1, 1]."""
        b, c, h, w = feat.shape
        device, dtype = feat.device, feat.dtype
        pos_y = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
        pos_x = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(pos_y, pos_x, indexing="ij")
        grid_x = grid_x.reshape(-1)
        grid_y = grid_y.reshape(-1)

        logits = feat.reshape(b, c, h * w) / self.temperature
        probs = F.softmax(logits, dim=-1)
        exp_x = torch.sum(probs * grid_x[None, None, :], dim=-1)
        exp_y = torch.sum(probs * grid_y[None, None, :], dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


class RGBVisionEncoder(nn.Module):
    """CoordConv CNN + FiLM language conditioning + SpatialSoftmax tokens."""

    def __init__(self, d_model: int = 192, num_keypoints: int = 24) -> None:
        super().__init__()
        # Input channels: 3 RGB + 2 (x, y) normalized coordinate maps = 5
        # Preserve higher spatial resolution (24x32 for 96x128 inputs) for SpatialSoftmax
        self.stem = nn.Sequential(
            nn.Conv2d(5, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        # FiLM modulation from language embedding
        self.film_gamma = nn.Linear(d_model, 128)
        self.film_beta = nn.Linear(d_model, 128)

        self.head = nn.Sequential(
            nn.Conv2d(128, num_keypoints, kernel_size=3, padding=1),
            nn.GroupNorm(4, num_keypoints),
            nn.GELU(),
        )
        self.spatial_softmax = SpatialSoftmax()
        self.kp_proj = nn.Sequential(
            nn.Linear(num_keypoints * 2 + 128, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # Grid spatial tokens from 128-ch feature map
        self.grid_proj = nn.Linear(128, d_model)

    def forward(self, rgb: torch.Tensor, lang_vec: torch.Tensor) -> torch.Tensor:
        """Encode (B, 3, H, W) image in [0, 1] + (B, D) lang_vec -> (B, K, D) tokens."""
        b, _, h, w = rgb.shape
        device, dtype = rgb.device, rgb.dtype
        yy = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
        xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        coords = torch.stack([gx, gy], dim=0).unsqueeze(0).expand(b, -1, -1, -1)
        x = torch.cat([rgb, coords], dim=1)

        f = self.stem(x)  # (B, 128, h', w')
        gamma = self.film_gamma(lang_vec).unsqueeze(-1).unsqueeze(-1)
        beta = self.film_beta(lang_vec).unsqueeze(-1).unsqueeze(-1)
        f_mod = f * (1.0 + gamma) + beta

        kp = self.spatial_softmax(self.head(f_mod))  # (B, 2*K)
        pooled = f_mod.mean(dim=(-2, -1))  # (B, 128)
        summary_tok = self.kp_proj(torch.cat([kp, pooled], dim=-1)).unsqueeze(1)  # (B, 1, D)

        # Downsample feature map to 3x4 = 12 spatial grid tokens
        f_grid = F.adaptive_avg_pool2d(f_mod, (3, 4)).flatten(2).transpose(1, 2)  # (B, 12, 128)
        grid_toks = self.grid_proj(f_grid)  # (B, 12, D)
        return torch.cat([summary_tok, grid_toks], dim=1)  # (B, 13, D)


class LanguageEncoder(nn.Module):
    """Transformer encoder for natural language manipulation instructions."""

    def __init__(self, vocab_size: int, d_model: int = 256, max_len: int = 16) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, ids: torch.Tensor, valid_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (seq_tokens[B, L, D], pooled_sentence[B, D])."""
        x = self.tok_emb(ids) + self.pos_emb[:, : ids.shape[1], :]
        pad_mask = ~valid_mask
        h = self.norm(self.encoder(x, src_key_padding_mask=pad_mask))
        weights = valid_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        return h, pooled


class PointCloudVLA(nn.Module):
    """Vision-Language-Action Chunking Transformer (ACT-VLA) for 6-DOF control."""

    def __init__(
        self,
        vocab_size: int = len(BASE_VOCAB),
        max_text_len: int = 16,
        d_model: int = 192,
        chunk_size: int = 12,
        action_dim: int = 10,
        proprio_dim: int = 16,
        latent_dim: int = 32,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.latent_dim = latent_dim

        self.lang_encoder = LanguageEncoder(vocab_size=vocab_size, d_model=d_model, max_len=max_text_len)
        self.pcd_encoder = PointCloudEncoder(out_dim=d_model, k_neighbors=8, num_tokens=16, lang_dim=d_model)
        self.overhead_encoder = RGBVisionEncoder(d_model=d_model, num_keypoints=24)
        self.wrist_encoder = RGBVisionEncoder(d_model=d_model, num_keypoints=24)
        # Eye-in-hand high-res center crop encoder for final 3-5 cm pre-grasp alignment
        self.wrist_crop_encoder = RGBVisionEncoder(d_model=d_model, num_keypoints=16)

        # Proprioception + tactile/clearance indicators [proprio(16), ee_z_clearance(1), near_table(1), grip_closed(1)]
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim + 3, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, d_model),
            nn.LayerNorm(d_model),
        )

        # Grounded bin placement head & spatial anchor token projection
        self.place_xyz_head = nn.Sequential(
            nn.Linear(d_model * 2, 128),
            nn.GELU(),
            nn.Linear(128, 3),
        )
        self.grounding_proj = nn.Sequential(
            nn.Linear(12, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, d_model),
            nn.LayerNorm(d_model),
        )

        # CVAE encoder over ground-truth action chunks (used during training like ACT)
        self.cvae_cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cvae_act_proj = nn.Linear(action_dim, d_model)
        self.cvae_pos_emb = nn.Parameter(torch.randn(1, chunk_size + 2, d_model) * 0.02)
        cvae_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cvae_encoder = nn.TransformerEncoder(cvae_layer, num_layers=2)
        self.latent_stats = nn.Linear(d_model, latent_dim * 2)
        self.latent_proj = nn.Linear(latent_dim, d_model)

        # Multimodal token type embeddings
        self.modal_emb = nn.Parameter(torch.randn(6, d_model) * 0.02)  # lang, pcd, oh, wrist, wcrop, prop+z+ground

        # ACT Action-Chunking Transformer Decoder
        self.action_queries = nn.Parameter(torch.randn(1, chunk_size, d_model) * 0.02)
        dec_heads = 6 if d_model % 6 == 0 else 4
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=dec_heads,
            dim_feedforward=d_model * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=3)
        self.action_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, action_dim + 3),  # +3 logits for [w_pick, w_place, w_ee] anchor blend
        )

    def _augment_proprio(self, proprio: torch.Tensor) -> torch.Tensor:
        """Append gripper-clearance and tactile aperture indicators to 16D proprio."""
        ee_z = proprio[:, 8:9]
        grip = proprio[:, 15:16]
        z_clear = (ee_z - 0.018) * 10.0
        near_table = torch.sigmoid((0.055 - ee_z) * 40.0)
        grip_closed = torch.sigmoid((0.25 - grip) * 15.0)
        return torch.cat([proprio, z_clear, near_table, grip_closed], dim=-1)

    def encode_latent(
        self,
        proprio: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode ground-truth action chunk into CVAE latent z ~ N(mu, sigma^2)."""
        b = proprio.shape[0]
        cls_tok = self.cvae_cls.expand(b, -1, -1)
        prop_tok = self.proprio_proj(self._augment_proprio(proprio)).unsqueeze(1)
        act_toks = self.cvae_act_proj(action_chunk)
        seq = torch.cat([cls_tok, prop_tok, act_toks], dim=1) + self.cvae_pos_emb[:, : self.chunk_size + 2, :]
        h = self.cvae_encoder(seq)
        stats = self.latent_stats(h[:, 0])
        mu, logvar = stats.chunk(2, dim=-1)
        logvar = torch.clamp(logvar, min=-10.0, max=4.0)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z, mu, logvar

    def forward(
        self,
        overhead_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        pointcloud: torch.Tensor,
        proprio: torch.Tensor,
        lang_ids: torch.Tensor,
        lang_mask: torch.Tensor,
        action_chunk: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass returning predicted action chunk (B, H, 10) and CVAE stats."""
        b = overhead_rgb.shape[0]
        lang_toks, lang_vec = self.lang_encoder(lang_ids, lang_mask)
        pcd_toks, pcd_global, pick_xyz, pick_rot6d = self.pcd_encoder.encode_with_grounding(
            pointcloud, lang_vec=lang_vec
        )
        oh_toks = self.overhead_encoder(overhead_rgb, lang_vec)
        wr_toks = self.wrist_encoder(wrist_rgb, lang_vec)
        # Eye-in-hand center ROI crop (50% height x 50% width around target center)
        _, _, wh, ww = wrist_rgb.shape
        if wh == 96 and ww == 128:
            wr_crop = wrist_rgb[:, :, 24:72, 32:96]
        else:
            h0, h1 = wh // 4, (3 * wh) // 4
            w0, w1 = ww // 4, (3 * ww) // 4
            wr_crop = F.interpolate(wrist_rgb[:, :, h0:h1, w0:w1], size=(48, 64), mode="bilinear", align_corners=False)
        wcrop_toks = self.wrist_crop_encoder(wr_crop, lang_vec)
        prop_tok = self.proprio_proj(self._augment_proprio(proprio)).unsqueeze(1)

        place_xyz = self.place_xyz_head(torch.cat([lang_vec, pcd_global], dim=-1))
        ground_vec = torch.cat([pick_xyz, pick_rot6d, place_xyz], dim=-1)
        ground_tok = self.grounding_proj(ground_vec).unsqueeze(1)

        if action_chunk is not None:
            z, mu, logvar = self.encode_latent(proprio, action_chunk)
        else:
            z = torch.zeros((b, self.latent_dim), device=overhead_rgb.device, dtype=overhead_rgb.dtype)
            mu = z
            logvar = z

        z_tok = self.latent_proj(z).unsqueeze(1)

        # Add modality embeddings
        lang_toks = lang_toks + self.modal_emb[0]
        pcd_toks = pcd_toks + self.modal_emb[1]
        oh_toks = oh_toks + self.modal_emb[2]
        wr_toks = wr_toks + self.modal_emb[3]
        wcrop_toks = wcrop_toks + self.modal_emb[4]
        state_toks = torch.cat([prop_tok, z_tok, ground_tok], dim=1) + self.modal_emb[5]

        memory = torch.cat([lang_toks, pcd_toks, oh_toks, wr_toks, wcrop_toks, state_toks], dim=1)
        queries = self.action_queries.expand(b, -1, -1)
        decoded = self.decoder(tgt=queries, memory=memory)
        raw_out = self.action_head(decoded)

        # Barycentric SE(3) anchor blending: prevents regression-to-workspace-mean
        # proprio[6:9] is current ee_pos; pick_xyz & place_xyz are grounded in 3D point cloud
        ee_pos = proprio[:, 6:9].unsqueeze(1).expand(-1, self.chunk_size, -1)
        anchors = torch.stack(
            [
                pick_xyz.unsqueeze(1).expand(-1, self.chunk_size, -1),
                place_xyz.unsqueeze(1).expand(-1, self.chunk_size, -1),
                ee_pos,
            ],
            dim=-2,
        )  # (B, H, 3, 3)
        anchor_w = torch.softmax(raw_out[:, :, 10:13], dim=-1)  # (B, H, 3)
        anchor_xyz = torch.einsum("bhk,bhkc->bhc", anchor_w, anchors)

        pos = anchor_xyz + 0.18 * torch.tanh(raw_out[:, :, :3])
        rot = raw_out[:, :, 3:9]
        grip = torch.sigmoid(raw_out[:, :, 9:10])
        pred_actions = torch.cat([pos, rot, grip], dim=-1)

        return {
            "actions": pred_actions,
            "mu": mu,
            "logvar": logvar,
            "pick_xyz": pick_xyz,
            "pick_rot6d": pick_rot6d,
            "place_xyz": place_xyz,
        }


class TemporalEnsembler:
    """ACT exponential temporal ensembling over overlapping predicted action chunks."""

    def __init__(self, chunk_size: int = 12, action_dim: int = 10, k: float = 0.25) -> None:
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.k = k
        self.history: List[np.ndarray] = []

    def reset(self) -> None:
        self.history.clear()

    def update(self, chunk: np.ndarray) -> np.ndarray:
        """Push latest (H, action_dim) chunk and return temporally ensembled action."""
        self.history.append(chunk.copy())
        if len(self.history) > self.chunk_size:
            self.history.pop(0)

        weighted_sum = np.zeros(self.action_dim, dtype=np.float64)
        weight_total = 0.0
        n_hist = len(self.history)
        for age_idx, past_chunk in enumerate(reversed(self.history)):
            if age_idx < len(past_chunk):
                w = float(np.exp(-self.k * age_idx))
                weighted_sum += w * past_chunk[age_idx]
                weight_total += w
        del n_hist
        return (weighted_sum / max(weight_total, 1e-8)).astype(np.float32)
