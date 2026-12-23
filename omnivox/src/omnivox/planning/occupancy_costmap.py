from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import binary_dilation, distance_transform_edt

from omnivox.config import VoxelGridSpec
from omnivox.data.taxonomy import CLASS_TO_ID, OBSTACLE_CLASS_IDS, VRU_ERRATIC_CLASS_IDS


@dataclass
class OccupancyESDF:
    """
    Time-indexed 2D Euclidean Signed Distance Field derived from live 3D semantic
    occupancy logits and predicted BEV velocity flow.
    """

    grid: VoxelGridSpec
    esdf_slices: np.ndarray        # (T_slices, Y, X) signed distance in meters (positive = free)
    slice_dt: float
    road_edge_cost: np.ndarray     # (Y, X) soft penalty for unmarked road edges / sidewalks

    @classmethod
    def from_model_output(
        cls,
        occ_logits: torch.Tensor,
        bev_flow: torch.Tensor,
        grid: VoxelGridSpec,
        occupied_prob_threshold: float = 0.42,
        vru_inflation_m: float = 1.15,
        horizon_s: float = 3.0,
        num_slices: int = 4,
    ) -> "OccupancyESDF":
        """
        Builds time-indexed ESDF slices from single-sample perception tensors:
            occ_logits: (K, Z, Y, X) or (1, K, Z, Y, X)
            bev_flow:   (2, Y, X) or (1, 2, Y, X)
        """
        if occ_logits.dim() == 5:
            occ_logits = occ_logits[0]
        if bev_flow.dim() == 4:
            bev_flow = bev_flow[0]

        with torch.no_grad():
            probs = torch.softmax(occ_logits, dim=0)  # (K, Z, Y, X)
            zs = grid.z_min + (torch.arange(grid.nz, device=probs.device) + 0.5) * grid.dz
            ego_z_mask = (zs >= 0.0) & (zs <= 2.4)
            if not ego_z_mask.any():
                ego_z_mask = torch.ones_like(zs, dtype=torch.bool)

            # Collapse height slice across ego collision envelope [0.0m, 2.4m]
            probs_z = probs[:, ego_z_mask, :, :].max(dim=1).values  # (K, Y, X)
            obs_ids = sorted(OBSTACLE_CLASS_IDS)
            vru_ids = sorted(VRU_ERRATIC_CLASS_IDS)

            obs_prob = probs_z[obs_ids].sum(dim=0).cpu().numpy()
            vru_prob = probs_z[vru_ids].sum(dim=0).cpu().numpy()
            flow_np = bev_flow.cpu().numpy()  # (2, Y, X)

            # Unstructured road edge / off-road penalty from ground slice
            ground_probs = probs[:, 0, :, :]
            edge_id = CLASS_TO_ID["unmarked_road_edge"]
            sidewalk_id = CLASS_TO_ID["sidewalk"]
            terrain_id = CLASS_TO_ID["terrain"]
            road_edge_cost = (
                ground_probs[edge_id] * 1.5
                + ground_probs[sidewalk_id] * 2.5
                + ground_probs[terrain_id] * 3.0
            ).cpu().numpy()

        base_obs = obs_prob >= occupied_prob_threshold
        vru_mask = vru_prob >= (occupied_prob_threshold * 0.75)

        # Inflate VRUs / erratic Indian traffic actors (auto-rickshaws, cattle, 2-wheelers)
        vru_cells = max(1, int(round(vru_inflation_m / min(grid.dx, grid.dy))))
        if vru_mask.any():
            vru_inflated = binary_dilation(vru_mask, iterations=vru_cells)
            base_obs = base_obs | vru_inflated

        # Zero out ego vehicle footprint around (0, 0) so self-detections never block MPC
        ego_x_idx = int((0.0 - grid.x_min) / grid.dx)
        ego_y_idx = int((0.0 - grid.y_min) / grid.dy)
        r_x = max(1, int(round(2.4 / grid.dx)))
        r_y = max(1, int(round(1.1 / grid.dy)))
        base_obs[
            max(0, ego_y_idx - r_y) : min(grid.ny, ego_y_idx + r_y + 1),
            max(0, ego_x_idx - r_x) : min(grid.nx, ego_x_idx + r_x + 1),
        ] = False

        slice_dt = horizon_s / max(num_slices - 1, 1)
        slices = []
        occ_y, occ_x = np.where(base_obs)

        for s_idx in range(num_slices):
            t_s = s_idx * slice_dt
            if len(occ_x) == 0:
                slices.append(np.full((grid.ny, grid.nx), 50.0, dtype=np.float32))
                continue

            if s_idx == 0:
                occ_t = base_obs
            else:
                # Conservative swept-tube occupancy: retain static footprint + advect along flow
                occ_t = base_obs.copy()
                vx = np.clip(flow_np[0, occ_y, occ_x], -15.0, 15.0)
                vy = np.clip(flow_np[1, occ_y, occ_x], -8.0, 8.0)
                for alpha in (0.5, 1.0):
                    nx_idx = np.round(occ_x + (vx * t_s * alpha) / grid.dx).astype(np.int32)
                    ny_idx = np.round(occ_y + (vy * t_s * alpha) / grid.dy).astype(np.int32)
                    in_b = (nx_idx >= 0) & (nx_idx < grid.nx) & (ny_idx >= 0) & (ny_idx < grid.ny)
                    occ_t[ny_idx[in_b], nx_idx[in_b]] = True

            dist_free = distance_transform_edt(~occ_t, sampling=(grid.dy, grid.dx))
            dist_inside = distance_transform_edt(occ_t, sampling=(grid.dy, grid.dx))
            esdf = (dist_free - dist_inside).astype(np.float32)
            slices.append(esdf)

        return cls(
            grid=grid,
            esdf_slices=np.stack(slices, axis=0),
            slice_dt=slice_dt,
            road_edge_cost=road_edge_cost.astype(np.float32),
        )

    def query_clearance(self, x: float, y: float, t: float = 0.0) -> float:
        """Bilinearly interpolates signed obstacle clearance (meters) at ego coords (x, y, t)."""
        return float(self.query_clearance_batch(np.array([x]), np.array([y]), np.array([t]))[0])

    def query_clearance_batch(
        self, xs: np.ndarray, ys: np.ndarray, ts: np.ndarray
    ) -> np.ndarray:
        """Vectorized bilinear ESDF lookup for fast MPC rollout evaluation."""
        s_idx = np.clip(
            np.round(ts / max(self.slice_dt, 1e-6)).astype(np.int32),
            0,
            self.esdf_slices.shape[0] - 1,
        )
        fx = np.clip((xs - self.grid.x_min) / self.grid.dx - 0.5, 0.0, self.grid.nx - 1.001)
        fy = np.clip((ys - self.grid.y_min) / self.grid.dy - 0.5, 0.0, self.grid.ny - 1.001)

        x0 = np.floor(fx).astype(np.int32)
        y0 = np.floor(fy).astype(np.int32)
        x1 = np.minimum(x0 + 1, self.grid.nx - 1)
        y1 = np.minimum(y0 + 1, self.grid.ny - 1)
        dx = fx - x0
        dy = fy - y0

        d00 = self.esdf_slices[s_idx, y0, x0]
        d01 = self.esdf_slices[s_idx, y0, x1]
        d10 = self.esdf_slices[s_idx, y1, x0]
        d11 = self.esdf_slices[s_idx, y1, x1]
        return (
            (1.0 - dx) * (1.0 - dy) * d00
            + dx * (1.0 - dy) * d01
            + (1.0 - dx) * dy * d10
            + dx * dy * d11
        )

    def query_road_edge_penalty_batch(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        ix = np.clip(np.round((xs - self.grid.x_min) / self.grid.dx - 0.5).astype(np.int32), 0, self.grid.nx - 1)
        iy = np.clip(np.round((ys - self.grid.y_min) / self.grid.dy - 0.5).astype(np.int32), 0, self.grid.ny - 1)
        return self.road_edge_cost[iy, ix]

    def query_road_edge_penalty(self, x: float, y: float) -> float:
        ix = int(np.clip(round((x - self.grid.x_min) / self.grid.dx - 0.5), 0, self.grid.nx - 1))
        iy = int(np.clip(round((y - self.grid.y_min) / self.grid.dy - 0.5), 0, self.grid.ny - 1))
        return float(self.road_edge_cost[iy, ix])
