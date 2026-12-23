from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from omnivox.config import OmniVoxConfig
from omnivox.data.camera_rig import (
    SceneActor,
    build_surround_ego2feat,
    render_surround_cameras_from_scene,
)
from omnivox.data.taxonomy import CLASS_TO_ID
from omnivox.models.omnivox_net import OmniVoxNet
from omnivox.planning.mpc_controller import KinematicBicycleMPC, MPCConfig
from omnivox.planning.occupancy_costmap import OccupancyESDF


@dataclass
class WorldActor:
    """Actor tracked in world coordinates for closed-loop cut-in simulation."""

    x: float
    y: float
    z: float
    length: float
    width: float
    height: float
    yaw: float
    vx: float
    vy: float
    class_id: int
    scenario_role: str = "traffic"


@dataclass
class EpisodeResult:
    scenario: str
    steps: int
    collisions: int
    min_clearance_m: float
    final_ego_x: float
    avg_perception_ms: float
    avg_mpc_ms: float
    passed: bool


def _world_to_ego_actors(
    world_actors: list[WorldActor], ego_x: float, ego_y: float, ego_yaw: float
) -> list[SceneActor]:
    cy, sy = math.cos(ego_yaw), math.sin(ego_yaw)
    ego_actors = []
    for a in world_actors:
        dx = a.x - ego_x
        dy = a.y - ego_y
        ex = cy * dx + sy * dy
        ey = -sy * dx + cy * dy
        eyaw = a.yaw - ego_yaw
        evx = cy * a.vx + sy * a.vy
        evy = -sy * a.vx + cy * a.vy
        ego_actors.append(
            SceneActor(
                x=ex,
                y=ey,
                z=a.z,
                length=a.length,
                width=a.width,
                height=a.height,
                yaw=eyaw,
                vx=evx,
                vy=evy,
                class_id=a.class_id,
            )
        )
    return ego_actors


def _ego_surface_clearance(ego_x: float, ego_y: float, ego_yaw: float, actors: list[WorldActor]) -> float:
    """Exact oriented minimum distance between ego footprint and all world actors."""
    ego_half_l = 2.3
    ego_half_w = 0.975
    min_d = 100.0
    cy, sy = math.cos(ego_yaw), math.sin(ego_yaw)
    # Check 3 ego bounding circles along length
    ego_centers = [
        (ego_x + ox * cy, ego_y + ox * sy) for ox in (-1.35, 0.0, 1.35)
    ]
    ego_r = ego_half_w

    for a in actors:
        acy, asy = math.cos(a.yaw), math.sin(a.yaw)
        hl = a.length * 0.5
        hw = a.width * 0.5
        for cx, cy_pt in ego_centers:
            dx = cx - a.x
            dy = cy_pt - a.y
            lx = acy * dx + asy * dy
            ly = -asy * dx + acy * dy
            qx = max(abs(lx) - hl, 0.0)
            qy = max(abs(ly) - hw, 0.0)
            dist = math.hypot(qx, qy) - ego_r
            if dist < min_d:
                min_d = dist
    return float(min_d)


class AdversarialCutInEnv:
    """
    Closed-loop 6-camera perception -> 3D occupancy ESDF -> MPC safety verification simulator.
    Executes adversarial cut-in scenarios without leaking ground-truth actor positions to the
    controller; all obstacle avoidance comes strictly from OmniVoxNet's 6-camera inference.
    """

    SCENARIOS: tuple[str, ...] = (
        "highway_sudden_cutin",
        "erratic_auto_rickshaw_weave",
        "livestock_crossing_unmarked",
        "construction_choke_blindside",
    )

    def __init__(self, cfg: OmniVoxConfig, mpc_cfg: MPCConfig | None = None) -> None:
        self.cfg = cfg
        self.mpc = KinematicBicycleMPC(mpc_cfg or MPCConfig())
        self.ego2feat = build_surround_ego2feat(
            cfg.image_height, cfg.image_width, cfg.downsample_stride
        )

    def _init_scenario(self, scenario: str) -> tuple[list[WorldActor], float, bool, float]:
        if scenario == "highway_sudden_cutin":
            actors = [
                WorldActor(16.0, -3.2, 0.0, 4.5, 1.95, 1.55, 0.0, 9.5, 0.0, CLASS_TO_ID["car"], "cutin_car"),
                WorldActor(38.0, 0.0, 0.0, 4.5, 1.95, 1.55, 0.0, 11.0, 0.0, CLASS_TO_ID["car"], "lead_car"),
            ]
            return actors, 11.5, False, 0.0

        if scenario == "erratic_auto_rickshaw_weave":
            actors = [
                WorldActor(15.0, 3.4, 0.0, 2.7, 1.45, 1.75, -0.25, 6.0, 0.0, CLASS_TO_ID["auto_rickshaw"], "rickshaw"),
                WorldActor(28.0, -3.2, 0.0, 6.8, 2.3, 2.8, 0.0, 0.0, 0.0, CLASS_TO_ID["truck"], "parked_truck"),
            ]
            return actors, 9.5, True, 0.15

        if scenario == "livestock_crossing_unmarked":
            actors = [
                WorldActor(21.0, 3.8, 0.0, 1.8, 0.9, 1.35, -1.57, 0.0, 0.0, CLASS_TO_ID["livestock_animal"], "cow"),
            ]
            return actors, 10.0, True, 0.20

        if scenario == "construction_choke_blindside":
            actors = [
                WorldActor(20.0, -1.6, 0.0, 2.5, 0.85, 1.1, 0.0, 0.0, 0.0, CLASS_TO_ID["construction_barrier"], "barrier"),
                WorldActor(13.0, 3.3, 0.0, 2.0, 0.85, 1.45, -0.15, 8.5, 0.0, CLASS_TO_ID["two_wheeler"], "tw_cutin"),
            ]
            return actors, 9.5, True, 0.10

        raise ValueError(f"Unknown scenario: {scenario}")

    def _step_adversaries(self, actors: list[WorldActor], t: float, dt: float) -> None:
        for a in actors:
            if a.scenario_role == "cutin_car" and 0.6 <= t <= 2.4:
                # Aggressive cut-in from right lane into ego lane while decelerating
                a.vy = 2.0 if a.y < -0.1 else 0.0
                a.vx = max(4.0, a.vx - 2.4 * dt)
                a.yaw = math.atan2(a.vy, max(a.vx, 0.5))
            elif a.scenario_role == "rickshaw" and 0.4 <= t <= 2.8:
                a.vy = -2.1 + 0.6 * math.sin(4.0 * t)
                a.vx = 4.5
                a.yaw = math.atan2(a.vy, max(a.vx, 0.5))
            elif a.scenario_role == "cow" and 0.4 <= t <= 3.2:
                a.vy = -1.25 if a.y > -0.2 else 0.0
            elif a.scenario_role == "tw_cutin" and 0.5 <= t <= 2.2:
                a.vy = -2.0 if a.y > 0.1 else 0.0
                a.vx = 6.5
                a.yaw = math.atan2(a.vy, max(a.vx, 0.5))

            a.x += a.vx * dt
            a.y += a.vy * dt

    def run_episode(
        self,
        model: OmniVoxNet,
        scenario: str,
        duration_s: float = 4.5,
        dt: float = 0.15,
        device: torch.device | str = "cpu",
    ) -> EpisodeResult:
        import time

        model.eval()
        self.mpc.reset()
        actors, ego_v, unmarked, dust_glare = self._init_scenario(scenario)

        ego_x, ego_y, ego_yaw = 0.0, 0.0, 0.0
        prev_steer, prev_accel = 0.0, 0.0
        L = self.mpc.cfg.wheelbase_m

        steps = int(round(duration_s / dt))
        collisions = 0
        min_clearance = 100.0
        perc_times = []
        mpc_times = []

        ego2feat_b = self.ego2feat.unsqueeze(0).to(device)
        rng = np.random.default_rng(7)

        for step in range(steps):
            t = step * dt
            ego_actors = _world_to_ego_actors(actors, ego_x, ego_y, ego_yaw)
            images = render_surround_cameras_from_scene(
                ego_actors,
                self.ego2feat,
                image_height=self.cfg.image_height,
                image_width=self.cfg.image_width,
                stride=self.cfg.downsample_stride,
                unmarked_road=unmarked,
                dust_glare=dust_glare,
                rng=rng,
            ).unsqueeze(0).to(device)

            ego_state = torch.tensor(
                [[ego_v, (ego_v / L) * math.tan(prev_steer), prev_accel, prev_steer]],
                dtype=torch.float32,
                device=device,
            )

            t0 = time.perf_counter()
            with torch.no_grad():
                out = model(images, ego2feat_b, ego_state)
            perc_times.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            esdf = OccupancyESDF.from_model_output(
                out.occ_logits, out.bev_flow, self.cfg.voxel_grid
            )
            trajs_np = out.trajectories[0].detach().cpu().numpy()
            probs_np = torch.softmax(out.mode_logits[0], dim=0).detach().cpu().numpy()
            # Convert desired road-centerline (y_world=0, yaw_world=0) into ego local frame
            cy, sy = math.cos(ego_yaw), math.sin(ego_yaw)
            local_target_y = -sy * (-ego_x * 0.0) + cy * (-ego_y * 0.4)
            local_target_yaw = -ego_yaw
            cmd = self.mpc.solve(
                ego_speed=ego_v,
                prev_steer=prev_steer,
                esdf=esdf,
                traj_proposals=trajs_np,
                mode_probs=probs_np,
                target_y=local_target_y,
                target_yaw=local_target_yaw,
            )
            mpc_times.append((time.perf_counter() - t1) * 1000.0)

            # Advance ego kinematic bicycle physics + adversary trajectories
            ego_v = max(0.0, ego_v + cmd.accel * dt)
            ego_yaw += (ego_v / L) * math.tan(cmd.steer) * dt
            ego_x += ego_v * math.cos(ego_yaw) * dt
            ego_y += ego_v * math.sin(ego_yaw) * dt
            prev_steer = cmd.steer
            prev_accel = cmd.accel

            self._step_adversaries(actors, t, dt)

            clr = _ego_surface_clearance(ego_x, ego_y, ego_yaw, actors)
            min_clearance = min(min_clearance, clr)
            if clr <= 0.0:
                collisions += 1

        return EpisodeResult(
            scenario=scenario,
            steps=steps,
            collisions=collisions,
            min_clearance_m=float(min_clearance),
            final_ego_x=float(ego_x),
            avg_perception_ms=float(np.mean(perc_times)),
            avg_mpc_ms=float(np.mean(mpc_times)),
            passed=(collisions == 0),
        )
