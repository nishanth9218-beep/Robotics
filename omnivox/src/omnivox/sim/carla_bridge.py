from __future__ import annotations

import math
import queue
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from omnivox.config import OmniVoxConfig
from omnivox.models.omnivox_net import OmniVoxNet
from omnivox.planning.mpc_controller import KinematicBicycleMPC, MPCConfig
from omnivox.planning.occupancy_costmap import OccupancyESDF


@dataclass
class CarlaRigConfig:
    host: str = "localhost"
    port: int = 2000
    town: str = "Town04"
    fixed_delta_seconds: float = 0.05  # 20 Hz CARLA synchronous tick


class CarlaClosedLoopBridge:
    """
    Production CARLA 0.9.15+ closed-loop bridge connecting 6 synchronized RGB camera sensors
    to OmniVoxNet -> OccupancyESDF -> KinematicBicycleMPC -> carla.VehicleControl.

    Requires a running CARLA simulator server and the `carla` PythonAPI package.
    """

    CAMERA_RIG = [
        ("CAM_FRONT", 0.0, 1.5, 0.0, 1.55, 70.0),
        ("CAM_FRONT_RIGHT", -55.0, 1.3, 0.5, 1.55, 70.0),
        ("CAM_FRONT_LEFT", 55.0, 1.3, -0.5, 1.55, 70.0),
        ("CAM_BACK", 180.0, -1.6, 0.0, 1.55, 110.0),
        ("CAM_BACK_LEFT", 115.0, -0.4, -0.6, 1.55, 70.0),
        ("CAM_BACK_RIGHT", -115.0, -0.4, 0.6, 1.55, 70.0),
    ]

    def __init__(
        self,
        model: OmniVoxNet,
        cfg: OmniVoxConfig,
        mpc_cfg: MPCConfig | None = None,
        carla_cfg: CarlaRigConfig | None = None,
        device: torch.device | str = "cuda",
    ) -> None:
        try:
            import carla  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "CARLA PythonAPI is not installed. Install `carla>=0.9.15` on your Linux/CARLA host "
                "or use AdversarialCutInEnv for local closed-loop verification."
            ) from exc

        self._carla = carla
        self.model = model.to(device).eval()
        self.cfg = cfg
        self.mpc = KinematicBicycleMPC(mpc_cfg or MPCConfig())
        self.carla_cfg = carla_cfg or CarlaRigConfig()
        self.device = torch.device(device)

    def _build_carla_ego2feat(self) -> torch.Tensor:
        Wf = float(self.cfg.image_width // self.cfg.downsample_stride)
        Hf = float(self.cfg.image_height // self.cfg.downsample_stride)
        mats = []
        for _, yaw_deg, tx, ty, tz, fov_deg in self.CAMERA_RIG:
            # Convert CARLA left-handed (+Y right) mount to ego (+Y left)
            yaw = math.radians(yaw_deg)
            c, s = math.cos(yaw), math.sin(yaw)
            R = np.array([[s, -c, 0.0], [0.0, 0.0, -1.0], [c, s, 0.0]], dtype=np.float32)
            t = -R @ np.array([tx, -ty, tz], dtype=np.float32)
            ext = np.eye(4, dtype=np.float32)
            ext[:3, :3] = R
            ext[:3, 3] = t
            fx = (Wf * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
            fy = fx
            K = np.eye(4, dtype=np.float32)
            K[0, 0], K[1, 1] = fx, fy
            K[0, 2], K[1, 2] = (Wf - 1.0) * 0.5, (Hf - 1.0) * 0.5
            mats.append(K @ ext)
        return torch.from_numpy(np.stack(mats, axis=0)).unsqueeze(0).to(self.device)

    def run_cutin_scenario(self, num_ticks: int = 120) -> dict[str, Any]:
        carla = self._carla
        client = carla.Client(self.carla_cfg.host, self.carla_cfg.port)
        client.set_timeout(10.0)
        world = client.load_world(self.carla_cfg.town)

        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.carla_cfg.fixed_delta_seconds
        world.apply_settings(settings)

        bp_lib = world.get_blueprint_library()
        ego_bp = bp_lib.filter("vehicle.tesla.model3")[0]
        spawn_pts = world.get_map().get_spawn_points()
        ego = world.spawn_actor(ego_bp, spawn_pts[0])

        # Spawn adversarial cut-in vehicle ahead in adjacent lane
        cutin_tf = carla.Transform(
            spawn_pts[0].location + carla.Location(x=18.0, y=3.4, z=0.2),
            spawn_pts[0].rotation,
        )
        cutin_actor = world.spawn_actor(bp_lib.filter("vehicle.audi.a2")[0], cutin_tf)

        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(self.cfg.image_width))
        cam_bp.set_attribute("image_size_y", str(self.cfg.image_height))

        queues: list[queue.Queue] = []
        sensors = []
        for _, yaw_deg, tx, ty, tz, fov_deg in self.CAMERA_RIG:
            cam_bp.set_attribute("fov", str(fov_deg))
            tf = carla.Transform(
                carla.Location(x=tx, y=ty, z=tz),
                carla.Rotation(yaw=-yaw_deg),
            )
            q: queue.Queue = queue.Queue()
            sensor = world.spawn_actor(cam_bp, tf, attach_to=ego)
            sensor.listen(q.put)
            sensors.append(sensor)
            queues.append(q)

        # Collision sensor for ground-truth zero-collision verification
        collision_events: list[Any] = []
        col_bp = bp_lib.find("sensor.other.collision")
        col_sensor = world.spawn_actor(col_bp, carla.Transform(), attach_to=ego)
        col_sensor.listen(collision_events.append)

        ego2feat = self._build_carla_ego2feat()
        prev_steer = 0.0

        try:
            for tick in range(num_ticks):
                # Trigger cut-in maneuver on adversary after 1.0s
                if 20 <= tick <= 60:
                    cutin_actor.apply_control(
                        carla.VehicleControl(throttle=0.45, steer=-0.18, brake=0.0)
                    )
                else:
                    cutin_actor.apply_control(carla.VehicleControl(throttle=0.35, steer=0.0))

                world.tick()
                frames = []
                for q in queues:
                    img = q.get(timeout=2.0)
                    arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(
                        img.height, img.width, 4
                    )[:, :, :3][:, :, ::-1]
                    frames.append(arr.transpose(2, 0, 1).astype(np.float32) / 255.0)

                images_t = torch.from_numpy(np.stack(frames, axis=0)).unsqueeze(0).to(self.device)
                vel = ego.get_velocity()
                speed = math.hypot(vel.x, vel.y)
                ego_state = torch.tensor([[speed, 0.0, 0.0, prev_steer]], device=self.device)

                with torch.no_grad():
                    out = self.model(images_t, ego2feat, ego_state)

                esdf = OccupancyESDF.from_model_output(
                    out.occ_logits, out.bev_flow, self.cfg.voxel_grid
                )
                cmd = self.mpc.solve(
                    ego_speed=speed,
                    prev_steer=prev_steer,
                    esdf=esdf,
                    traj_proposals=out.trajectories[0].cpu().numpy(),
                    mode_probs=torch.softmax(out.mode_logits[0], dim=0).cpu().numpy(),
                )
                prev_steer = cmd.steer

                throttle = float(np.clip(cmd.accel / self.mpc.cfg.max_accel_m_s2, 0.0, 1.0))
                brake = float(np.clip(-cmd.accel / abs(self.mpc.cfg.min_accel_m_s2), 0.0, 1.0))
                steer = float(np.clip(-cmd.steer / self.mpc.cfg.max_steer_rad, -1.0, 1.0))
                ego.apply_control(carla.VehicleControl(throttle=throttle, steer=steer, brake=brake))
        finally:
            for s in sensors + [col_sensor, cutin_actor, ego]:
                s.destroy()

        return {"ticks": num_ticks, "collisions": len(collision_events)}
