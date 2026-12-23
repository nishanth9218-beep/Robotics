"""Robomimic-compatible HDF5 dataset exporter for humanoid teleop episodes."""

from __future__ import annotations

import datetime
import json
import pathlib
import h5py
import numpy as np

from humanoid_teleop.dataset.recorder import RecordedEpisode
from humanoid_teleop.retargeting.retargeter import ALL_51_JOINTS


def export_episodes_hdf5(
    episodes: list[RecordedEpisode],
    output_path: str | pathlib.Path,
    robot_name: str = "humanoid_dex",
) -> pathlib.Path:
  """Writes recorded episodes to an HDF5 file with obs/actions/metadata."""
  out = pathlib.Path(output_path)
  out.parent.mkdir(parents=True, exist_ok=True)

  total_samples = 0
  with h5py.File(out, "w") as f:
    data_grp = f.create_group("data")
    data_grp.attrs["env_args"] = json.dumps({
        "env_name": "HumanoidDexTeleop-v0",
        "robot_name": robot_name,
        "joint_names": list(ALL_51_JOINTS),
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    })

    for idx, ep in enumerate(episodes):
      if ep.num_frames == 0:
        continue
      demo = data_grp.create_group(f"demo_{idx}")
      n = ep.num_frames
      total_samples += n

      obs = demo.create_group("obs")
      obs.create_dataset("joint_pos", data=np.asarray(ep.joint_pos, dtype=np.float32), compression="gzip")
      obs.create_dataset("joint_vel", data=np.asarray(ep.joint_vel, dtype=np.float32), compression="gzip")
      obs.create_dataset("left_wrist_pos", data=np.asarray(ep.left_wrist_pos, dtype=np.float32))
      obs.create_dataset("right_wrist_pos", data=np.asarray(ep.right_wrist_pos, dtype=np.float32))
      obs.create_dataset("com_xy", data=np.asarray(ep.com_xy, dtype=np.float32))
      obs.create_dataset("zmp_xy", data=np.asarray(ep.zmp_xy, dtype=np.float32))
      obs.create_dataset("support_margin_m", data=np.asarray(ep.support_margin_m, dtype=np.float32))
      obs.create_dataset("min_self_dist_m", data=np.asarray(ep.min_self_dist_m, dtype=np.float32))
      if ep.head_rgb:
        obs.create_dataset("head_rgb", data=np.asarray(ep.head_rgb, dtype=np.uint8), compression="gzip")

      demo.create_dataset("actions", data=np.asarray(ep.actions, dtype=np.float32), compression="gzip")
      dones = np.zeros(n, dtype=np.bool_)
      dones[-1] = True
      demo.create_dataset("dones", data=dones)
      demo.create_dataset("timestamps_s", data=np.asarray(ep.timestamps_s, dtype=np.float64))
      demo.create_dataset("latency_ms", data=np.asarray(ep.latency_ms, dtype=np.float32))

      demo.attrs["num_samples"] = n
      demo.attrs["task_name"] = ep.task_name
      demo.attrs["source"] = ep.source
      demo.attrs["fps"] = ep.fps
      demo.attrs["is_clean"] = bool(ep.is_clean)

    data_grp.attrs["total"] = total_samples
    data_grp.attrs["num_demos"] = len(episodes)

  return out
