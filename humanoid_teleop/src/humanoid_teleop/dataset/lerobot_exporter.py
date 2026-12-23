"""LeRobot v2.1-compatible dataset exporter (Parquet + meta/info.json/episodes.jsonl)."""

from __future__ import annotations

import json
import pathlib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from humanoid_teleop.dataset.recorder import RecordedEpisode
from humanoid_teleop.retargeting.retargeter import ALL_51_JOINTS


def _compute_stats(arr: np.ndarray) -> dict[str, list[float]]:
  return {
      "min": np.min(arr, axis=0).astype(float).tolist(),
      "max": np.max(arr, axis=0).astype(float).tolist(),
      "mean": np.mean(arr, axis=0).astype(float).tolist(),
      "std": np.std(arr, axis=0).astype(float).tolist(),
      "count": [int(arr.shape[0])],
  }


def export_episodes_lerobot(
    episodes: list[RecordedEpisode],
    output_dir: str | pathlib.Path,
    robot_type: str = "humanoid_dex",
    fps: int = 50,
) -> pathlib.Path:
  """Writes a LeRobot v2.1 dataset directory with Parquet chunks and metadata."""
  root = pathlib.Path(output_dir)
  meta_dir = root / "meta"
  chunk_dir = root / "data" / "chunk-000"
  meta_dir.mkdir(parents=True, exist_ok=True)
  chunk_dir.mkdir(parents=True, exist_ok=True)

  task_to_idx: dict[str, int] = {}
  episodes_meta: list[dict] = []
  episodes_stats: list[dict] = []

  all_states: list[np.ndarray] = []
  all_actions: list[np.ndarray] = []
  global_idx = 0

  for ep_idx, ep in enumerate(episodes):
    if ep.num_frames == 0:
      continue
    if ep.task_name not in task_to_idx:
      task_to_idx[ep.task_name] = len(task_to_idx)
    task_idx = task_to_idx[ep.task_name]

    n = ep.num_frames
    qpos = np.asarray(ep.joint_pos, dtype=np.float32)  # (N, 51)
    qvel = np.asarray(ep.joint_vel, dtype=np.float32)  # (N, 51)
    lw = np.asarray(ep.left_wrist_pos, dtype=np.float32)
    rw = np.asarray(ep.right_wrist_pos, dtype=np.float32)
    com_xy = np.asarray(ep.com_xy, dtype=np.float32)
    zmp_xy = np.asarray(ep.zmp_xy, dtype=np.float32)
    state = np.hstack([qpos, qvel, lw, rw, com_xy, zmp_xy])  # (N, 112)
    actions = np.asarray(ep.actions, dtype=np.float32)  # (N, 51)

    all_states.append(state)
    all_actions.append(actions)

    frame_indices = np.arange(n, dtype=np.int64)
    ep_indices = np.full(n, ep_idx, dtype=np.int64)
    global_indices = np.arange(global_idx, global_idx + n, dtype=np.int64)
    task_indices = np.full(n, task_idx, dtype=np.int64)
    timestamps = (frame_indices / float(fps)).astype(np.float32)
    dones = np.zeros(n, dtype=bool)
    dones[-1] = True

    table = pa.table({
        "observation.state": pa.array(state.tolist(), type=pa.list_(pa.float32(), state.shape[1])),
        "action": pa.array(actions.tolist(), type=pa.list_(pa.float32(), actions.shape[1])),
        "episode_index": pa.array(ep_indices),
        "frame_index": pa.array(frame_indices),
        "timestamp": pa.array(timestamps),
        "next.done": pa.array(dones),
        "index": pa.array(global_indices),
        "task_index": pa.array(task_indices),
    })
    pq.write_table(table, chunk_dir / f"episode_{ep_idx:06d}.parquet")

    episodes_meta.append({
        "episode_index": ep_idx,
        "tasks": [ep.task_name],
        "length": n,
        "source": ep.source,
        "is_clean": bool(ep.is_clean),
    })
    episodes_stats.append({
        "episode_index": ep_idx,
        "stats": {
            "observation.state": _compute_stats(state),
            "action": _compute_stats(actions),
        },
    })
    global_idx += n

  state_dim = all_states[0].shape[1] if all_states else 112
  action_dim = all_actions[0].shape[1] if all_actions else 51

  info = {
      "codebase_version": "v2.1",
      "robot_type": robot_type,
      "total_episodes": len(episodes_meta),
      "total_frames": global_idx,
      "total_tasks": len(task_to_idx),
      "chunks_size": 1000,
      "fps": fps,
      "splits": {"train": f"0:{len(episodes_meta)}"},
      "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
      "features": {
          "observation.state": {
              "dtype": "float32",
              "shape": [state_dim],
              "names": (
                  [f"qpos.{j}" for j in ALL_51_JOINTS]
                  + [f"qvel.{j}" for j in ALL_51_JOINTS]
                  + ["lw.x", "lw.y", "lw.z", "rw.x", "rw.y", "rw.z"]
                  + ["com.x", "com.y", "zmp.x", "zmp.y"]
              ),
          },
          "action": {
              "dtype": "float32",
              "shape": [action_dim],
              "names": list(ALL_51_JOINTS),
          },
          "episode_index": {"dtype": "int64", "shape": [1]},
          "frame_index": {"dtype": "int64", "shape": [1]},
          "timestamp": {"dtype": "float32", "shape": [1]},
          "next.done": {"dtype": "bool", "shape": [1]},
          "index": {"dtype": "int64", "shape": [1]},
          "task_index": {"dtype": "int64", "shape": [1]},
      },
  }
  (meta_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

  with open(meta_dir / "tasks.jsonl", "w", encoding="utf-8") as f:
    for task_name, t_idx in task_to_idx.items():
      f.write(json.dumps({"task_index": t_idx, "task": task_name}) + "\n")

  with open(meta_dir / "episodes.jsonl", "w", encoding="utf-8") as f:
    for row in episodes_meta:
      f.write(json.dumps(row) + "\n")

  with open(meta_dir / "episodes_stats.jsonl", "w", encoding="utf-8") as f:
    for row in episodes_stats:
      f.write(json.dumps(row) + "\n")

  if all_states:
    global_stats = {
        "observation.state": _compute_stats(np.vstack(all_states)),
        "action": _compute_stats(np.vstack(all_actions)),
    }
    (meta_dir / "stats.json").write_text(json.dumps(global_stats, indent=2), encoding="utf-8")

  return root
