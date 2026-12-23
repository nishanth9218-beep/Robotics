"""Comprehensive tests for Humanoid Teleoperation, Retargeting, Balance QP & Export."""

from __future__ import annotations

import asyncio
import json
import pathlib
import sys
import threading
import time
import h5py
import mujoco
import numpy as np
import pyarrow.parquet as pq
import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
  sys.path.insert(0, str(_SRC))

from humanoid_teleop.dataset import (
    DatasetRecorder,
    export_episodes_hdf5,
    export_episodes_lerobot,
)
from humanoid_teleop.inputs import (
    OneEuroFilter,
    Quest3WebSocketBridge,
    SyntheticHumanGenerator,
    landmarks_to_human_pose,
    parse_quest3_packet,
    webxr_to_mujoco_pos,
)
from humanoid_teleop.pipeline import HumanoidTeleopPipeline
from humanoid_teleop.scene import ASSET_MODEL_XML, build_teleop_scene_spec
from humanoid_teleop.types import HumanLimbCalibration


def test_humanoid_asset_and_scene_compile() -> None:
  m_asset = mujoco.MjModel.from_xml_path(str(ASSET_MODEL_XML))
  assert m_asset.nq == 51
  assert m_asset.nu == 51
  assert float(np.sum(m_asset.body_mass[1:])) > 50.0

  d_asset = mujoco.MjData(m_asset)
  mujoco.mj_resetDataKeyframe(m_asset, d_asset, 0)
  mujoco.mj_forward(m_asset, d_asset)
  assert d_asset.ncon == 0

  spec, watched = build_teleop_scene_spec(include_workbench=True)
  assert len(watched) == 1
  m_scene = spec.compile()
  assert m_scene.nu == 51


def test_whole_body_balance_qp_prevents_tip_over_during_far_reach() -> None:
  # With Whole-Body Balance QP enabled, humanoid stays balanced across all 4 seconds
  pipe_bal = HumanoidTeleopPipeline(enable_balance_qp=True, enable_self_collision=True)
  gen = SyntheticHumanGenerator(preset="far_forward_reach")
  bal_flags = []
  ctrl_latencies = []
  for k in range(200):
    tel = pipe_bal.step(gen.sample(k * 0.02))
    bal_flags.append(tel.is_balanced)
    ctrl_latencies.append(tel.retarget_latency_ms + tel.balance_qp_latency_ms)

  assert all(bal_flags), "Humanoid should never tip over when Balance QP is active"
  assert np.percentile(ctrl_latencies, 95) < 25.0

  # Without Whole-Body Balance QP, far forward reach tips the humanoid forward onto its face
  pipe_naive = HumanoidTeleopPipeline(enable_balance_qp=False, enable_self_collision=True)
  gen_naive = SyntheticHumanGenerator(preset="far_forward_reach")
  for k in range(200):
    tel_n = pipe_naive.step(gen_naive.sample(k * 0.02))
  assert not tel_n.is_balanced, "Uncompensated far reach should tip forward without Balance QP"


def test_morphology_scaling_across_operator_heights() -> None:
  short_op = HumanLimbCalibration(shoulder_width=0.35, upper_arm_length=0.24, forearm_length=0.22)
  tall_op = HumanLimbCalibration(shoulder_width=0.49, upper_arm_length=0.35, forearm_length=0.32)

  for calib in (short_op, tall_op):
    pipe = HumanoidTeleopPipeline(enable_balance_qp=True, enable_self_collision=True)
    gen = SyntheticHumanGenerator(preset="dual_arm_wave", calibration=calib)
    for k in range(80):
      tel = pipe.step(gen.sample(k * 0.02))
    assert tel.is_balanced
    assert tel.left_wrist_err_m < 0.08
    assert tel.right_wrist_err_m < 0.08


def test_self_collision_cbf_avoids_arm_penetration() -> None:
  pipe_sc = HumanoidTeleopPipeline(enable_balance_qp=True, enable_self_collision=True)
  gen_sc = SyntheticHumanGenerator(preset="cross_arm_collision_test")
  dists_sc = [pipe_sc.step(gen_sc.sample(k * 0.02)).min_self_collision_dist_m for k in range(150)]

  pipe_nosc = HumanoidTeleopPipeline(enable_balance_qp=True, enable_self_collision=False)
  gen_nosc = SyntheticHumanGenerator(preset="cross_arm_collision_test")
  dists_nosc = [pipe_nosc.step(gen_nosc.sample(k * 0.02)).min_self_collision_dist_m for k in range(150)]

  assert min(dists_sc) >= -0.001
  assert min(dists_sc) > min(dists_nosc)


def test_quest3_and_webcam_input_adapters() -> None:
  # Verify WebXR basis transform (+X right, +Y up, -Z forward -> +X forward, +Y left, +Z up)
  mj_fwd = webxr_to_mujoco_pos([0.0, 1.0, -0.5])
  np.testing.assert_allclose(mj_fwd, [0.5, 0.0, 1.0], atol=1e-6)

  pkt = {
      "timestamp_s": 1.25,
      "head": {"pos": [0.0, 1.62, 0.0], "quat": [0.0, 0.0, 0.0, 1.0]},
      "left_hand": {"pos": [-0.20, 1.20, -0.35], "quat": [0.0, 0.0, 0.0, 1.0]},
      "right_hand": {"pos": [0.20, 1.20, -0.35], "quat": [0.0, 0.0, 0.0, 1.0]},
      "left_fingers": {"thumb": 0.9, "index": 0.8, "middle": 0.2, "ring": 0.2, "pinky": 0.1},
  }
  q_frame = parse_quest3_packet(pkt)
  assert q_frame.source == "quest3_webxr"
  assert np.isclose(q_frame.left_hand.position[0], 0.35)
  assert np.isclose(q_frame.left_fingers.thumb, 0.9)

  # Live WebSocket bridge loopback test
  bridge = Quest3WebSocketBridge(host="127.0.0.1", port=18765)
  bridge.start()
  time.sleep(0.15)
  try:
    async def send_one() -> None:
      import websockets
      async with websockets.connect("ws://127.0.0.1:18765") as ws:
        await ws.send(json.dumps(pkt))
        await asyncio.sleep(0.05)

    asyncio.run(send_one())
    rx = bridge.get_latest_frame()
    assert rx is not None
    assert rx.source == "quest3_webxr"
  finally:
    bridge.stop()

  # Webcam MediaPipe landmark converter + OneEuroFilter
  lm = np.zeros((33, 3), dtype=np.float64)
  lm[0] = [0.0, -0.70, 0.0]     # nose
  lm[11] = [0.20, -0.50, 0.0]   # left shoulder (in MP +X right? wait: converted y=-x)
  lm[12] = [-0.20, -0.50, 0.0]
  lm[13] = [0.22, -0.25, -0.10]
  lm[14] = [-0.22, -0.25, -0.10]
  lm[15] = [0.20, -0.20, -0.35]
  lm[16] = [-0.20, -0.20, -0.35]
  lm[23] = [0.10, 0.0, 0.0]
  lm[24] = [-0.10, 0.0, 0.0]
  w_frame = landmarks_to_human_pose(lm, timestamp_s=0.5)
  assert w_frame.source == "webcam"
  assert w_frame.left_hand.position[0] > 0.25

  filt = OneEuroFilter()
  y0 = filt(np.array([1.0, 2.0, 3.0]), 0.0)
  y1 = filt(np.array([1.1, 2.0, 3.0]), 0.02)
  assert y1[0] > y0[0] and y1[0] < 1.1


def test_hdf5_and_lerobot_dataset_export(tmp_path: pathlib.Path) -> None:
  pipe = HumanoidTeleopPipeline(enable_balance_qp=True, enable_self_collision=True)
  recorder = DatasetRecorder(pipe.model, fps=50)

  for preset in ("far_forward_reach", "squat_and_pick"):
    pipe.reset()
    gen = SyntheticHumanGenerator(preset=preset)
    recorder.start_episode(task_name=preset, source="synthetic")
    for k in range(50):
      tel = pipe.step(gen.sample(k * 0.02))
      recorder.record_step(pipe.data, tel)
    ep = recorder.finish_episode(keep_only_clean=True)
    assert ep is not None
    assert ep.num_frames == 50

  h5_path = export_episodes_hdf5(recorder.episodes, tmp_path / "demos.hdf5")
  with h5py.File(h5_path, "r") as f:
    assert f["data"].attrs["total"] == 100
    assert f["data/demo_0/obs/joint_pos"].shape == (50, 51)
    assert f["data/demo_0/actions"].shape == (50, 51)
    assert bool(f["data/demo_0"].attrs["is_clean"])

  lr_dir = export_episodes_lerobot(recorder.episodes, tmp_path / "lerobot")
  info = json.loads((lr_dir / "meta/info.json").read_text())
  assert info["total_episodes"] == 2
  assert info["total_frames"] == 100
  table = pq.read_table(lr_dir / "data/chunk-000/episode_000000.parquet")
  assert table.num_rows == 50
  assert "observation.state" in table.column_names
  assert "action" in table.column_names
