"""CLI runner for headless benchmarking, dataset generation, and live Quest 3 / Webcam teleop."""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
  sys.path.insert(0, str(_SRC))

from humanoid_teleop.dataset import (  # noqa: E402
    DatasetRecorder,
    export_episodes_hdf5,
    export_episodes_lerobot,
)
from humanoid_teleop.inputs import (  # noqa: E402
    PRESET_NAMES,
    Quest3WebSocketBridge,
    SyntheticHumanGenerator,
    WebcamPoseTracker,
)
from humanoid_teleop.pipeline import HumanoidTeleopPipeline  # noqa: E402


def main() -> None:
  parser = argparse.ArgumentParser(description="Humanoid Whole-Body Teleoperation Pipeline")
  parser.add_argument("--source", choices=("synthetic", "quest3", "webcam"), default="synthetic")
  parser.add_argument("--preset", choices=PRESET_NAMES, default="far_forward_reach")
  parser.add_argument("--duration", type=float, default=4.0, help="Seconds per episode")
  parser.add_argument("--no-balance-qp", action="store_true", help="Disable Whole-Body Balance QP")
  parser.add_argument("--no-self-collision", action="store_true", help="Disable self-collision CBF")
  parser.add_argument("--export-dir", type=str, default=str(_ROOT / "exports"))
  parser.add_argument("--record-rgb", action="store_true", help="Capture head_cam RGB frames")
  parser.add_argument("--port", type=int, default=8765, help="Quest 3 WebSocket port")
  args = parser.parse_args()

  pipe = HumanoidTeleopPipeline(
      enable_balance_qp=not args.no_balance_qp,
      enable_self_collision=not args.no_self_collision,
  )
  recorder = DatasetRecorder(pipe.model, fps=50, record_head_rgb=args.record_rgb)

  bridge: Quest3WebSocketBridge | None = None
  webcam: WebcamPoseTracker | None = None
  if args.source == "quest3":
    bridge = Quest3WebSocketBridge(port=args.port)
    bridge.start()
    print(f"Listening for Meta Quest 3 WebXR stream on ws://0.0.0.0:{args.port} ...")
  elif args.source == "webcam":
    webcam = WebcamPoseTracker()
    webcam.start()
    print("Started single-webcam tracker...")

  synth = SyntheticHumanGenerator(preset=args.preset)
  recorder.start_episode(task_name=args.preset, source=args.source)

  n_steps = int(round(args.duration / pipe.control_dt))
  latencies: list[float] = []
  ctrl_latencies: list[float] = []
  margins: list[float] = []
  self_dists: list[float] = []

  try:
    for k in range(n_steps):
      frame = None
      if bridge is not None:
        frame = bridge.get_latest_frame()
      elif webcam is not None:
        frame = webcam.get_latest_frame()
      if frame is None:
        frame = synth.sample(k * pipe.control_dt)

      tel = pipe.step(frame)
      recorder.record_step(pipe.data, tel)
      latencies.append(tel.total_latency_ms)
      ctrl_latencies.append(tel.retarget_latency_ms + tel.balance_qp_latency_ms)
      margins.append(tel.support_margin_m)
      self_dists.append(tel.min_self_collision_dist_m)
      if args.source != "synthetic":
        time.sleep(max(0.0, pipe.control_dt - tel.total_latency_ms / 1000.0))
  finally:
    if bridge is not None:
      bridge.stop()
    if webcam is not None:
      webcam.stop()

  ep = recorder.finish_episode(keep_only_clean=False)
  recorder.close()

  out_dir = pathlib.Path(args.export_dir)
  if ep is not None:
    h5_path = export_episodes_hdf5([ep], out_dir / "teleop_dataset.hdf5")
    lr_path = export_episodes_lerobot([ep], out_dir / "lerobot_dataset")
    print(f"Exported HDF5:    {h5_path}")
    print(f"Exported LeRobot: {lr_path}")

  print(
      f"Summary ({args.preset}, balance_qp={not args.no_balance_qp}):\n"
      f"  Frames: {n_steps} | Clean: {ep.is_clean if ep else False}\n"
      f"  Control Latency p50/p95: {np.median(ctrl_latencies):.2f} / {np.percentile(ctrl_latencies, 95):.2f} ms\n"
      f"  Total Loop p50/p95:      {np.median(latencies):.2f} / {np.percentile(latencies, 95):.2f} ms\n"
      f"  Min Support Margin:      {min(margins) * 100:.2f} cm (end: {margins[-1] * 100:.2f} cm)\n"
      f"  Min Self-Collision Dist: {min(self_dists) * 100:.2f} cm"
  )


if __name__ == "__main__":
  main()
