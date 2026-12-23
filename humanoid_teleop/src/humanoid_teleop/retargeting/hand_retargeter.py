"""Maps normalized human finger curls to 10-DoF per hand dexterous joint angles."""

from __future__ import annotations

import numpy as np

from humanoid_teleop.types import FingerCurlState


class HandRetargeter:
  """Low-latency finger retargeter with exponential smoothing."""

  def __init__(self, alpha: float = 0.45) -> None:
    self.alpha = float(np.clip(alpha, 0.05, 1.0))
    self._prev_left = np.zeros(10, dtype=np.float64)
    self._prev_right = np.zeros(10, dtype=np.float64)
    self._initialized = False

  @staticmethod
  def _curls_to_joints(curls: FingerCurlState) -> np.ndarray:
    c = np.clip(curls.as_array(), 0.0, 1.0)
    # Order matches model.xml: thumb (cmc, mcp), index/middle/ring/pinky (mcp, pip)
    return np.array(
        [
            c[0] * 1.18,
            c[0] * 1.25,
            c[1] * 1.45,
            c[1] * 1.55,
            c[2] * 1.45,
            c[2] * 1.55,
            c[3] * 1.45,
            c[3] * 1.55,
            c[4] * 1.45,
            c[4] * 1.55,
        ],
        dtype=np.float64,
    )

  def retarget(
      self,
      left_curls: FingerCurlState,
      right_curls: FingerCurlState,
  ) -> tuple[np.ndarray, np.ndarray]:
    l_raw = self._curls_to_joints(left_curls)
    r_raw = self._curls_to_joints(right_curls)
    if not self._initialized:
      self._prev_left = l_raw
      self._prev_right = r_raw
      self._initialized = True
    else:
      self._prev_left = self.alpha * l_raw + (1.0 - self.alpha) * self._prev_left
      self._prev_right = self.alpha * r_raw + (1.0 - self.alpha) * self._prev_right
    return self._prev_left.copy(), self._prev_right.copy()
