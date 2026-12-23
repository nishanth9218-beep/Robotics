"""ctypes bridge to the C++20 tactile_rt_c shared library."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
import platform
import struct
import numpy as np


OBS_DIM = 66
ACT_DIM = 6


def _find_shared_lib() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    candidates = [
        repo_root / "build" / "lib" / f"libtactile_rt_c{ext}",
        repo_root / "build" / f"libtactile_rt_c{ext}",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find libtactile_rt_c{ext}. Build C++ targets first with CMake."
    )


class TactileRtConfigC(ctypes.Structure):
    _fields_ = [
        ("task_mode", ctypes.c_int),
        ("kp_trans", ctypes.c_double * 3),
        ("kp_rot", ctypes.c_double * 3),
        ("virtual_mass", ctypes.c_double * 3),
        ("virtual_inertia", ctypes.c_double * 3),
        ("damping_ratio", ctypes.c_double),
        ("max_force_n", ctypes.c_double),
        ("max_torque_nm", ctypes.c_double),
        ("max_residual_pos_m", ctypes.c_double),
        ("max_residual_rot_rad", ctypes.c_double),
        ("nominal_preload_n", ctypes.c_double),
        ("latch_peak_min_n", ctypes.c_double),
        ("latch_drop_delta_n", ctypes.c_double),
        ("dt_s", ctypes.c_double),
        ("policy_decimation", ctypes.c_int),
        ("enable_residual_policy", ctypes.c_int),
        ("enable_spiral_search", ctypes.c_int),
    ]


class TactileRtSensorC(ctypes.Structure):
    _fields_ = [
        ("pos", ctypes.c_double * 3),
        ("quat_wxyz", ctypes.c_double * 4),
        ("vel_lin", ctypes.c_double * 3),
        ("vel_ang", ctypes.c_double * 3),
        ("ft_force", ctypes.c_double * 3),
        ("ft_torque", ctypes.c_double * 3),
        ("tactile", ctypes.c_double * 16),
        ("sim_time_s", ctypes.c_double),
    ]


class TactileRtOutputC(ctypes.Structure):
    _fields_ = [
        ("cmd_force", ctypes.c_double * 3),
        ("cmd_torque", ctypes.c_double * 3),
        ("target_pos", ctypes.c_double * 3),
        ("target_quat_wxyz", ctypes.c_double * 4),
        ("clamped_residual", ctypes.c_double * 6),
        ("obs", ctypes.c_double * OBS_DIM),
        ("energy_tank_j", ctypes.c_double),
        ("safety_clamped", ctypes.c_int),
        ("latch_detected", ctypes.c_int),
        ("latch_phase", ctypes.c_int),
    ]


@dataclass
class CppPipelineConfig:
    task_mode: int = 0  # 0 = USB-C blind, 1 = DDR5 snap-fit
    kp_trans: tuple[float, float, float] = (2800.0, 2800.0, 700.0)
    kp_rot: tuple[float, float, float] = (20.0, 20.0, 16.0)
    virtual_mass: tuple[float, float, float] = (1.5, 1.5, 1.5)
    virtual_inertia: tuple[float, float, float] = (0.04, 0.04, 0.04)
    damping_ratio: float = 1.0
    max_force_n: float = 60.0
    max_torque_nm: float = 4.5
    max_residual_pos_m: float = 0.00090
    max_residual_rot_rad: float = 0.025
    nominal_preload_n: float = -2.2
    latch_peak_min_n: float = 28.0
    latch_drop_delta_n: float = 10.0
    dt_s: float = 0.001
    policy_decimation: int = 20
    enable_residual_policy: bool = True
    enable_spiral_search: bool = True


class CppTactileRtController:
    """Thin ctypes wrapper executing the exact C++20 InsertionPipeline."""

    def __init__(self, cfg: CppPipelineConfig | None = None) -> None:
        lib_path = _find_shared_lib()
        self._lib = ctypes.CDLL(str(lib_path))

        self._lib.tactile_rt_create.argtypes = [ctypes.POINTER(TactileRtConfigC)]
        self._lib.tactile_rt_create.restype = ctypes.c_void_p

        self._lib.tactile_rt_destroy.argtypes = [ctypes.c_void_p]
        self._lib.tactile_rt_destroy.restype = None

        self._lib.tactile_rt_load_weights.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._lib.tactile_rt_load_weights.restype = ctypes.c_int

        self._lib.tactile_rt_reset.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.tactile_rt_reset.restype = None

        self._lib.tactile_rt_step.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(TactileRtSensorC),
            ctypes.POINTER(TactileRtOutputC),
        ]
        self._lib.tactile_rt_step.restype = None

        self._lib.tactile_rt_step_with_residual.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(TactileRtSensorC),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(TactileRtOutputC),
        ]
        self._lib.tactile_rt_step_with_residual.restype = None

        cfg = cfg or CppPipelineConfig()
        c_cfg = TactileRtConfigC()
        c_cfg.task_mode = cfg.task_mode
        for i in range(3):
            c_cfg.kp_trans[i] = cfg.kp_trans[i]
            c_cfg.kp_rot[i] = cfg.kp_rot[i]
            c_cfg.virtual_mass[i] = cfg.virtual_mass[i]
            c_cfg.virtual_inertia[i] = cfg.virtual_inertia[i]
        c_cfg.damping_ratio = cfg.damping_ratio
        c_cfg.max_force_n = cfg.max_force_n
        c_cfg.max_torque_nm = cfg.max_torque_nm
        c_cfg.max_residual_pos_m = cfg.max_residual_pos_m
        c_cfg.max_residual_rot_rad = cfg.max_residual_rot_rad
        c_cfg.nominal_preload_n = cfg.nominal_preload_n
        c_cfg.latch_peak_min_n = cfg.latch_peak_min_n
        c_cfg.latch_drop_delta_n = cfg.latch_drop_delta_n
        c_cfg.dt_s = cfg.dt_s
        c_cfg.policy_decimation = cfg.policy_decimation
        c_cfg.enable_residual_policy = 1 if cfg.enable_residual_policy else 0
        c_cfg.enable_spiral_search = 1 if cfg.enable_spiral_search else 0

        self._handle = self._lib.tactile_rt_create(ctypes.byref(c_cfg))

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.tactile_rt_destroy(self._handle)
            self._handle = None

    def load_weights(self, path: str | Path) -> bool:
        ok = self._lib.tactile_rt_load_weights(self._handle, str(path).encode("utf-8"))
        return bool(ok)

    def reset(self, start_pos: np.ndarray, start_quat_wxyz: np.ndarray) -> None:
        pos_c = (ctypes.c_double * 3)(*start_pos.tolist())
        quat_c = (ctypes.c_double * 4)(*start_quat_wxyz.tolist())
        self._lib.tactile_rt_reset(self._handle, pos_c, quat_c)

    def step(
        self,
        pos: np.ndarray,
        quat_wxyz: np.ndarray,
        vel_lin: np.ndarray,
        vel_ang: np.ndarray,
        ft_force: np.ndarray,
        ft_torque: np.ndarray,
        tactile: np.ndarray,
        sim_time_s: float,
        external_residual: np.ndarray | None = None,
    ) -> dict[str, np.ndarray | float | bool | int]:
        s = TactileRtSensorC()
        for i in range(3):
            s.pos[i] = float(pos[i])
            s.vel_lin[i] = float(vel_lin[i])
            s.vel_ang[i] = float(vel_ang[i])
            s.ft_force[i] = float(ft_force[i])
            s.ft_torque[i] = float(ft_torque[i])
        for i in range(4):
            s.quat_wxyz[i] = float(quat_wxyz[i])
        for i in range(16):
            s.tactile[i] = float(tactile[i])
        s.sim_time_s = float(sim_time_s)

        out = TactileRtOutputC()
        if external_residual is None:
            self._lib.tactile_rt_step(self._handle, ctypes.byref(s), ctypes.byref(out))
        else:
            res_c = (ctypes.c_double * 6)(*[float(x) for x in external_residual])
            self._lib.tactile_rt_step_with_residual(self._handle, ctypes.byref(s), res_c, ctypes.byref(out))
        return {
            "cmd_force": np.ctypeslib.as_array(out.cmd_force).copy(),
            "cmd_torque": np.ctypeslib.as_array(out.cmd_torque).copy(),
            "target_pos": np.ctypeslib.as_array(out.target_pos).copy(),
            "target_quat_wxyz": np.ctypeslib.as_array(out.target_quat_wxyz).copy(),
            "clamped_residual": np.ctypeslib.as_array(out.clamped_residual).copy(),
            "obs": np.ctypeslib.as_array(out.obs).copy(),
            "energy_tank_j": float(out.energy_tank_j),
            "safety_clamped": bool(out.safety_clamped),
            "latch_detected": bool(out.latch_detected),
            "latch_phase": int(out.latch_phase),
        }


def save_trt1_binary(
    path: str | Path,
    obs_mean: np.ndarray,
    obs_inv_std: np.ndarray,
    w0: np.ndarray,
    b0: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> None:
    """Write weights in deterministic little-endian TRT1 binary format for C++ ResidualMlpPolicy."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert obs_mean.shape == (OBS_DIM,)
    assert obs_inv_std.shape == (OBS_DIM,)
    assert w0.shape == (64, OBS_DIM) and b0.shape == (64,)
    assert w1.shape == (64, 64) and b1.shape == (64,)
    assert w2.shape == (ACT_DIM, 64) and b2.shape == (ACT_DIM,)

    with open(path, "wb") as f:
        f.write(b"TRT1")
        f.write(struct.pack("<4I", OBS_DIM, 64, 64, ACT_DIM))
        for arr in (obs_mean, obs_inv_std, w0, b0, w1, b1, w2, b2):
            f.write(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
