"""Export PyTorch RMA + BlindTerrain + Actor weights to C++ 'RMA1' binary format and verify parity."""
from __future__ import annotations

import ctypes
import pathlib
import struct

import numpy as np
import torch

from .constants import DEFAULT_JOINT_POS, HEIGHT_MAP_DIM, HISTORY_LEN, HIST_FEAT_DIM, NUM_JOINTS
from .models import ActorMLP, BlindTerrainEstimator, RMAHistoryEncoder


def export_rma1_weights(
    out_path: str | pathlib.Path,
    rma: RMAHistoryEncoder,
    terrain: BlindTerrainEstimator,
    actor: ActorMLP,
) -> None:
    tensors: list[tuple[str, np.ndarray]] = []

    def add_module(prefix: str, module: torch.nn.Module) -> None:
        for name, param in module.named_parameters():
            arr = param.detach().cpu().contiguous().numpy().astype(np.float32)
            tensors.append((f"{prefix}.{name}", arr))

    add_module("rma", rma)
    add_module("terrain", terrain)
    add_module("actor", actor)

    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(b"RMA1")
        f.write(struct.pack("<II", 1, len(tensors)))
        for name, arr in tensors:
            name_bytes = name.encode("utf-8")
            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)
            f.write(struct.pack("<I", arr.ndim))
            f.write(struct.pack(f"<{arr.ndim}I", *arr.shape))
            f.write(arr.tobytes(order="C"))


class LocoStateC(ctypes.Structure):
    _fields_ = [
        ("base_ang_vel", ctypes.c_float * 3),
        ("projected_gravity", ctypes.c_float * 3),
        ("base_lin_acc", ctypes.c_float * 3),
        ("q", ctypes.c_float * 12),
        ("dq", ctypes.c_float * 12),
        ("tau_meas", ctypes.c_float * 12),
        ("vel_cmd", ctypes.c_float * 3),
    ]


class LocoCommandC(ctypes.Structure):
    _fields_ = [
        ("action", ctypes.c_float * 12),
        ("q_target", ctypes.c_float * 12),
        ("tau_raw", ctypes.c_float * 12),
        ("tau_cmd", ctypes.c_float * 12),
        ("rma_latent", ctypes.c_float * 8),
        ("friction_est", ctypes.c_float),
        ("slope_x_est", ctypes.c_float),
        ("slope_y_est", ctypes.c_float),
        ("payload_kg_est", ctypes.c_float),
        ("height_map", ctypes.c_float * 99),
        ("foot_pos_body", ctypes.c_float * 12),
        ("foot_force_est", ctypes.c_float * 12),
        ("contact_prob", ctypes.c_float * 4),
        ("slip_ratio", ctypes.c_float * 4),
        ("winding_temp_c", ctypes.c_float * 12),
        ("max_winding_temp_c", ctypes.c_float),
        ("rate_clamped", ctypes.c_uint8 * 12),
        ("thermal_clamped", ctypes.c_uint8 * 12),
        ("emergency_fault", ctypes.c_uint8),
        ("inference_time_us", ctypes.c_double),
    ]


class CppControllerWrapper:
    """Thin ctypes wrapper around the compiled C++ 500 Hz shared library."""

    def __init__(self, lib_path: str | pathlib.Path, policy_decimation: int = 1) -> None:
        self._lib = ctypes.CDLL(str(lib_path))
        self._lib.loco_create.argtypes = [ctypes.c_int]
        self._lib.loco_create.restype = ctypes.c_void_p
        self._lib.loco_destroy.argtypes = [ctypes.c_void_p]
        self._lib.loco_load_weights.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._lib.loco_load_weights.restype = ctypes.c_int
        self._lib.loco_reset.argtypes = [ctypes.c_void_p, ctypes.c_float]
        self._lib.loco_step.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(LocoStateC),
            ctypes.POINTER(LocoCommandC),
        ]

        self._handle = self._lib.loco_create(policy_decimation)
        if not self._handle:
            raise RuntimeError("Failed to create C++ LocoHandle")

    def load_weights(self, path: str | pathlib.Path) -> None:
        ok = self._lib.loco_load_weights(self._handle, str(path).encode("utf-8"))
        if ok != 1:
            raise RuntimeError(f"C++ failed to load weights from {path}")

    def reset(self, initial_temp_c: float = 25.0) -> None:
        self._lib.loco_reset(self._handle, float(initial_temp_c))

    def step(
        self,
        base_ang_vel: np.ndarray,
        projected_gravity: np.ndarray,
        base_lin_acc: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
        tau_meas: np.ndarray,
        vel_cmd: np.ndarray,
    ) -> LocoCommandC:
        s = LocoStateC()
        s.base_ang_vel[:] = base_ang_vel.astype(np.float32)
        s.projected_gravity[:] = projected_gravity.astype(np.float32)
        s.base_lin_acc[:] = base_lin_acc.astype(np.float32)
        s.q[:] = q.astype(np.float32)
        s.dq[:] = dq.astype(np.float32)
        s.tau_meas[:] = tau_meas.astype(np.float32)
        s.vel_cmd[:] = vel_cmd.astype(np.float32)

        cmd = LocoCommandC()
        self._lib.loco_step(self._handle, ctypes.byref(s), ctypes.byref(cmd))
        return cmd

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.loco_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


def compute_kin_feat_numpy(q: np.ndarray, tau_meas: np.ndarray) -> np.ndarray:
    """Exact NumPy mirror of C++ BlindTerrainEstimator::compute_kinematics_and_forces."""
    hip_x = [0.190, 0.190, -0.190, -0.190]
    hip_y = [-0.055, 0.055, -0.055, 0.055]
    thigh_y = [-0.082, 0.082, -0.082, 0.082]
    l1 = 0.210
    l2 = 0.210

    foot_pos = np.zeros(12, dtype=np.float32)
    foot_force = np.zeros(12, dtype=np.float32)

    for leg in range(4):
        idx = leg * 3
        q0, q1, q2 = float(q[idx]), float(q[idx + 1]), float(q[idx + 2])
        s0, c0 = np.sin(q0), np.cos(q0)
        s1, c1 = np.sin(q1), np.cos(q1)
        q12 = q1 + q2
        s12, c12 = np.sin(q12), np.cos(q12)

        px_l = -l1 * s1 - l2 * s12
        py_l = thigh_y[leg]
        pz_l = -l1 * c1 - l2 * c12

        foot_pos[leg * 3 + 0] = hip_x[leg] + px_l
        foot_pos[leg * 3 + 1] = hip_y[leg] + py_l * c0 - pz_l * s0
        foot_pos[leg * 3 + 2] = py_l * s0 + pz_l * c0

        dpx_dq1 = -l1 * c1 - l2 * c12
        dpx_dq2 = -l2 * c12
        dpz_dq1 = l1 * s1 + l2 * s12
        dpz_dq2 = l2 * s12

        J = np.array(
            [
                [0.0, dpx_dq1, dpx_dq2],
                [-py_l * s0 - pz_l * c0, -dpz_dq1 * s0, -dpz_dq2 * s0],
                [py_l * c0 - pz_l * s0, dpz_dq1 * c0, dpz_dq2 * c0],
            ],
            dtype=np.float64,
        )
        tau_leg = tau_meas[idx : idx + 3].astype(np.float64)
        JJt = J @ J.T + 1e-4 * np.eye(3)
        f_grf = np.linalg.solve(JJt, -J @ tau_leg)
        foot_force[leg * 3 : leg * 3 + 3] = f_grf.astype(np.float32) * 0.01

    return np.concatenate([foot_pos, foot_force], axis=0)


def verify_cpp_parity(
    weights_path: str | pathlib.Path,
    lib_path: str | pathlib.Path,
    rma: RMAHistoryEncoder,
    terrain: BlindTerrainEstimator,
    actor: ActorMLP,
) -> float:
    """Step both PyTorch and compiled C++ over 35 random ticks and verify exact numerical parity."""
    rma.eval()
    terrain.eval()
    actor.eval()

    cpp = CppControllerWrapper(lib_path, policy_decimation=1)
    cpp.load_weights(weights_path)
    cpp.reset()

    rng = np.random.default_rng(123)
    hist = np.zeros((1, HIST_FEAT_DIM, HISTORY_LEN), dtype=np.float32)
    prev_action = np.zeros(NUM_JOINTS, dtype=np.float32)
    max_diff = 0.0

    with torch.no_grad():
        for _ in range(35):
            ang_vel = rng.normal(0, 0.5, size=3).astype(np.float32)
            grav = np.array([0.05, -0.04, -0.99], dtype=np.float32)
            grav /= np.linalg.norm(grav)
            acc = rng.normal(0, 1.0, size=3).astype(np.float32) + np.array([0, 0, 9.81], dtype=np.float32)
            q = DEFAULT_JOINT_POS + rng.normal(0, 0.15, size=12).astype(np.float32)
            dq = rng.normal(0, 1.5, size=12).astype(np.float32)
            tau = rng.normal(0, 8.0, size=12).astype(np.float32)
            cmd_vel = np.array([0.8, 0.1, -0.2], dtype=np.float32)

            frame = np.concatenate(
                [
                    ang_vel * 0.25,
                    grav,
                    acc * 0.10,
                    q - DEFAULT_JOINT_POS,
                    dq * 0.05,
                    tau / 35.0,
                    prev_action,
                ]
            )
            hist[:, :, :-1] = hist[:, :, 1:]
            hist[:, :, -1] = frame

            hist_t = torch.from_numpy(hist)
            kin_t = torch.from_numpy(compute_kin_feat_numpy(q, tau)).unsqueeze(0)
            z_pt, _ = rma(hist_t)
            hmap_pt, tlat_pt = terrain(hist_t, kin_t)
            base_obs = np.concatenate(
                [ang_vel * 0.25, grav, cmd_vel, q - DEFAULT_JOINT_POS, dq * 0.05, prev_action]
            )
            act_pt = actor(torch.from_numpy(base_obs).unsqueeze(0), z_pt, tlat_pt)
            act_pt_np = np.clip(act_pt.squeeze(0).numpy(), -3.0, 3.0)
            prev_action = act_pt_np.copy()

            c_cmd = cpp.step(ang_vel, grav, acc, q, dq, tau, cmd_vel)
            act_cpp = np.ctypeslib.as_array(c_cmd.action)
            z_cpp = np.ctypeslib.as_array(c_cmd.rma_latent)
            hmap_cpp = np.ctypeslib.as_array(c_cmd.height_map)

            max_diff = max(
                max_diff,
                float(np.max(np.abs(act_pt_np - act_cpp))),
                float(np.max(np.abs(z_pt.squeeze(0).numpy() - z_cpp))),
                float(np.max(np.abs(hmap_pt.squeeze(0).numpy() - hmap_cpp))),
            )

    cpp.close()
    return max_diff
