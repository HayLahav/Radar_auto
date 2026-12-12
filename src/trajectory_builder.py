"""SE(3) dead-reckoning from per-frame body twists.

T_{k+1} = T_k Exp([v_k; w_k]^ dt)   (right-multiplied body-frame twist).

Radar Doppler alone does not observe w (spec 2.1: rotation about the antenna
origin gives zero radial velocity), so w must come from an external source
(gyro / yaw-rate prior / scan matching); default is zero.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as Rot


def se3_exp(v: np.ndarray, w: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """Closed-form SE(3) exponential of twist (v, w)*dt -> 4x4."""
    v = np.asarray(v, float) * dt
    w = np.asarray(w, float) * dt
    th = np.linalg.norm(w)
    R = Rot.from_rotvec(w).as_matrix()
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-8:
        V = np.eye(3) + 0.5 * K
    else:
        V = (np.eye(3) + (1 - np.cos(th)) / th**2 * K
             + (th - np.sin(th)) / th**3 * K @ K)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = V @ v
    return T


def integrate(velocities: np.ndarray, times: np.ndarray,
              omegas: np.ndarray | None = None, T0: np.ndarray | None = None,
              T_bs: np.ndarray | None = None) -> np.ndarray:
    """Accumulate poses. velocities: (K,3) in sensor frame for interval k->k+1.

    times: (K+1,) timestamps. T_bs: 4x4 sensor->body extrinsic; if given, the
    returned trajectory is the BODY pose (T_s = T_b T_bs  =>  twist conjugated).
    Returns (K+1, 4, 4) poses of the sensor (or body if T_bs given).
    """
    velocities = np.asarray(velocities, float)
    K = len(velocities)
    omegas = np.zeros((K, 3)) if omegas is None else np.asarray(omegas, float)
    dts = np.diff(np.asarray(times, float))
    assert len(dts) == K, "times must have K+1 entries"
    T = np.eye(4) if T0 is None else np.asarray(T0, float).copy()
    out = np.empty((K + 1, 4, 4))
    out[0] = T
    for k in range(K):
        T = T @ se3_exp(velocities[k], omegas[k], dts[k])
        out[k + 1] = T
    if T_bs is not None:
        Tinv = np.linalg.inv(T_bs)
        out = np.einsum("kij,jl->kil", out, Tinv)  # sensor pose -> body pose
    return out


def poses_to_tum(poses: np.ndarray, times: np.ndarray) -> np.ndarray:
    """(K,8) rows [t x y z qx qy qz qw] — the format `evo_traj tum` / `evo_ape tum` reads."""
    q = Rot.from_matrix(poses[:, :3, :3]).as_quat()  # xyzw
    return np.column_stack([times, poses[:, :3, 3], q])


def save_tum(path: str, poses: np.ndarray, times: np.ndarray) -> None:
    np.savetxt(path, poses_to_tum(poses, times), fmt="%.9f")
