"""Tier-3 hook: radar-derived ego-pose history in the format Alpamayo 2 Edge expects.

Per the model card (as summarised, not verified against the repo): 20 past ego
poses at 0.1 s steps from -1.9 s to 0 s, expressed in the ego frame AT QUERY
TIME, each a 3D translation + 3x3 rotation. This module only builds that array;
loading/running the model is done with NVlabs/alpamayo2-edge.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp


def interpolate_pose(poses: np.ndarray, times: np.ndarray, t: float) -> np.ndarray:
    """Pose at time t (slerp rotation, linear translation). poses: (K,4,4)."""
    times = np.asarray(times, float)
    if t < times[0] - 1e-9 or t > times[-1] + 1e-9:
        raise ValueError(f"t={t} outside [{times[0]}, {times[-1]}]")
    t = float(np.clip(t, times[0], times[-1]))
    slerp = Slerp(times, Rot.from_matrix(poses[:, :3, :3]))
    T = np.eye(4)
    T[:3, :3] = slerp([t]).as_matrix()[0]
    T[:3, 3] = [np.interp(t, times, poses[:, i, 3]) for i in range(3)]
    return T


def ego_history(poses: np.ndarray, times: np.ndarray, t_query: float,
                n: int = 20, dt: float = 0.1,
                T_body_sensor: np.ndarray | None = None):
    """Return (translations (n,3), rotations (n,3,3)) from -(n-1)dt to 0 in the
    ego frame at t_query. Radar rate (~13 Hz on nuScenes) differs from 0.1 s, so
    poses are interpolated. poses: sensor-frame world poses from trajectory_builder;
    pass T_body_sensor to convert to the vehicle body frame first.
    """
    P = np.asarray(poses, float)
    if T_body_sensor is not None:
        P = P @ np.linalg.inv(T_body_sensor)
    offs = -dt * np.arange(n - 1, -1, -1)           # -1.9 ... 0.0
    T_now = interpolate_pose(P, times, t_query)
    T_now_inv = np.linalg.inv(T_now)
    out = np.stack([T_now_inv @ interpolate_pose(P, times, t_query + o) for o in offs])
    return out[:, :3, 3], out[:, :3, :3]
