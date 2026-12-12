"""Metric BEV pillar grid from 4D radar points (N,5): x y z vr rcs.

Channels (C=4): 0 occupancy (count>0), 1 max height z, 2 mean v_r, 3 mean RCS.
Default: x in [0, 51.2) m forward, y in [-25.6, 25.6) m, 0.2 m cells -> 256x256.
Row index = x (forward), column index = y.
"""
from __future__ import annotations

import numpy as np

CHANNELS = ("occupancy", "max_z", "mean_vr", "mean_rcs")


def points_to_bev(pts: np.ndarray, x_range=(0.0, 51.2), y_range=(-25.6, 25.6),
                  res: float = 0.2, mask: np.ndarray | None = None,
                  vr_override: np.ndarray | None = None) -> np.ndarray:
    """Return float32 tensor (4, H, W).

    mask: optional bool (N,) keeping only these points (e.g. the IRLS static inliers).
    vr_override: optional (N,) replacing v_r (e.g. ego-compensated residual).
    """
    pts = np.asarray(pts, dtype=float)
    vr = pts[:, 3] if vr_override is None else np.asarray(vr_override, float)
    if mask is not None:
        pts, vr = pts[mask], vr[mask]
    H = int(round((x_range[1] - x_range[0]) / res))
    W = int(round((y_range[1] - y_range[0]) / res))
    ix = np.floor((pts[:, 0] - x_range[0]) / res).astype(int)
    iy = np.floor((pts[:, 1] - y_range[0]) / res).astype(int)
    ok = (ix >= 0) & (ix < H) & (iy >= 0) & (iy < W)
    ix, iy, z, v, rcs = ix[ok], iy[ok], pts[ok, 2], vr[ok], pts[ok, 4]
    flat = ix * W + iy

    cnt = np.bincount(flat, minlength=H * W).astype(float)
    sv = np.bincount(flat, weights=v, minlength=H * W)
    sr = np.bincount(flat, weights=rcs, minlength=H * W)
    mz = np.full(H * W, -np.inf)
    np.maximum.at(mz, flat, z)
    occ = cnt > 0
    nz = np.maximum(cnt, 1)

    bev = np.zeros((4, H * W), dtype=np.float32)
    bev[0] = occ
    bev[1] = np.where(occ, mz, 0.0)
    bev[2] = np.where(occ, sv / nz, 0.0)
    bev[3] = np.where(occ, sr / nz, 0.0)
    return bev.reshape(4, H, W)


def bev_to_xy(ix: np.ndarray, iy: np.ndarray, x_range=(0.0, 51.2),
              y_range=(-25.6, 25.6), res: float = 0.2):
    """Cell indices -> metric cell-centre coordinates."""
    return x_range[0] + (ix + 0.5) * res, y_range[0] + (iy + 0.5) * res
