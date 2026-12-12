"""Ground-truth-free yaw self-calibration for a multi-radar Doppler odometry run.

Problem (Radar_ego_nvidia_yawbias.ipynb): a mounting-yaw error of about 1 deg that is opposite on front- and rear-facing
radars is read by the planar solver as rotation. It gives a yaw-rate bias that grows with speed (0.3 deg/s per m/s on
4c4fb504 and 6e14b54a), so RPE jumps to about 12 %. Fitting the offsets with the ground truth fixes it (oracle).

Model: the line of sight of sensor i is rotated by delta_i = a * cos(mount_yaw_i) about z (a is one number per clip, in
degrees; +a on forward-facing radars, -a on rear-facing, 0 on side radars). The correction `a` is chosen so that the Doppler
yaw rate agrees with an independent yaw-rate reference that does not depend on this calibration, by default the ICP yaw
rate of the hybrid (ICP initialised with the Doppler translation). Cost = mean of the clipped squared difference over the moving frames.

Safeguards: the correction is applied only if it lowers the cost by `min_gain` (relative) and is at least `min_abs_deg`;
otherwise the clip is left untouched. A noisy reference can therefore only leave a clip unchanged, not make it worse by much.
"""
from __future__ import annotations

import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from doppler_solver import planar_rows
from evaluation_runner import estimate, SPECS


def mount_yaws(sc: dict, ext: dict) -> np.ndarray:
    """Yaw [rad] of each sensor of the scene in the rig frame, from the extrinsic rotation (sensor -> rig)."""
    return np.array([np.arctan2(ext[s][0][1, 0], ext[s][0][0, 0]) for s in sc["sensors"]])


def apply_deltas(sc: dict, ext: dict, deltas) -> list:
    """New list of H matrices where the LOS of sensor i is rotated by deltas[i] [rad] about z (levers unchanged)."""
    out = []
    for H, rid in zip(sc["H"], sc["rid"]):
        H2 = H.copy()
        for si, dl in enumerate(deltas):
            if dl == 0: continue
            m = rid == si
            if m.any():
                c, s_ = np.cos(dl), np.sin(dl); r = -H[m, :2]
                rr = np.column_stack([r[:, 0] * c - r[:, 1] * s_, r[:, 0] * s_ + r[:, 1] * c, np.zeros(m.sum())])
                H2[m] = planar_rows(rr, ext[sc["sensors"][si]][1][:2])
        out.append(H2)
    return out


def solve_at(sc: dict, idx, Hs=None, sigma: float = 0.10, sigma_vy: float = 0.3, kernel: str = "cauchy") -> np.ndarray:
    """IRLS+prior twist at the frames `idx` (NaN where the frame has too few points)."""
    Hs = sc["H"] if Hs is None else Hs; out = np.full((len(idx), 3), np.nan)
    for j, k in enumerate(idx):
        xk, _ = estimate(Hs[k], sc["y"][k], sc["rid"][k], SPECS["IRLS+prior"], sigma, sigma_vy, 6, kernel=kernel)
        if xk is not None: out[j] = xk
    return out


def calibrate(sc: dict, ext: dict, wz_ref, grid_deg=None, min_speed: float = 3.0, cap_dps: float = 5.0, min_gain: float = 0.15,
              min_abs_deg: float = 0.3, min_frames: int = 30, stride: int = 2, **kw):
    """Returns (deltas [rad per sensor], info). wz_ref: reference yaw rate [rad/s] per frame (len = len(sc['t']))."""
    grid = np.arange(-3.0, 3.01, 1.0) if grid_deg is None else np.asarray(grid_deg, float)
    cosp = np.cos(mount_yaws(sc, ext)); zero = np.zeros(len(cosp))
    all_idx = np.arange(len(sc["t"])); xi0 = solve_at(sc, all_idx, **kw)
    speed = np.hypot(xi0[:, 0], xi0[:, 1]); use = np.where(np.nan_to_num(speed) > min_speed)[0][::stride]
    info = dict(a_deg=0.0, applied=False, n_frames=int(len(use)), gain=0.0, cost0=np.nan, cost_best=np.nan)
    if len(use) < min_frames: info["reason"] = "too few moving frames"; return zero, info
    cap = np.radians(cap_dps); ref = np.asarray(wz_ref, float)[use]

    def cost(a_deg):
        Hs = None if a_deg == 0 else apply_deltas(sc, ext, np.radians(a_deg) * cosp)
        e = solve_at(sc, use, Hs, **kw)[:, 2] - ref
        return float(np.nanmean(np.minimum(e ** 2, cap ** 2)))

    costs = np.array([cost(a) for a in grid]); i = int(np.argmin(costs)); a = float(grid[i])
    if 0 < i < len(grid) - 1:
        y0, y1, y2 = costs[i - 1:i + 2]; den = y0 - 2 * y1 + y2
        if den > 1e-12: a += float(grid[1] - grid[0]) * 0.5 * (y0 - y2) / den
    c0 = cost(0.0); cb = cost(a); gain = 1.0 - cb / c0 if c0 > 0 else 0.0
    info.update(a_deg=a, cost0=c0, cost_best=cb, gain=float(gain), curve=dict(zip(grid.tolist(), costs.round(6).tolist())), at_edge=bool(i in (0, len(grid) - 1)))
    if gain >= min_gain and abs(a) >= min_abs_deg:
        info["applied"] = True; return np.radians(a) * cosp, info
    info["reason"] = "gain or size below threshold"; return zero, info


def reference_yaw_rate(sc: dict, xi_doppler=None, max_pts: int = 3000) -> np.ndarray:
    """Yaw rate from the hybrid (ICP rotation initialised by the Doppler translation); needs sc['pts'] in the ego frame."""
    from hybrid import hybrid_trajectory
    if xi_doppler is None: xi_doppler = solve_at(sc, np.arange(len(sc["t"])))
    xi_doppler = np.where(np.isfinite(xi_doppler), xi_doppler, 0.0)
    pts = [p[::max(1, len(p) // max_pts)] for p in sc["pts"]]
    return hybrid_trajectory(pts, sc["t"], xi_doppler)[1][:, 2]


def self_calibrate(sc: dict, ext: dict, wz_ref=None, **kw):
    """(scene with corrected H, info). Uses the hybrid ICP yaw rate as reference when wz_ref is None."""
    if wz_ref is None: wz_ref = reference_yaw_rate(sc)
    deltas, info = calibrate(sc, ext, wz_ref, **kw)
    info["deltas_deg"] = np.degrees(deltas).round(3).tolist()
    return dict(sc, H=apply_deltas(sc, ext, deltas)), info
