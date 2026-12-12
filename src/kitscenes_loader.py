"""KITScenes-Multimodal (radar + poses only) -> the same scene dict as `nvidia_loader.build_scene`, so the
Doppler solver, ICP, NDT, the hybrid and the metrics run unchanged.

Layout seen by the probe notebook (one scene directory, downloaded with `--components none --no-aerial`):
  poses.txt                 "t x y z qx qy qz qw" per row, 10 Hz, world frame, pose of the reference frame
  calibration/calib.json    {"reference": "pose_frame", "radar_front": {"T_to_reference": 4x4}, "radar_left": ..., "radar_right": ...}
  radar.zip                 <scene>/<radar_front|radar_left|radar_right>/<frame>.parquet, one row per detection with
                            azimuth, elevation [rad], range [m], range_rate [m/s], rcs, timestamp [s, same clock as poses.txt]
Mounting (scene 5ce65395): front radar facing forward at x=+0.37 m, left and right radars at x=-0.83 m facing about +-120 deg.
UNVERIFIED until the sign check in Radar_ego_kitscenes_run.ipynb: the sign of `range_rate` and of `azimuth`
(the docs say range_rate has ego motion removed, but the values scale with ego speed, so it looks raw).
"""
from __future__ import annotations

import io, json, os, sys, zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from doppler_solver import planar_rows
from evaluation_runner import relative_to_first, gt_twists
from nvidia_loader import ego_poses_at, los_sensor

RADARS = ["radar_front", "radar_left", "radar_right"]      # front first: evaluation_runner.SPECS uses index 0 for 'front only'


def load_ego(scene_dir: str) -> pd.DataFrame:
    a = np.atleast_2d(np.loadtxt(os.path.join(scene_dir, "poses.txt")))
    return pd.DataFrame(dict(timestamp=a[:, 0] * 1e6, x=a[:, 1], y=a[:, 2], z=a[:, 3], qx=a[:, 4], qy=a[:, 5], qz=a[:, 6], qw=a[:, 7]))


def load_extrinsics(scene_dir: str) -> dict:
    """{radar: (R 3x3, p 3)} sensor -> reference frame."""
    j = json.load(open(os.path.join(scene_dir, "calibration", "calib.json")))
    out = {}
    for r in RADARS:
        if r in j:
            T = np.array(j[r]["T_to_reference"], float); out[r] = (T[:3, :3], T[:3, 3])
    return out


def read_radar(scene_dir: str, min_range: float = 3.0) -> dict:
    """{radar: [(t_s, az, el, range, range_rate), ...]} sorted by time; empty frames are dropped."""
    zf = zipfile.ZipFile(os.path.join(scene_dir, "radar.zip")); groups = {}
    for n in zf.namelist():
        if n.endswith(".parquet"):
            p = n.split("/"); groups.setdefault(p[-2], []).append((int(os.path.splitext(p[-1])[0]), n))
    out = {}
    for r, items in groups.items():
        scans = []
        for _, n in sorted(items):
            df = pd.read_parquet(io.BytesIO(zf.read(n)))
            if len(df) == 0: continue
            ok = (np.isfinite(df.range_rate) & np.isfinite(df.azimuth) & np.isfinite(df.elevation) & (df.range >= min_range)).to_numpy()
            if ok.sum() == 0: continue
            d = df[ok]
            scans.append((float(d.timestamp.median()), d.azimuth.to_numpy(float), d.elevation.to_numpy(float), d.range.to_numpy(float), d.range_rate.to_numpy(float)))
        scans.sort(key=lambda s: s[0]); out[r] = scans
    return out


def build_scene(scene_dir: str, name: str | None = None, az_sign: float = 1.0, dop_sign: float = 1.0,
                max_dt: float = 0.06, min_range: float = 3.0, max_frames: int | None = None) -> dict:
    """dict(name, t, H, y, rid, pts, T_gt, n_radars, xi_gt, sensors, amb) like nvidia_loader.build_scene.
    y = dop_sign * range_rate, azimuth is multiplied by az_sign; both are decided by the sign check."""
    ext = load_extrinsics(scene_dir); ego = load_ego(scene_dir); scans = read_radar(scene_dir, min_range)
    sensors = [r for r in RADARS if r in ext and scans.get(r)]
    if not sensors: raise ValueError("no radar scans in " + scene_dir)
    ts = {s: np.array([sc[0] for sc in scans[s]]) for s in sensors}
    te = ego.timestamp.to_numpy(float) * 1e-6
    t0 = max(te.min(), min(ts[s][0] for s in sensors)); t1 = min(te.max(), max(ts[s][-1] for s in sensors))
    grid = te[(te >= t0) & (te <= t1)]
    if len(grid) < 3: raise ValueError("radar and pose time ranges do not overlap")
    if max_frames: grid = grid[:max_frames]
    Hs, ys, rids, pts, nrad = [], [], [], [], []
    for tg in grid:
        rows, yy, rr, pp, used = [], [], [], [], 0
        for si, s in enumerate(sensors):
            j = int(np.argmin(np.abs(ts[s] - tg)))
            if abs(ts[s][j] - tg) > max_dt: continue
            _, az, el, d, rv = scans[s][j]
            R, p = ext[s]; ue = los_sensor(az_sign * az, el) @ R.T
            rows.append(planar_rows(ue, p[:2])); yy.append(dop_sign * rv); rr.append(np.full(len(rv), si)); pp.append((ue * d[:, None])[:, :2] + p[:2]); used += 1
        Hs.append(np.vstack(rows) if rows else np.zeros((0, 3)))
        ys.append(np.concatenate(yy) if yy else np.zeros(0))
        rids.append(np.concatenate(rr) if rr else np.zeros(0, int))
        pts.append(np.vstack(pp) if pp else np.zeros((0, 2))); nrad.append(used)
    P = relative_to_first(ego_poses_at(ego, grid))
    return dict(name=name or os.path.basename(os.path.normpath(scene_dir))[:8], t=grid, H=Hs, y=ys, rid=rids, pts=pts, T_gt=P, n_radars=nrad,
                xi_gt=gt_twists(P, grid), sensors=sensors, amb=[np.zeros(len(y)) for y in ys])
