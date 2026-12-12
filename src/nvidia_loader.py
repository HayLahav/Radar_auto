"""NVIDIA PhysicalAI-Autonomous-Vehicles -> the same scene dict that `evaluation_runner.load_scene`
returns for nuScenes, so Doppler IRLS / ICP / NDT / hybrid / metrics run unchanged.

Facts used (confirmed on real chunk 0 by the probe notebooks):
  * radar/<sensor>/<sensor>.chunk_XXXX.zip -> '<clip_id>.<sensor>.parquet', one row per detection,
    index 'scan_index'; columns timestamp [us, per scan], azimuth/elevation [rad], distance [m],
    radial_velocity [m/s, NOT ego-compensated, closing < 0], exist_probb [0-100], snr, rcs.
  * labels/egomotion/egomotion.chunk_XXXX.zip -> '<clip_id>.egomotion.parquet': timestamp [us],
    quaternion qx,qy,qz,qw, position x,y,z and velocity vx,vy,vz in a fixed ANCHOR frame (not the body).
  * calibration/sensor_extrinsics/sensor_extrinsics.chunk_XXXX.parquet: per (clip_id, sensor_name)
    quaternion + translation of the sensor in the rig frame (x forward, y left, z up).
  * radar_config 'low' = 9 short-range radars (srr_0), present for every clip of that config.
UNVERIFIED until the sign check on these extrinsics passes (probe 3): that the quaternion maps
sensor -> rig (not the inverse).
"""
from __future__ import annotations

import io, os, sys

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot, Slerp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from doppler_solver import planar_rows
from evaluation_runner import planar_pose, relative_to_first, gt_twists

BASE = "https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles/resolve/main"
# front radar FIRST: evaluation_runner.SPECS uses index 0 for the 'front only' variants
SENSORS_LOW = ["radar_front_center_srr_0", "radar_corner_front_left_srr_0", "radar_corner_front_right_srr_0",
               "radar_side_left_srr_0", "radar_side_right_srr_0", "radar_corner_rear_left_srr_0",
               "radar_corner_rear_right_srr_0", "radar_rear_left_srr_0", "radar_rear_right_srr_0"]


def los_sensor(az, el):
    ce = np.cos(el)
    return np.stack([ce * np.cos(az), ce * np.sin(az), np.sin(el)], axis=1)


def clean_scans(df: pd.DataFrame, min_exist: float = 50, min_range: float = 3.0, max_range: float = 120.0) -> list:
    """Split detections into scans: list of (t_seconds, az, el, dist, vr) sorted by time, after quality filters."""
    d = df.reset_index() if "scan_index" in (df.index.names or []) else df
    ok = (d.exist_probb >= min_exist) & (d.distance >= min_range) & (d.distance <= max_range) \
        & np.isfinite(d.radial_velocity) & np.isfinite(d.azimuth) & np.isfinite(d.elevation)
    d = d[ok]
    out = []
    has_amb = "doppler_ambiguity" in d.columns
    for _, g in d.groupby("scan_index", sort=True):
        amb = float(g.doppler_ambiguity.iloc[0]) if has_amb else float("nan")
        out.append((float(g.timestamp.iloc[0]) * 1e-6, g.azimuth.to_numpy(float), g.elevation.to_numpy(float),
                    g.distance.to_numpy(float), g.radial_velocity.to_numpy(float), amb))
    out.sort(key=lambda s: s[0])
    return out


def extrinsics_for_clip(ext: pd.DataFrame, clip_id: str, invert: bool = False) -> dict:
    """{sensor: (R 3x3, p 3)} sensor -> rig. `invert=True` if the stored quaternion turns out to be rig -> sensor."""
    if "clip_id" in ext.columns: ext = ext.set_index(["clip_id", "sensor_name"])
    e = ext.loc[clip_id]
    out = {}
    for s, r in e.iterrows():
        R = Rot.from_quat([r.qx, r.qy, r.qz, r.qw]).as_matrix()
        out[s] = (R.T if invert else R, np.array([r.x, r.y, r.z], float))
    return out


def ego_poses_at(ego: pd.DataFrame, t: np.ndarray) -> np.ndarray:
    """Planar (x, y, yaw) 4x4 poses of the rig in the anchor frame at times t [s] (slerp + linear)."""
    e = ego.drop_duplicates("timestamp").sort_values("timestamp")
    te = e.timestamp.to_numpy(float) * 1e-6
    rots = Slerp(te, Rot.from_quat(e[["qx", "qy", "qz", "qw"]].to_numpy(float)))(t)
    pos = np.stack([np.interp(t, te, e[c].to_numpy(float)) for c in "xyz"], 1)
    P = np.tile(np.eye(4), (len(t), 1, 1)); P[:, :3, :3] = rots.as_matrix(); P[:, :3, 3] = pos
    return np.array([planar_pose(T) for T in P])


def build_scene(radar_dfs: dict, ext: dict, ego: pd.DataFrame, name: str = "clip", rate_hz: float = 10.0,
                max_dt: float = 0.05, max_frames: int | None = None, **filt) -> dict:
    """radar_dfs {sensor: detections df}; ext {sensor: (R, p)}; ego egomotion df.
    Returns dict(name, t, H, y, rid, pts, T_gt, n_radars, xi_gt) like evaluation_runner.load_scene."""
    sensors = [s for s in radar_dfs if s in ext]
    scans = {s: clean_scans(radar_dfs[s], **filt) for s in sensors}
    sensors = [s for s in sensors if scans[s]]
    if not sensors: raise ValueError("no radar scans left after filtering")
    ts = {s: np.array([sc[0] for sc in scans[s]]) for s in sensors}
    te = ego.timestamp.to_numpy(float) * 1e-6
    t0 = max(te.min(), max(ts[s][0] for s in sensors)); t1 = min(te.max(), min(ts[s][-1] for s in sensors))
    if t1 <= t0: raise ValueError("radar and egomotion time ranges do not overlap")
    n = int((t1 - t0) * rate_hz) + 1
    grid = t0 + np.arange(n) / rate_hz
    if max_frames: grid = grid[:max_frames]
    Hs, ys, rids, pts, nrad, ambs = [], [], [], [], [], []
    for tg in grid:
        rows, yy, rr, pp, aa, used = [], [], [], [], [], 0
        for si, s in enumerate(sensors):
            j = int(np.argmin(np.abs(ts[s] - tg)))
            if abs(ts[s][j] - tg) > max_dt: continue
            _, az, el, d, vr, amb = scans[s][j]
            u = los_sensor(az, el); R, p = ext[s]
            ue = u @ R.T
            rows.append(planar_rows(ue, p[:2])); yy.append(vr); rr.append(np.full(len(vr), si)); aa.append(np.full(len(vr), amb))
            pp.append((ue * d[:, None])[:, :2] + p[:2]); used += 1
        Hs.append(np.vstack(rows) if rows else np.zeros((0, 3)))
        ys.append(np.concatenate(yy) if yy else np.zeros(0))
        rids.append(np.concatenate(rr) if rr else np.zeros(0, int))
        ambs.append(np.concatenate(aa) if aa else np.zeros(0))
        pts.append(np.vstack(pp) if pp else np.zeros((0, 2))); nrad.append(used)
    P = relative_to_first(ego_poses_at(ego, grid))
    return dict(name=name, t=grid, H=Hs, y=ys, rid=rids, pts=pts, T_gt=P, n_radars=nrad,
                xi_gt=gt_twists(P, grid), sensors=sensors, amb=ambs)


# ------------------------------------------------------------------ remote access + local cache
def diagnose(urls: dict, headers: dict) -> str:
    """One line per URL: status of a 1-byte range request (own host, no redirect followed), then the
    status after following the redirect WITHOUT the token. Never prints the token."""
    import requests
    out = []
    for name, u in urls.items():
        try:
            r = requests.get(u, headers={**headers, "Range": "bytes=0-0"}, stream=True, allow_redirects=False, timeout=60)
            line = f"{name}: HTTP {r.status_code}"
            loc = r.headers.get("Location")
            if r.status_code in (301, 302, 307, 308) and loc:
                r2 = requests.get(loc, headers={"Range": "bytes=0-0"}, stream=True, timeout=60)
                line += f" -> redirect -> HTTP {r2.status_code} {r2.headers.get('Content-Range')}"; r2.close()
            elif r.status_code >= 400:
                line += " body: " + next(r.iter_content(200), b"").decode("utf-8", "ignore").replace("\n", " ")
            r.close()
        except Exception as e:
            line = f"{name}: {type(e).__name__} {str(e)[:100]}"
        out.append(line)
    return "\n".join(out)


class ChunkReader:
    """Streams clips of one chunk from Hugging Face with range requests and caches the raw parquet
    bytes of every clip you touch under `cache_dir/<clip_id>/` (so reruns need no network)."""

    def __init__(self, chunk: int, headers: dict, sensors=None, cache_dir: str = "/content/drive/MyDrive/Radar_ego_data/nvidia/clips"):
        from kradar_stream import open_zip
        self.chunk, self.headers, self.cache_dir = chunk, headers, cache_dir
        self.sensors = list(sensors or SENSORS_LOW)
        c = f"chunk_{chunk:04d}"
        urls = {s: f"{BASE}/radar/{s}/{s}.{c}.zip" for s in self.sensors}
        urls["egomotion"] = f"{BASE}/labels/egomotion/egomotion.{c}.zip"
        try:
            self.rz = {s: open_zip(urls[s], headers) for s in self.sensors}
            self.ez = open_zip(urls["egomotion"], headers)
        except IOError as e:
            raise IOError(f"{e}\n--- per-URL diagnosis ---\n{diagnose(urls, headers)}") from e
        self._ext = None
        self.ext_url = f"{BASE}/calibration/sensor_extrinsics/sensor_extrinsics.{c}.parquet"

    def clip_ids(self) -> list:
        sets = [{n.split(".")[0] for n in z.namelist() if n.endswith(".parquet")} for z in self.rz.values()]
        return sorted(set.intersection(*sets))

    def extrinsics(self) -> pd.DataFrame:
        if self._ext is None:
            import requests
            r = requests.get(self.ext_url, headers=self.headers, timeout=120); r.raise_for_status()
            self._ext = pd.read_parquet(io.BytesIO(r.content))
        return self._ext

    def fetch(self, clip_id: str) -> str:
        """Download (or reuse) one clip's parquet files; returns its cache directory."""
        d = os.path.join(self.cache_dir, clip_id); os.makedirs(d, exist_ok=True)
        for s in self.sensors:
            f = os.path.join(d, f"{s}.parquet")
            if not os.path.exists(f): open(f, "wb").write(self.rz[s].read(f"{clip_id}.{s}.parquet"))
        f = os.path.join(d, "egomotion.parquet")
        if not os.path.exists(f): open(f, "wb").write(self.ez.read(f"{clip_id}.egomotion.parquet"))
        f = os.path.join(d, "extrinsics.parquet")
        if not os.path.exists(f):
            e = self.extrinsics()
            if "clip_id" in e.columns: e = e.set_index(["clip_id", "sensor_name"])
            e.loc[[clip_id]].to_parquet(f)
        return d


def load_cached_clip(clip_dir: str, invert_ext: bool = False, **kw) -> dict:
    """Build the scene dict from a directory written by ChunkReader.fetch."""
    clip_id = os.path.basename(os.path.normpath(clip_dir))
    ext = extrinsics_for_clip(pd.read_parquet(os.path.join(clip_dir, "extrinsics.parquet")), clip_id, invert_ext)
    radar = {s: pd.read_parquet(os.path.join(clip_dir, f"{s}.parquet")) for s in SENSORS_LOW
             if os.path.exists(os.path.join(clip_dir, f"{s}.parquet"))}
    ego = pd.read_parquet(os.path.join(clip_dir, "egomotion.parquet"))
    return build_scene(radar, ext, ego, name=clip_id[:8], **kw)
