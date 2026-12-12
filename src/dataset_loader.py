"""Unified 4D-radar frame interface + loaders (View-of-Delft, nuScenes, Boreas probe).

All loaders return RadarFrame with Doppler `vr` following the solver's convention:
v_r = -r_hat . v_sensor for a static target (closing target => negative).
Dataset conventions differ; use `sign` to flip if a check against GT velocity
(see `check_sign_against_gt`) shows the opposite convention. UNVERIFIED for each
dataset until you run that check on real data.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class RadarFrame:
    xyz: np.ndarray            # (N,3) sensor frame
    vr: np.ndarray             # (N,)  radial velocity, solver convention
    rcs: np.ndarray            # (N,)
    t: float = 0.0
    T_world_sensor: np.ndarray | None = None   # 4x4 GT pose if available
    v_gt_sensor: np.ndarray | None = None      # (3,) GT linear velocity, sensor frame

    def as_array(self) -> np.ndarray:
        """(N,5): x y z vr rcs  (input format of bev_grid.points_to_bev)."""
        return np.column_stack([self.xyz, self.vr, self.rcs])


# ---------------------------------------------------------- View-of-Delft
def load_vod_radar_bin(path: str, use_compensated: bool = False,
                       sign: float = 1.0, t: float = 0.0) -> RadarFrame:
    """VoD radar .bin: float32 rows [x, y, z, RCS, v_r, v_r_compensated, time].

    Use the UNcompensated v_r for ego-motion estimation (compensated already has
    the dataset's own ego-motion removed, which would make the task trivial/wrong).
    """
    a = np.fromfile(path, dtype=np.float32).reshape(-1, 7)
    vr = a[:, 5] if use_compensated else a[:, 4]
    return RadarFrame(a[:, :3].astype(float), sign * vr.astype(float),
                      a[:, 3].astype(float), t)


# ---------------------------------------------------------------- nuScenes
_PCD_DT = {("F", 4): "f4", ("I", 4): "i4", ("U", 4): "u4", ("I", 1): "i1",
           ("U", 1): "u1", ("I", 2): "i2", ("U", 2): "u2"}


def _read_pcd(path: str) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        hdr = {}
        while True:
            line = f.readline().decode("ascii").strip()
            k, *v = line.split()
            hdr[k] = v
            if k == "DATA":
                assert v[0] == "binary", "only binary PCD supported"
                break
        dt = np.dtype([(n, _PCD_DT[(t, int(s))]) for n, t, s in
                       zip(hdr["FIELDS"], hdr["TYPE"], hdr["SIZE"])])
        n = int(hdr["POINTS"][0])
        arr = np.frombuffer(f.read(n * dt.itemsize), dtype=dt)
    return {name: arr[name] for name in dt.names}


def load_nuscenes_radar_pcd(path: str, sign: float = 1.0, t: float = 0.0,
                            only_valid: bool = True) -> RadarFrame:
    """nuScenes RADAR_* .pcd. Fields give vx, vy (UNcompensated, sensor-frame
    components of the *apparent* velocity along the LOS), so
    v_r = (vx*x + vy*y) / r.  nuScenes radar has no elevation (z ~ 0).
    """
    d = _read_pcd(path)
    x, y, z = d["x"].astype(float), d["y"].astype(float), d["z"].astype(float)
    r = np.maximum(np.hypot(x, y), 1e-6)
    vr = (d["vx"] * x + d["vy"] * y) / r
    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & np.isfinite(vr) \
        & np.isfinite(d["rcs"])          # some real frames contain NaN points
    if only_valid and "invalid_state" in d:
        keep &= d["invalid_state"] == 0
    return RadarFrame(np.column_stack([x, y, z])[keep], sign * vr[keep].astype(float),
                      d["rcs"].astype(float)[keep], t)


# ------------------------------------------------------------------ Boreas
def boreas_has_point_doppler(seq) -> bool:
    """Probe for the Cell-5 decision. A pyboreas sequence with only Navtech
    polar images has no per-point v_r -> fall back to VoD / nuScenes."""
    f = seq.radar_frames[0]
    return any(hasattr(f, a) for a in ("points", "doppler", "vr"))


# --------------------------------------------------------------- validation
def check_sign_against_gt(frames: list[RadarFrame]) -> float:
    """Return the fitted scale of  v_r ~= s * (-r_hat . v_gt)  over frames that
    have v_gt_sensor. s ~ +1 => convention OK; s ~ -1 => pass sign=-1."""
    num = den = 0.0
    for f in frames:
        if f.v_gt_sensor is None:
            continue
        rh = f.xyz / np.linalg.norm(f.xyz, axis=1, keepdims=True)
        pred = -rh @ f.v_gt_sensor
        num += float(pred @ f.vr)
        den += float(pred @ pred)
    return num / den if den > 0 else float("nan")
