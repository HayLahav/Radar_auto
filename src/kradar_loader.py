"""K-Radar loader: 4D radar tensor -> (x, y, z, v_r, power) point cloud, plus odometry ground truth.

STATUS: written from the public docs AND the official repo code (kaist-avelab/K-Radar, files
datasets/kradar_detection_v1_1.py, v2_1.py, tools/mfiles/gen_*.m, utils/util_cfar.py), but NOT yet
run on real K-Radar data. Items marked UNVERIFIED must be checked on a real frame.

Facts taken from the official code:
  * Tensor: radar_tesseract/tesseract_<idx>.mat, scipy loadmat key 'arrDREA', dtype double, LINEAR power.
    Stored MATLAB order [Doppler, Range, Elevation(37), Azimuth(107)] with the elevation axis flipped by
    the writer; the official loader transposes to (D, R, A, E) = 64 x 256 x 107 x 37. We reorder by axis size.
  * Axis values (range m, azimuth deg, elevation deg, Doppler) live in resources/info_arr.mat
    (arrRange, arrAzimuth, arrElevation) and resources/arr_doppler.mat (arr_doppler) in the repo: use
    `load_axes`. Official polar->Cartesian conversion: az = -az; el = -el; x = r cos(el) cos(az);
    y = r cos(el) sin(az); z = r sin(el)  (x forward, y left, z up)  -> az_sign = el_sign = -1.
  * Per-cell Doppler in the official Doppler cube = arr_doppler[argmax over Doppler] ('argmax');
    the polar pipeline uses the power-weighted expectation ('expectation') and drops Doppler bin 0.
  * Calibration: radar coords = lidar coords + offset; hard-coded offset (-2.54, 0.3, 0.7) in the
    official code, so the radar sits ~2.54 m AHEAD of the lidar (front grille).
  * Odometry GT: KITTI-format gt_XX.txt (LeGO-LOAM on lidar, NOT RTK), identity start; row i pairs
    with the i-th sorted info_label file; a few sequences are truncated (restricted_frame).

NOT in the docs or code (UNVERIFIED): Doppler sign, zero-Doppler meaning, physical Doppler units. The
config 'OFFSET: 1.9326' and the check 'if max(doppler) > 2.: out of range' strongly suggest Doppler
values span about +-1.93 (m/s?). If so a car at 10 m/s ALIASES several times: use `unwrap_doppler`
with a predicted velocity.

K-Radar has ONE front radar (no multi-radar lever arms), so yaw rate is only weakly observable from
Doppler (see the nuScenes 'front only' ablation): expect to need geometry (ICP) for heading.
"""
from __future__ import annotations

import os, sys
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_loader import RadarFrame


@dataclass
class KRadarConfig:
    n_d: int = 64
    n_r: int = 256
    n_a: int = 107
    n_e: int = 37
    # Fallback uniform grid, used only if `axes` is None (the real axes are in resources/info_arr.mat)
    dopp_res: float = 0.06
    range_res: float = 0.46
    az_res_deg: float = 1.0
    el_res_deg: float = 1.0
    range_offset: float = 0.0
    az_sign: float = -1.0        # official code: az = -az
    el_sign: float = -1.0        # official code: el = -el
    doppler_sign: float = 1.0    # UNVERIFIED; flip if check_sign_against_gt says -1
    zero_doppler_bin: int | None = None   # fallback grid only; default n_d // 2
    drop_first_doppler: bool = False      # official polar pipeline drops Doppler bin 0
    doppler_mode: str = "argmax"          # 'argmax' (Doppler cube) or 'expectation' (polar pipeline)
    axes: dict | None = None              # from load_axes(): range, azimuth_deg, elevation_deg, doppler

    @property
    def shape(self):
        return (self.n_d, self.n_r, self.n_a, self.n_e)

    @property
    def doppler_span(self) -> float:
        """Total unambiguous Doppler span (v_r is ambiguous modulo this)."""
        if self.axes is not None and "doppler" in self.axes:
            d = np.asarray(self.axes["doppler"], float)
            return float(d.max() - d.min() + np.median(np.diff(np.sort(d))))
        return self.n_d * self.dopp_res


def load_axes(info_arr_path: str, doppler_path: str | None = None) -> dict:
    """Read resources/info_arr.mat (arrRange, arrAzimuth, arrElevation; azimuth/elevation in degrees)
    and optionally resources/arr_doppler.mat (arr_doppler). Both are small files in the K-Radar repo."""
    from scipy.io import loadmat
    m = loadmat(info_arr_path)
    ax = dict(range=np.ravel(m["arrRange"]).astype(float),
              azimuth_deg=np.ravel(m["arrAzimuth"]).astype(float),
              elevation_deg=np.ravel(m["arrElevation"]).astype(float))
    if doppler_path is not None:
        ax["doppler"] = np.ravel(loadmat(doppler_path)["arr_doppler"]).astype(float)
    return ax


# --------------------------------------------------------------------------- I/O
def inspect_mat(path: str) -> dict:
    """Print variable names, shapes and dtypes of a .mat file (v5 or v7.3). Run this first."""
    info = {}
    try:
        from scipy.io import loadmat
        d = loadmat(path)
        for k, v in d.items():
            if not k.startswith("__"): info[k] = (getattr(v, "shape", None), str(getattr(v, "dtype", type(v))))
    except NotImplementedError:                      # MATLAB v7.3 = HDF5
        import h5py
        with h5py.File(path, "r") as f:
            f.visititems(lambda n, o: info.__setitem__(n, (o.shape, str(o.dtype))) if hasattr(o, "shape") else None)
    for k, v in info.items(): print(f"  {k}: shape={v[0]} dtype={v[1]}")
    return info


def canonicalize(arr: np.ndarray, cfg: KRadarConfig) -> np.ndarray:
    """Transpose a 4-D array into (D, R, A, E) by matching axis sizes to the config.
    Works for any stored axis order (e.g. the stored D,R,E,A) as long as the four sizes are distinct."""
    if arr.ndim != 4: raise ValueError(f"expected 4-D tensor, got shape {arr.shape}")
    want = list(cfg.shape)
    if sorted(arr.shape) != sorted(want) or len(set(want)) != 4:
        raise ValueError(f"shape {arr.shape} does not match config {cfg.shape} (set KRadarConfig sizes)")
    perm = [arr.shape.index(w) for w in want]
    return np.transpose(arr, perm)


def load_tesseract(path: str, cfg: KRadarConfig | None = None, key: str | None = None) -> np.ndarray:
    """Load one radar_tesseract .mat as float32 (D, R, A, E). The official key is 'arrDREA'; if absent,
    the only/largest 4-D array is used."""
    cfg = cfg or KRadarConfig()
    try:
        from scipy.io import loadmat
        d = {k: v for k, v in loadmat(path).items() if not k.startswith("__")}
    except NotImplementedError:
        import h5py
        with h5py.File(path, "r") as f:
            d = {k: np.array(v) for k, v in f.items() if hasattr(v, "shape")}
    key = key or ("arrDREA" if "arrDREA" in d else None)
    cands = {k: v for k, v in d.items() if getattr(v, "ndim", 0) == 4}
    if key is not None: arr = d[key]
    elif cands: arr = max(cands.values(), key=lambda v: v.size)
    else: raise ValueError(f"no 4-D array in {path}; found {[(k, getattr(v, 'shape', None)) for k, v in d.items()]}")
    return canonicalize(np.asarray(arr), cfg).astype(np.float32, copy=False)


# ---------------------------------------------------------------- tensor -> points
def tesseract_to_points(T: np.ndarray, cfg: KRadarConfig | None = None, *, alpha: float = 4.0,
                        guard: tuple = (9, 5, 3), max_points: int = 500, min_power: float = 0.0,
                        t: float = 0.0) -> RadarFrame:
    """CFAR peak picking on the Doppler-maximum power cube, Doppler -> v_r.

    T: (D, R, A, E) linear power. Detection: power(max over Doppler) > alpha * local mean over
    `guard` cells, 3x3x3 local maximum, > min_power; the strongest `max_points` are kept.
    v_r per cell: arr_doppler[argmax] ('argmax') or the power-weighted mean Doppler ('expectation').
    The RadarFrame 'rcs' column is 10*log10(power).
    """
    cfg = cfg or KRadarConfig()
    if T.shape != cfg.shape: raise ValueError(f"tensor {T.shape} != config {cfg.shape}")
    d0 = 1 if cfg.drop_first_doppler else 0
    Td = T[d0:]
    P = Td.max(axis=0).astype(np.float64)                    # (R, A, E)
    noise = uniform_filter(P, size=guard, mode="nearest")
    det = (P > alpha * noise) & (P == maximum_filter(P, size=3)) & (P > min_power)
    ri, ai, ei = np.nonzero(det)
    if len(ri) > max_points:
        keep = np.argsort(P[ri, ai, ei])[::-1][:max_points]
        ri, ai, ei = ri[keep], ai[keep], ei[keep]
    pw = P[ri, ai, ei]

    ax = cfg.axes
    if ax is not None:
        r = ax["range"][ri]
        az = np.radians(ax["azimuth_deg"][ai]) * cfg.az_sign
        el = np.radians(ax["elevation_deg"][ei]) * cfg.el_sign
        dop_axis = np.asarray(ax["doppler"], float) if "doppler" in ax else None
    else:
        r = cfg.range_offset + (ri + 0.5) * cfg.range_res
        az = np.radians(cfg.az_sign * (ai - (cfg.n_a - 1) / 2.0) * cfg.az_res_deg)
        el = np.radians(cfg.el_sign * (ei - (cfg.n_e - 1) / 2.0) * cfg.el_res_deg)
        dop_axis = None
    if dop_axis is None:
        zb = cfg.n_d // 2 if cfg.zero_doppler_bin is None else cfg.zero_doppler_bin
        dop_axis = (np.arange(cfg.n_d) - zb) * cfg.dopp_res
    dop_axis = dop_axis[d0:]

    if cfg.doppler_mode == "expectation":
        w = Td[:, ri, ai, ei].astype(np.float64)
        vr = (w * dop_axis[:, None]).sum(0) / np.maximum(w.sum(0), 1e-30)
    else:
        vr = dop_axis[Td.argmax(axis=0)[ri, ai, ei]]
    xyz = np.column_stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)])
    return RadarFrame(xyz, cfg.doppler_sign * vr.astype(float), 10.0 * np.log10(np.maximum(pw, 1e-12)), t)


def unwrap_doppler(vr: np.ndarray, r_hat: np.ndarray, v_pred: np.ndarray, span: float) -> np.ndarray:
    """Resolve Doppler ambiguity: shift each v_r by an integer multiple of `span` so that it is
    closest to the value predicted by a velocity guess v_pred (3-vector, solver convention
    v_r = -r_hat . v). Correct only if the prediction error projected on the LOS is < span / 2."""
    pred = -np.asarray(r_hat, float) @ np.asarray(v_pred, float)
    return vr + span * np.round((pred - vr) / span)


# --------------------------------------------------------------- ground truth
def load_kitti_poses(path: str) -> np.ndarray:
    """KITTI pose file (resources/odometry/gt/gt_XX.txt): 12 floats per line, row-major 3x4. (K, 4, 4)."""
    a = np.loadtxt(path, ndmin=2)
    if a.shape[1] != 12: raise ValueError(f"expected 12 columns, got {a.shape[1]}")
    P = np.tile(np.eye(4), (len(a), 1, 1)); P[:, :3, :4] = a.reshape(-1, 3, 4)
    return P


def load_relative_poses(path: str) -> np.ndarray:
    """odometry/gt_rel/XX.txt: per line (qw, qx, qy, qz, tx, ty, tz). The official code computes the
    relative pose as inv(prev) @ next. Returns (K, 4, 4)."""
    from scipy.spatial.transform import Rotation as Rot
    a = np.loadtxt(path, ndmin=2)
    if a.shape[1] != 7: raise ValueError(f"expected 7 columns, got {a.shape[1]}")
    T = np.tile(np.eye(4), (len(a), 1, 1))
    T[:, :3, :3] = Rot.from_quat(a[:, [1, 2, 3, 0]]).as_matrix()   # scipy wants x, y, z, w
    T[:, :3, 3] = a[:, 4:7]
    return T


def gt_for_sequence(poses: np.ndarray, hz: float = 10.0):
    """Planarised GT relative to the first frame + central-difference twists (vx, vy, wz), reusing
    the nuScenes evaluation code. Timestamps assumed uniform at `hz` (K-Radar: 10 FPS). The GT frame
    (probably the lidar) differs from the radar frame by the calibration offset: see radar_lever."""
    from evaluation_runner import planar_pose, relative_to_first, gt_twists
    P = relative_to_first(np.array([planar_pose(T) for T in poses]))
    t = np.arange(len(P)) / hz
    return t, P, gt_twists(P, t)


def parse_calib_radar_lidar(path: str, z_offset: float = 0.7) -> dict:
    """info_calib/calib_radar_lidar.txt as read by the official code: line index 1, comma separated,
    [frame_difference, x, y]; z comes from the config (0.7). radar coords = lidar coords + offset, so
    the radar sits at -offset in the lidar frame (offset ~ (-2.54, 0.3, 0.7): 2.54 m ahead)."""
    with open(path) as f:
        lines = f.read().splitlines()
    vals = [float(v) for v in lines[1].split(",")]
    off = np.array([vals[1], vals[2], z_offset])
    return dict(frame_diff=vals[0], offset=off, radar_in_lidar=-off)


def parse_calib_txt(path: str) -> list:
    """Tolerant fallback parser: the floats found on each non-comment line."""
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"): continue
            nums = []
            for tok in line.replace(",", " ").split():
                try: nums.append(float(tok))
                except ValueError: pass
            if nums: out.append(np.array(nums))
    return out


def parse_label_header(line: str) -> dict:
    """First line of info_label/*.txt: carries the radar/lidar/camera frame indices ('...=a_b_c_d_e',
    order rdr, ldr64, camf, ldr128, camr in the official code) and a timestamp ('tstamp=...').
    UNVERIFIED: tolerant parse of the exact header text, which I have not seen."""
    out = {}
    for part in line.strip().lstrip("#").split(", "):
        if "=" not in part: continue
        k, v = part.split("=", 1); k, v = k.strip(), v.strip()
        if k.startswith("tstamp"): out["tstamp"] = float(v)
        elif len(v.split("_")) == 5:
            for name, idx in zip(("rdr", "ldr64", "camf", "ldr128", "camr"), v.split("_")): out[name] = idx
    return out


def check_sign_against_gt(frames: list[RadarFrame]) -> float:
    """Fitted scale s in v_r ~= s * (-r_hat . v_gt) over frames having v_gt_sensor (see dataset_loader)."""
    from dataset_loader import check_sign_against_gt as _c
    return _c(frames)
