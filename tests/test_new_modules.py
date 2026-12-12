import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pytest

from bev_grid import points_to_bev
from dataset_loader import (RadarFrame, load_vod_radar_bin, load_nuscenes_radar_pcd,
                            check_sign_against_gt)
from doppler_solver import los_unit_vectors, solve_irls
from telemetry_overlay import (to_state_dict, to_prompt, state_json, observability,
                               doppler_colors)
from demo_panel import project_points, synthetic_frame, make_demo_figure


# ------------------------------------------------------------------ BEV
def test_bev_shape_and_channels():
    pts = np.array([[10.0, 0.0, 1.0, -2.0, 5.0],
                    [10.05, 0.05, 2.0, -4.0, 15.0],   # same cell as first
                    [30.0, -10.0, 0.5, 1.0, 7.0]])
    bev = points_to_bev(pts)
    assert bev.shape == (4, 256, 256) and bev.dtype == np.float32
    assert bev[0].sum() == 2                          # two occupied cells
    ix, iy = int(10.0 / 0.2), int((0.0 + 25.6) / 0.2)
    assert bev[1, ix, iy] == pytest.approx(2.0)       # max z
    assert bev[2, ix, iy] == pytest.approx(-3.0)      # mean vr
    assert bev[3, ix, iy] == pytest.approx(10.0)      # mean rcs


def test_bev_out_of_range_dropped_and_mask():
    pts = np.array([[-5.0, 0, 0, 0, 0], [100.0, 0, 0, 0, 0], [5.0, 0, 0, 0, 1]])
    assert points_to_bev(pts)[0].sum() == 1
    assert points_to_bev(pts, mask=np.array([False, False, False]))[0].sum() == 0


# --------------------------------------------------------------- loaders
def test_vod_loader(tmp_path):
    a = np.array([[1, 2, 3, 10, -1.5, -0.2, 0], [4, 5, 6, 20, 2.5, 0.1, 0]], np.float32)
    p = tmp_path / "r.bin"; a.tofile(p)
    f = load_vod_radar_bin(str(p))
    assert np.allclose(f.vr, [-1.5, 2.5]) and np.allclose(f.rcs, [10, 20])
    assert np.allclose(load_vod_radar_bin(str(p), use_compensated=True).vr, [-0.2, 0.1])
    assert np.allclose(load_vod_radar_bin(str(p), sign=-1).vr, [1.5, -2.5])


def _write_pcd(path, rows):
    fields = ["x", "y", "z", "rcs", "vx", "vy", "invalid_state"]
    dt = np.dtype([(n, "f4") for n in fields[:-1]] + [("invalid_state", "u1")])
    arr = np.zeros(len(rows), dt)
    for i, r in enumerate(rows):
        for n, val in zip(fields, r):
            arr[i][n] = val
    hdr = ("# .PCD v0.7\nVERSION 0.7\nFIELDS " + " ".join(fields) +
           "\nSIZE 4 4 4 4 4 4 1\nTYPE F F F F F F U\nCOUNT 1 1 1 1 1 1 1\n"
           f"WIDTH {len(rows)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(rows)}\nDATA binary\n")
    with open(path, "wb") as f:
        f.write(hdr.encode()); f.write(arr.tobytes())


def test_nuscenes_loader(tmp_path):
    p = tmp_path / "r.pcd"
    _write_pcd(p, [(3, 4, 0, 5, -5, 0, 0),    # r=5, vr=(-5*3)/5=-3
                   (10, 0, 0, 1, 2, 0, 0),    # vr=2
                   (1, 1, 0, 1, 9, 9, 1)])    # invalid -> dropped
    f = load_nuscenes_radar_pcd(str(p))
    assert len(f.vr) == 2 and np.allclose(f.vr, [-3, 2])
    assert len(load_nuscenes_radar_pcd(str(p), only_valid=False).vr) == 3


def test_sign_check():
    f = synthetic_frame(v=(8, 0, 0), sigma=0.01)
    f.v_gt_sensor = np.array([8.0, 0, 0])
    assert check_sign_against_gt([f]) == pytest.approx(1.0, abs=0.02)
    f2 = RadarFrame(f.xyz, -f.vr, f.rcs, v_gt_sensor=f.v_gt_sensor)
    assert check_sign_against_gt([f2]) == pytest.approx(-1.0, abs=0.02)


# ------------------------------------------------------------- telemetry
def _solve(frame):
    return solve_irls(los_unit_vectors(frame.xyz), frame.vr, sigma=0.05)


def test_telemetry_ok_case():
    f = synthetic_frame()
    res = _solve(f)
    st = to_state_dict(res, 1.0, len(f.vr))
    assert st["observability"]["observable"]
    assert st["ego_velocity_mps"]["vx"] == pytest.approx(8.0, abs=0.3)
    assert "WARNING" not in to_prompt(st)
    assert '"ego_speed_mps"' in state_json(st)


def test_telemetry_degenerate_case():
    rng = np.random.default_rng(1)
    n = 100
    az = rng.uniform(-1e-3, 1e-3, n); r = rng.uniform(5, 40, n)
    xyz = np.column_stack([r * np.cos(az), r * np.sin(az), np.zeros(n)])
    rh = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    vr = -rh @ np.array([8.0, 0, 0]) + rng.normal(0, 0.05, n)
    res = solve_irls(rh, vr, sigma=0.05)
    ob = observability(res)
    assert not ob["observable"] and len(ob["weak_axes_sensor"]) >= 1
    assert "WARNING" in to_prompt(to_state_dict(res, 0.0, n))


def test_doppler_colors():
    c = doppler_colors(np.array([-5.0, 0.0, 5.0]), vmax=5.0)  # closing, static, receding
    assert c[0, 0] == 1 and c[0, 1] < 0.01          # red
    assert np.allclose(c[1], 1)                      # white
    assert c[2, 2] == 1 and c[2, 0] < 0.01           # blue
    assert c.min() >= 0 and c.max() <= 1


# ------------------------------------------------------------------ demo
def test_projection_in_front_only():
    K = np.array([[700.0, 0, 480], [0, 700.0, 270], [0, 0, 1]])
    T = np.eye(4); T[:3, :3] = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    xyz = np.array([[10.0, 0, 0], [-10.0, 0, 0]])     # ahead, behind
    uv, keep = project_points(xyz, K, T)
    assert keep.tolist() == [True, False]
    assert np.allclose(uv[0], [480, 270])             # on the optical axis


def test_demo_figure_written(tmp_path):
    K = np.array([[700.0, 0, 480], [0, 700.0, 270], [0, 0, 1]])
    T = np.eye(4); T[:3, :3] = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    out = tmp_path / "demo.png"
    st = make_demo_figure(synthetic_frame(), None, K, T, str(out))
    assert out.exists() and out.stat().st_size > 5000
    assert st["observability"]["observable"]


def test_nuscenes_loader_drops_nan_points(tmp_path):
    p = tmp_path / "nan.pcd"
    _write_pcd(p, [(3, 4, 0, 5, -5, 0, 0), (float("nan"), 1, 0, 1, 1, 1, 0),
                   (5, 5, 0, float("nan"), 1, 1, 0)])
    f = load_nuscenes_radar_pcd(str(p))
    assert len(f.vr) == 1 and np.isfinite(f.xyz).all() and np.isfinite(f.vr).all()
