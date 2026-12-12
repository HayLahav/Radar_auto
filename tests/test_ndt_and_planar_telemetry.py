import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pytest

from ndt_baseline import ndt_2d, ndt_trajectory, NDTMap
from icp_baseline import rot2
from doppler_solver import solve_irls_H
from telemetry_overlay import (to_state_dict_planar, to_prompt_planar, observability_planar, state_json)

SEGMENTS = [((-10, 5), (40, 5)), ((-10, -5), (40, -5)), ((5, -5), (5, 5)), ((15, -5), (15, 5)), ((25, -5), (25, 5)),
            ((-3, 5), (3, 12)), ((30, -5), (36, -12))]


def sample_world(rng, n=900, noise=0.03):
    L = np.array([np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in SEGMENTS])
    seg = rng.choice(len(SEGMENTS), n, p=L / L.sum()); u = rng.random(n)[:, None]
    A = np.array([SEGMENTS[s][0] for s in seg], float); B = np.array([SEGMENTS[s][1] for s in seg], float)
    return A + u * (B - A) + rng.normal(0, noise, (n, 2))


def test_ndt_recovers_known_transform_without_exact_correspondences():
    rng = np.random.default_rng(1)
    th, t = 0.03, np.array([0.8, 0.2])
    dst = sample_world(rng); w2 = sample_world(rng)
    src = (w2 - t) @ rot2(th)                          # dst ~= R src + t
    est_th, tx, ty, n = ndt_2d(src, dst)
    assert n > 100
    assert est_th == pytest.approx(th, abs=0.01) and tx == pytest.approx(0.8, abs=0.08) and ty == pytest.approx(0.2, abs=0.08)


def test_ndt_handles_tiny_or_empty_input():
    assert ndt_2d(np.zeros((3, 2)), np.zeros((50, 2)))[3] == 0
    th, tx, ty, n = ndt_2d(np.random.default_rng(0).random((40, 2)) + 500, np.random.default_rng(1).random((40, 2)))
    assert np.isfinite([th, tx, ty]).all()              # no overlap: must not blow up


def test_ndt_map_has_gaussians_only_for_populated_cells():
    pts = np.vstack([np.random.default_rng(0).normal(0, 0.3, (30, 2)), [[50.0, 50.0]]])
    m = NDTMap(pts, cell=2.0, min_pts=4)
    assert all(len(g[0]) >= 1 for g in m.grids)
    i, mu, info = m.lookup(np.array([[0.1, 0.1], [50.0, 50.0]]))
    assert 0 in i and 1 not in i                         # lone point has no cell
    assert np.all(np.linalg.eigvalsh(info) > 0)


def test_ndt_trajectory_straight_drive():
    rng = np.random.default_rng(2); K, step = 10, 0.5
    pts = []
    for k in range(K):
        w = sample_world(rng); pos = np.array([k * step, 0.0])
        loc = w - pos; pts.append(loc[np.hypot(loc[:, 0], loc[:, 1]) < 30])
    t = np.arange(K) * 0.1
    P, xi = ndt_trajectory(pts, t)
    assert P.shape == (K, 4, 4) and xi.shape == (K, 3)
    assert P[-1, 0, 3] == pytest.approx((K - 1) * step, abs=0.5) and abs(P[-1, 1, 3]) < 0.4


# ------------------------------------------------------------------ planar telemetry
def planar_solution(lever_arms, v=(8.0, 0.2, 0.1), n_per=40, seed=0):
    rng = np.random.default_rng(seed); rows, y = [], []
    for lx, ly in lever_arms:
        az = rng.uniform(-1.2, 1.2, n_per); r = np.column_stack([np.cos(az), np.sin(az)])
        rows.append(-np.column_stack([r[:, 0], r[:, 1], lx * r[:, 1] - ly * r[:, 0]]))
    H = np.vstack(rows); y = H @ np.array(v) + rng.normal(0, 0.02, len(H))
    return solve_irls_H(H, y, sigma=0.05, kernel="huber")


def test_planar_state_fields_and_json():
    res = planar_solution([(3.5, 0.0), (-1.0, 0.9), (-1.0, -0.9), (2.0, 1.0), (2.0, -1.0)])
    st = to_state_dict_planar(res, 1.5, 200)
    assert st["longitudinal_speed_mps"] == pytest.approx(8.0, abs=0.1) and st["lateral_speed_mps"] == pytest.approx(0.2, abs=0.1)
    assert st["yaw_rate_dps"] == pytest.approx(np.degrees(0.1), abs=1.0)
    assert st["ego_speed_mps"] == pytest.approx(np.hypot(8.0, 0.2), abs=0.15)
    assert len(st["velocity_std_mps"]) == 2 and st["yaw_rate_std_dps"] > 0 and st["fim_condition_number"] >= 1
    assert "vz" not in st["ego_velocity_mps"]
    assert "yaw rate" in to_prompt_planar(st)
    assert '"yaw_rate_dps"' in state_json(st)


def test_planar_single_front_radar_flags_weak_yaw_lateral_direction():
    res = planar_solution([(3.5, 0.0)])                  # collinear vy / wz columns for one radar on the x-axis
    ob = observability_planar(res)
    assert not ob["observable"] and ob["weak_axes_state"]
    assert ob["weak_axes_state"][0]["dominant"] in ("vy", "wz")
    assert "WARNING" in to_prompt_planar(to_state_dict_planar(res, 0.0, 40))
