import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pytest
from icp_baseline import icp_2d, icp_trajectory, kabsch_2d, rot2

rng = np.random.default_rng(1)


def test_kabsch_recovers_rigid_motion():
    s = rng.uniform(-10, 10, (50, 2)); R = rot2(0.3); t = np.array([1.0, -2.0])
    Rh, th = kabsch_2d(s, s @ R.T + t)
    assert np.allclose(Rh, R, atol=1e-9) and np.allclose(th, t, atol=1e-9)


def test_icp_recovers_small_motion():
    dst = rng.uniform(-30, 30, (200, 2))
    th, t = 0.04, np.array([0.5, 0.1])
    src = (dst - t) @ rot2(th)                      # dst = R src + t
    out = icp_2d(src, dst)
    assert out[0] == pytest.approx(th, abs=1e-3) and out[1] == pytest.approx(0.5, abs=5e-3) and out[2] == pytest.approx(0.1, abs=5e-3)
    assert out[3] >= 100


def test_icp_too_few_points_returns_init():
    s = rng.uniform(-5, 5, (3, 2))
    assert icp_2d(s, s, init=(0.1, 1.0, 2.0)) == (0.1, 1.0, 2.0, 0)


def test_icp_trajectory_straight_line():
    world = rng.uniform(-40, 40, (300, 2))          # static scene, ego moves +x at 5 m/s, 10 Hz
    K, dt = 20, 0.1; t = np.arange(K) * dt
    pts = [world - np.array([5.0 * tk, 0.0]) for tk in t]   # ego-frame view (no rotation)
    P, xi = icp_trajectory(pts, t)
    assert P[-1][0, 3] == pytest.approx(5.0 * t[-1], abs=0.05) and abs(P[-1][1, 3]) < 0.05
    assert xi[5, 0] == pytest.approx(5.0, abs=0.2)
