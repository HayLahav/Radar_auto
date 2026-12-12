import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pytest
from hybrid import se2_motion, hybrid_trajectory
from evaluation_runner import poses_from_twists, yaw_of

rng = np.random.default_rng(2)


def test_se2_motion_straight_and_quarter_circle():
    assert se2_motion((5.0, 0.0), 0.0, 0.1) == (0.5, 0.0)
    # quarter circle: v=1 m/s, w=pi/2 rad/s for 1 s -> radius 2/pi, ends at (2/pi, 2/pi)
    tx, ty = se2_motion((1.0, 0.0), np.pi / 2, 1.0)
    assert tx == pytest.approx(2 / np.pi, abs=1e-9) and ty == pytest.approx(2 / np.pi, abs=1e-9)


def _scene(K=25, dt=0.1, v=5.0, w=0.1):
    world = rng.uniform(-40, 40, (400, 2))
    t = np.arange(K) * dt
    xi = np.tile([v, 0.0, w], (K, 1))
    P = poses_from_twists(xi, t)                       # true ego poses
    pts = []
    for Pk in P:
        Rk, tk = Pk[:2, :2], Pk[:2, 3]
        pts.append((world - tk) @ Rk)                  # world points seen in ego frame k
    return pts, t, xi, P


@pytest.mark.parametrize("mode", ["icp_init", "doppler_trans_icp_rot"])
def test_hybrid_fixes_biased_yaw_rate(mode):
    pts, t, xi, P = _scene()
    biased = xi + np.array([0.0, 0.0, 0.08])           # Doppler yaw-rate bias (4.6 deg/s)
    Ph, _ = hybrid_trajectory(pts, t, biased, mode)
    yaw_err_h = abs(yaw_of(Ph[-1, :3, :3]) - yaw_of(P[-1, :3, :3]))
    assert yaw_err_h < 0.02                              # Doppler-only would be 0.08*2.4 = 0.19 rad
    assert np.linalg.norm(Ph[-1, :2, 3] - P[-1, :2, 3]) < 0.3


def test_hybrid_falls_back_to_doppler_when_no_points():
    pts, t, xi, P = _scene()
    empty = [np.zeros((0, 2)) for _ in pts]
    Ph, _ = hybrid_trajectory(empty, t, xi, "icp_init")
    assert np.linalg.norm(Ph[-1, :2, 3] - P[-1, :2, 3]) < 0.05
