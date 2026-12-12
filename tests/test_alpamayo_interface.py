import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pytest
from trajectory_builder import integrate
from alpamayo_interface import ego_history, interpolate_pose


def _traj(speed=10.0, yaw_rate=0.0, hz=13.0, secs=5.0):
    n = int(secs * hz)
    t = np.arange(n + 1) / hz
    w = np.tile([0, 0, yaw_rate], (n, 1))
    return integrate(np.tile([speed, 0, 0], (n, 1)), t, omegas=w), t


def test_history_straight_line():
    P, t = _traj()
    tr, R = ego_history(P, t, t_query=3.0)
    assert tr.shape == (20, 3) and R.shape == (20, 3, 3)
    assert np.allclose(tr[-1], 0, atol=1e-9) and np.allclose(R[-1], np.eye(3))
    # 1.9 s ago at 10 m/s => 19 m behind, in the ego frame (-x)
    assert tr[0] == pytest.approx([-19.0, 0, 0], abs=1e-6)
    assert np.allclose(np.diff(tr[:, 0]), 1.0, atol=1e-6)        # 0.1 s * 10 m/s


def test_history_rotated_world_frame_invariant():
    """Ego-frame history must not depend on where the vehicle started."""
    P, t = _traj(yaw_rate=0.2)
    a = ego_history(P, t, 3.0)[0]
    T0 = np.eye(4); T0[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]); T0[:3, 3] = [100, -50, 3]
    b = ego_history(np.einsum("ij,kjl->kil", T0, P), t, 3.0)[0]
    assert np.allclose(a, b, atol=1e-9)


def test_history_out_of_range():
    P, t = _traj()
    with pytest.raises(ValueError):
        ego_history(P, t, t_query=1.0)        # needs data back to -0.9 s
    with pytest.raises(ValueError):
        ego_history(P, t, t_query=99.0)


def test_interpolate_pose_midpoint():
    P, t = _traj(secs=1.0)
    mid = interpolate_pose(P, t, 0.5 * (t[3] + t[4]))
    assert mid[0, 3] == pytest.approx(0.5 * (P[3, 0, 3] + P[4, 0, 3]))
