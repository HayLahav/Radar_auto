import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pytest

from doppler_solver import (planar_rows, planar_prior_precision, solve_ols_H, solve_irls_H,
                            fim_from_H)
from evaluation_runner import (poses_from_twists, gt_twists, ate_xy, rpe_segments, sign_test,
                               planar_pose, wrap)

rng = np.random.default_rng(3)
XI = np.array([8.0, 0.3, 0.2])          # vx, vy, wz (rad/s)
LEVERS = {"front": (3.4, 0.0), "rear_l": (-1.0, 0.9), "rear_r": (-1.0, -0.9)}


def multi_radar(n_each=120, sigma=0.05, frac_dyn=0.0, xi=XI):
    Hs, ys = [], []
    for lev in LEVERS.values():
        th = rng.uniform(-1.4, 1.4, n_each) + (np.pi if lev[0] < 0 else 0.0)
        r = np.column_stack([np.cos(th), np.sin(th), np.zeros(n_each)])
        H = planar_rows(r, lev)
        y = H @ xi + rng.normal(0, sigma, n_each)
        dyn = rng.random(n_each) < frac_dyn
        y[dyn] += rng.uniform(-8, 8, dyn.sum())
        Hs.append(H); ys.append(y)
    return np.vstack(Hs), np.concatenate(ys)


def test_planar_ols_recovers_yaw_rate():
    H, y = multi_radar(sigma=0.0)
    assert np.allclose(solve_ols_H(H, y), XI, atol=1e-9)


def test_yaw_rate_unobservable_for_single_radar_at_origin():
    th = rng.uniform(-1.4, 1.4, 200)
    H = planar_rows(np.column_stack([np.cos(th), np.sin(th), np.zeros(200)]), (0.0, 0.0))
    assert np.allclose(H[:, 2], 0)
    info = fim_from_H(H, 0.1)
    assert info.rank == 2 and info.degenerate


def test_multi_radar_fim_full_rank():
    H, _ = multi_radar()
    info = fim_from_H(H, 0.1)
    assert info.rank == 3 and not info.degenerate


def test_irls_robust_to_outliers_and_prior_pins_vy():
    H, y = multi_radar(sigma=0.05, frac_dyn=0.25)
    e_ols = np.abs(solve_ols_H(H, y) - XI).sum()
    res = solve_irls_H(H, y, sigma=0.05)
    assert np.abs(res.v - XI).sum() < e_ols and res.converged
    assert abs(res.v[2] - XI[2]) < 0.05
    resp = solve_irls_H(H, y, sigma=0.05, lam=1.0, prior_precision=planar_prior_precision(0.3))
    assert abs(resp.v[1]) < abs(res.v[1]) + 1e-9      # prior pulls v_y toward 0


def test_integration_circle_closes():
    K = 100; t = np.arange(K + 1) * 0.1
    xi = np.tile([5.0, 0.0, 2 * np.pi / 10], (K + 1, 1))
    P = poses_from_twists(xi, t)
    assert np.allclose(P[-1][:2, 3], 0, atol=1e-6)


def test_gt_twists_roundtrip():
    K = 60; t = np.arange(K + 1) * 0.077
    xi = np.tile([6.0, 0.0, 0.3], (K + 1, 1))
    est = gt_twists(poses_from_twists(xi, t), t)
    assert np.allclose(est[1:-1], xi[1:-1], atol=2e-2)


def test_ate_and_rpe():
    t = np.arange(201) * 0.1
    xi = np.tile([10.0, 0, 0], (201, 1))
    gt = poses_from_twists(xi, t)
    assert ate_xy(gt, gt) == 0
    est = poses_from_twists(xi * [1.1, 1, 1], t)          # 10% scale error
    r = rpe_segments(est, gt, lengths=(10, 25, 50))
    for L, (tr, rot) in r.items():
        assert tr == pytest.approx(10.0, abs=0.5) and rot == pytest.approx(0, abs=1e-6)


def test_sign_test_detects_flip():
    H, _ = multi_radar(sigma=0.0)
    xi = XI
    ok = sign_test([H], [H @ xi], [xi])
    flipped = sign_test([H], [-(H @ xi)], [xi])
    assert ok["sign"] == 1.0 and flipped["sign"] == -1.0
    assert ok["frac_plus"] > 0.99 and flipped["frac_minus"] > 0.99


def test_planar_pose_and_wrap():
    from scipy.spatial.transform import Rotation as Rot
    T = np.eye(4); T[:3, :3] = Rot.from_euler("zyx", [0.7, 0.1, -0.05]).as_matrix(); T[:3, 3] = [1, 2, 3]
    P = planar_pose(T)
    assert P[2, 3] == 0 and np.allclose(P[:2, 3], [1, 2])
    assert wrap(3 * np.pi) == pytest.approx(np.pi, abs=1e-9) or wrap(3 * np.pi) == pytest.approx(-np.pi, abs=1e-9)


# ------------------------------------------------------------ ablation specs
from evaluation_runner import SPECS, estimate


def _rid_data(sigma=0.02):
    Hs, ys, rid = [], [], []
    for i, lev in enumerate(LEVERS.values()):
        th = rng.uniform(-1.4, 1.4, 150) + (np.pi if lev[0] < 0 else 0.0)
        r = np.column_stack([np.cos(th), np.sin(th), np.zeros(150)])
        H = planar_rows(r, lev)
        Hs.append(H); ys.append(H @ XI + rng.normal(0, sigma, 150)); rid.append(np.full(150, i))
    return np.vstack(Hs), np.concatenate(ys), np.concatenate(rid)


def test_estimate_all_radars_recovers_yaw_rate():
    H, y, rid = _rid_data()
    xi, res = estimate(H, y, rid, SPECS["IRLS"], 0.05, 0.3)
    assert np.allclose(xi, XI, atol=0.05) and res is not None


def test_estimate_wz0_forces_zero_yaw_rate():
    H, y, rid = _rid_data()
    xi, _ = estimate(H, y, rid, SPECS["IRLS all, wz=0"], 0.05, 0.3)
    assert xi[2] == 0.0 and abs(xi[0] - XI[0]) < 0.5


def test_estimate_front_only_is_finite_and_needs_enough_points():
    H, y, rid = _rid_data()
    xi, _ = estimate(H, y, rid, SPECS["IRLS front+prior"], 0.05, 0.3)
    assert np.isfinite(xi).all() and abs(xi[0] - XI[0]) < 0.5
    none, _ = estimate(H[:3], y[:3], rid[:3], SPECS["IRLS"], 0.05, 0.3)
    assert none is None


def test_front_only_vy_and_wz_are_confounded_without_prior():
    """A radar on the x-axis (l_y = 0): w_z column = l_x * v_y column -> FIM rank 2."""
    H, _, rid = _rid_data()
    Hf = H[rid == 0]
    assert fim_from_H(Hf, 0.1).rank == 2


# ---------------------------------------------------------------- tuning
from tuning import ema, loso, DEFAULT


def test_ema_identity_and_smoothing():
    x = np.array([[0.0], [10.0], [0.0], [10.0]])
    assert np.allclose(ema(x, 1.0), x)
    s = ema(x, 0.5)
    assert s[0, 0] == 0.0 and s[1, 0] == 5.0 and s[2, 0] == 2.5


def test_weak_yaw_rate_prior_shrinks_wz():
    H, y, rid = _rid_data()
    free, _ = estimate(H, y, rid, SPECS["IRLS+prior"], 0.05, 0.3)
    tight, _ = estimate(H, y, rid, SPECS["IRLS+prior"], 0.05, 0.3, sigma_w=0.01)
    assert abs(tight[2]) < abs(free[2]) and abs(free[2] - XI[2]) < 0.05


def test_loso_excludes_held_out_scene():
    c1, c2 = DEFAULT, (0.1, None, 1.0)
    # c2 is great on scenes a, b but terrible on c; held-out c must not be able to "see" itself
    sc = lambda v: dict(score=v, rpe=0, rot=0, ate=0, wz=0)
    table = {c1: {"a": sc(5), "b": sc(5), "c": sc(5)}, c2: {"a": sc(1), "b": sc(1), "c": sc(100)}}
    r = loso(table, ["a", "b", "c"], [c1, c2])
    assert r["c"]["chosen"] == c2 and r["c"]["tuned"]["score"] == 100     # tuned on a,b only
    assert r["a"]["chosen"] == c1                                           # rest = b, c -> c1 wins
