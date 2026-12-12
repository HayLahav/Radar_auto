import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from doppler_solver import (build_H, fim, solve_ols, solve_irls, los_from_angles,
                            nonholonomic_precision)
from trajectory_builder import integrate

rng = np.random.default_rng(0)


def scene(n=400, v=(10.0, 0.2, 0.0), sigma=0.05, frac_dyn=0.3, az=(-1.2, 1.2)):
    a = rng.uniform(*az, n); e = rng.uniform(-0.2, 0.2, n)
    r = los_from_angles(a, e)
    y = build_H(r) @ np.array(v) + rng.normal(0, sigma, n)
    dyn = rng.random(n) < frac_dyn
    y[dyn] += rng.uniform(-8, 8, dyn.sum())
    return r, y, dyn


def test_ols_exact_noiseless():
    r, y, _ = scene(frac_dyn=0, sigma=0)
    assert np.allclose(solve_ols(r, y), [10, 0.2, 0], atol=1e-9)


def test_irls_beats_ols_with_outliers():
    r, y, dyn = scene()
    v_true = np.array([10, 0.2, 0])
    e_ols = np.linalg.norm(solve_ols(r, y) - v_true)
    for k in ("huber", "cauchy"):
        res = solve_irls(r, y, sigma=0.05, kernel=k)
        assert np.linalg.norm(res.v - v_true) < e_ols
        assert np.linalg.norm(res.v - v_true) < 0.3
        assert res.converged


def test_fim_degenerate_and_prior_fixes_it():
    r, y, _ = scene(frac_dyn=0, az=(-0.001, 0.001))  # boresight only
    info = fim(r, 0.05)
    assert info.degenerate
    P = nonholonomic_precision(sigma_y=0.05, sigma_z=0.05)
    res = solve_irls(r, y, sigma=0.05, lam=1.0, prior_precision=P)
    assert abs(res.v[0] - 10) < 0.2 and abs(res.v[1]) < 0.1  # vy held to prior
    assert np.all(np.isfinite(res.cov))


def test_fim_well_conditioned_wide_fov():
    r, _, _ = scene()
    assert fim(r, 0.05).rank == 3


def test_dead_reckoning_straight_line():
    t = np.arange(11) * 0.1
    T = integrate(np.tile([10, 0, 0], (10, 1)), t)
    assert np.allclose(T[-1][:3, 3], [10, 0, 0])
    # constant yaw rate circle closes: w=2pi/10 rad/s, 10 s
    w = np.tile([0, 0, 2 * np.pi / 10], (100, 1))
    T = integrate(np.tile([5, 0, 0], (100, 1)), np.arange(101) * 0.1, omegas=w)
    assert np.allclose(T[-1][:3, 3], 0, atol=1e-6)
