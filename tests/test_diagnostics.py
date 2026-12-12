import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pytest
from diagnostics import fit_scale_offset, binned_error


def test_fit_scale_offset_recovers_known_values():
    gt = np.linspace(-2, 2, 200)
    est = 1.1 * gt + 0.5
    a, b = fit_scale_offset(est, gt)
    assert a == pytest.approx(1.1, abs=1e-9) and b == pytest.approx(0.5, abs=1e-9)


def test_fit_scale_offset_noise_robust():
    rng = np.random.default_rng(0)
    gt = rng.uniform(-3, 3, 2000); est = 0.9 * gt - 0.2 + rng.normal(0, 0.1, 2000)
    a, b = fit_scale_offset(est, gt)
    assert a == pytest.approx(0.9, abs=0.02) and b == pytest.approx(-0.2, abs=0.02)


def test_binned_error_assigns_bins_and_handles_empty():
    speed = np.array([1.0, 1.5, 3.0, 12.0]); err = np.array([1.0, 3.0, -2.0, 0.5])
    b = binned_error(err, speed)
    assert b[0][2] == 2 and b[0][3] == pytest.approx(2.0)             # 0.5-2 m/s: mean of 1, 3
    assert b[1][2] == 1 and b[1][3] == pytest.approx(-2.0)            # 2-5
    assert b[2][2] == 0 and np.isnan(b[2][3])                         # 5-10: empty
    assert b[3][2] == 1 and b[3][4] == pytest.approx(0.5)             # >10
