import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pytest

from dealias import unwrap_to, bootstrap_velocity, dealias_scene
from evaluation_runner import metrics, run_scene
from nvidia_loader import build_scene, extrinsics_for_clip
from test_nvidia_loader import make_ego, make_ext, make_radar, SENS, CLIP, V, W

SPAN = 12.0                                         # forces wrapping: forward-looking returns read about -8*cos


def wrap(y, span=SPAN):
    return (y + span / 2) % span - span / 2


def test_unwrap_to_restores_values_given_a_rough_prediction():
    rng = np.random.default_rng(0); y = rng.uniform(-30, 30, 500)
    assert np.allclose(unwrap_to(wrap(y), y + rng.normal(0, 1.0, 500), SPAN), y, atol=1e-9)


@pytest.fixture(scope="module")
def scenes():
    rng = np.random.default_rng(3)
    sc = build_scene({s: make_radar(s, rng) for s in SENS}, extrinsics_for_clip(make_ext(), CLIP), make_ego(), name="s")
    wrapped = dict(sc); wrapped["y"] = [wrap(y) for y in sc["y"]]
    return sc, wrapped


def test_bootstrap_finds_forward_speed_without_a_prior(scenes):
    sc, w = scenes
    v = bootstrap_velocity(w["H"][10], w["y"][10], SPAN)
    assert v[0] == pytest.approx(V, abs=0.6)


def test_span_per_amb_uses_each_scans_ambiguity(scenes):
    sc, w = scenes
    w2 = dict(w); w2["amb"] = [np.full(len(y), 20.0) for y in w["y"]]           # span = 0.6 * 20 = 12
    d = dealias_scene(w2, span=99.0, sigma=0.1, span_per_amb=0.6)               # constant span 99 would be useless
    frac = np.mean([np.mean(np.abs(a - b) < 0.3) for a, b in zip(d["y"], sc["y"])])
    assert frac > 0.95
    w3 = dict(w); w3["amb"] = [np.full(len(y), np.nan) for y in w["y"]]          # missing ambiguity -> fallback span
    d3 = dealias_scene(w3, span=SPAN, sigma=0.1, span_per_amb=0.6)
    assert np.mean([np.mean(np.abs(a - b) < 0.3) for a, b in zip(d3["y"], sc["y"])]) > 0.95


def test_span_k_divides_by_each_scans_ambiguity(scenes):
    sc, w = scenes
    w2 = dict(w); w2["amb"] = [np.full(len(y), 20.0) for y in w["y"]]           # span = 240 / 20 = 12
    d = dealias_scene(w2, span=99.0, sigma=0.1, span_k=240.0)
    assert np.mean([np.mean(np.abs(a - b) < 0.3) for a, b in zip(d["y"], sc["y"])]) > 0.95
    w3 = dict(w); w3["amb"] = [np.zeros(len(y)) for y in w["y"]]                 # zero ambiguity must not divide by zero
    d3 = dealias_scene(w3, span=SPAN, sigma=0.1, span_k=240.0)
    assert np.mean([np.mean(np.abs(a - b) < 0.3) for a, b in zip(d3["y"], sc["y"])]) > 0.95


def test_wrapped_doppler_breaks_the_solver_and_dealiasing_fixes_it(scenes):
    sc, w = scenes
    m_wrapped = metrics(w, run_scene(w, 1.0, 0.1, 0.3))["IRLS+prior"]
    d = dealias_scene(w, SPAN, sigma=0.1)
    m_fixed = metrics(d, run_scene(d, 1.0, 0.1, 0.3))["IRLS+prior"]
    assert m_fixed["rmse_vx"] < 0.3 and m_fixed["ate"] < 2.0
    assert m_wrapped["rmse_vx"] > 3 * m_fixed["rmse_vx"]                   # wrapping really hurt
    frac = np.mean([np.mean(np.abs(a - b) < 0.3) for a, b in zip(d["y"], sc["y"])])
    assert frac > 0.95 and len(d["y_raw"]) == len(sc["y"])
