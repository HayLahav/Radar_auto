import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pytest

from nvidia_loader import build_scene, extrinsics_for_clip
from self_calib import apply_deltas, calibrate, mount_yaws, solve_at, self_calibrate
from test_nvidia_loader import make_ego, make_ext, make_radar, SENS, CLIP, V


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(5)
    ext = extrinsics_for_clip(make_ext(), CLIP)
    sc = build_scene({s: make_radar(s, rng) for s in SENS}, ext, make_ego(), name="s")
    return sc, ext


def test_mount_yaws_read_from_the_extrinsics(setup):
    sc, ext = setup
    assert mount_yaws(sc, ext) == pytest.approx([0.0, np.pi / 2], abs=1e-9)


def test_zero_rotation_is_identity_and_rotation_round_trips(setup):
    sc, ext = setup
    same = apply_deltas(sc, ext, [0.0, 0.0]); assert all(np.allclose(a, b) for a, b in zip(same, sc["H"]))
    back = apply_deltas(dict(sc, H=apply_deltas(sc, ext, [0.03, -0.02])), ext, [-0.03, 0.02])
    assert all(np.allclose(a[:, :2], b[:, :2], atol=1e-9) for a, b in zip(back, sc["H"]))


def test_calibrate_recovers_a_known_antisymmetric_yaw_error(setup):
    sc, ext = setup
    a_true = np.radians(1.5); cosp = np.cos(mount_yaws(sc, ext))
    bad = dict(sc, H=apply_deltas(sc, ext, a_true * cosp))
    deltas, info = calibrate(bad, ext, sc["xi_gt"][:, 2], min_frames=10)                      # reference = true yaw rate
    assert info["applied"] and info["a_deg"] == pytest.approx(-1.5, abs=0.5)
    fixed = dict(bad, H=apply_deltas(bad, ext, deltas)); frames = np.arange(5, len(sc["t"]) - 5)
    before = np.abs(solve_at(bad, frames)[:, 2] - sc["xi_gt"][frames, 2]).mean()
    after = np.abs(solve_at(fixed, frames)[:, 2] - sc["xi_gt"][frames, 2]).mean()
    assert after < 0.6 * before


def test_a_clean_scene_is_left_alone(setup):
    sc, ext = setup
    deltas, info = calibrate(sc, ext, sc["xi_gt"][:, 2], min_frames=10)
    assert not info["applied"] and np.all(deltas == 0)
    fixed, info2 = self_calibrate(sc, ext, wz_ref=sc["xi_gt"][:, 2], min_frames=10)
    assert all(np.allclose(a, b) for a, b in zip(fixed["H"], sc["H"]))


def test_prepare_clip_returns_matching_scenes(tmp_path):
    from nvidia_pipeline import prepare_clip
    from test_nvidia_loader import make_radar
    d = tmp_path / "abcd1234-0000-0000-0000-000000000000"; d.mkdir(); rng = np.random.default_rng(3)
    for s in SENS: make_radar(s, rng).to_parquet(d / f"{s}.parquet")
    make_ego().to_parquet(d / "egomotion.parquet"); make_ext().loc[[CLIP]].to_parquet(d / "extrinsics.parquet")
    sc, same, info = prepare_clip(str(d), dealias=False, self_cal=False)
    assert info is None and same is sc
    sc, cal, info = prepare_clip(str(d), dealias=False, self_cal=True, min_frames=10)
    assert "a_deg" in info and len(cal["H"]) == len(sc["H"]) and (cal is sc) == (not info["applied"])
