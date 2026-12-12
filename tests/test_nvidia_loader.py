import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation as Rot

from nvidia_loader import build_scene, clean_scans, extrinsics_for_clip, ego_poses_at, los_sensor, load_cached_clip
from evaluation_runner import sign_test, run_scene, metrics
from doppler_solver import solve_irls_H

V, W = 8.0, 0.1                                     # forward speed [m/s], yaw rate [rad/s]
CLIP = "abcd1234-0000-0000-0000-000000000000"
SENS = {"radar_front_center_srr_0": (np.array([3.7, 0.0, 0.3]), 0.0),
        "radar_side_left_srr_0": (np.array([1.2, 0.9, 0.2]), np.pi / 2)}        # (position, yaw of sensor in rig)


def make_ego(T=6.0, hz=100):
    t = np.arange(-0.2, T, 1 / hz); psi = W * t
    x, y = V / W * np.sin(psi), V / W * (1 - np.cos(psi))
    q = Rot.from_euler("z", psi).as_quat()
    return pd.DataFrame(dict(timestamp=(t * 1e6).astype(np.int64), qx=q[:, 0], qy=q[:, 1], qz=q[:, 2], qw=q[:, 3],
                             x=x, y=y, z=0 * t, vx=V * np.cos(psi), vy=V * np.sin(psi), vz=0 * t))


def make_ext():
    rows = []
    for s, (p, yaw) in SENS.items():
        q = Rot.from_euler("z", yaw).as_quat()
        rows.append(dict(clip_id=CLIP, sensor_name=s, qx=q[0], qy=q[1], qz=q[2], qw=q[3], x=p[0], y=p[1], z=p[2]))
    return pd.DataFrame(rows).set_index(["clip_id", "sensor_name"])


def make_radar(sensor, rng, T=6.0, scan_dt=0.05, n=120):
    p, yaw = SENS[sensor]; R = Rot.from_euler("z", yaw).as_matrix(); rows = []
    for k, ts in enumerate(np.arange(0.0, T - 0.1, scan_dt)):
        az = rng.uniform(-1.0, 1.0, n); el = rng.uniform(-0.2, 0.2, n); d = rng.uniform(5, 60, n)
        ue = los_sensor(az, el) @ R.T
        vr = -(ue[:, 0] * V + ue[:, 1] * (W * p[0]) + (-ue[:, 0] * W * p[1])) + rng.normal(0, 0.03, n)   # -(r.(v + w x l))
        df = pd.DataFrame(dict(timestamp=int(ts * 1e6), azimuth=az, elevation=el, distance=d, radial_velocity=vr,
                               exist_probb=100, snr=10.0)); df.index = pd.Index([k] * n, name="scan_index"); rows.append(df)
    out = pd.concat(rows)
    junk = out.iloc[:30].copy(); junk["exist_probb"] = 0; junk["radial_velocity"] = 99.0   # must be dropped
    junk.index = out.index[:30]
    return pd.concat([out, junk]).sort_index(kind="stable")


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(0)
    radar = {s: make_radar(s, rng) for s in SENS}
    return build_scene(radar, extrinsics_for_clip(make_ext(), CLIP), make_ego(), name="synth")


def test_clean_scans_drops_low_confidence_and_groups_by_scan():
    sc = clean_scans(make_radar("radar_front_center_srr_0", np.random.default_rng(1)))
    assert all(np.all(np.abs(s[4]) < 50) for s in sc) and sc[0][0] == 0.0 and len(sc) > 100


def test_scene_structure_matches_nuscenes_loader_contract(scene):
    K = len(scene["t"])
    for key in ("H", "y", "rid", "pts", "n_radars"): assert len(scene[key]) == K
    assert scene["T_gt"].shape == (K, 4, 4) and scene["xi_gt"].shape == (K, 3)
    assert scene["H"][0].shape[1] == 3 and set(np.concatenate(scene["rid"])) == {0, 1}
    assert np.allclose(scene["T_gt"][0], np.eye(4), atol=1e-9)


def test_ground_truth_twist_and_doppler_are_consistent(scene):
    xi = scene["xi_gt"][5:-5]
    assert np.allclose(xi[:, 0], V, atol=0.05) and np.allclose(xi[:, 1], 0, atol=0.05) and np.allclose(xi[:, 2], W, atol=0.01)
    st = sign_test(scene["H"], scene["y"], scene["xi_gt"], tol=0.3)
    assert st["sign"] == 1.0 and st["frac_plus"] > 0.95 and st["frac_minus"] < 0.05


def test_solver_recovers_twist_and_yaw_rate_from_two_radars(scene):
    k = 40; res = solve_irls_H(scene["H"][k], scene["y"][k], sigma=0.1)
    assert res.v[0] == pytest.approx(V, abs=0.1) and res.v[2] == pytest.approx(W, abs=0.02)


def test_full_pipeline_runs_and_integrates_close_to_truth(scene):
    est = run_scene(scene, 1.0, 0.1, 0.3)
    m = metrics(scene, est)
    assert m["IRLS+prior"]["ate"] < 1.0 and m["IRLS+prior"]["rmse_vx"] < 0.15


def test_ego_poses_interpolate_between_samples():
    P = ego_poses_at(make_ego(), np.array([1.234]))
    assert P[0, 0, 3] == pytest.approx(V / W * np.sin(W * 1.234), abs=1e-3)


def test_cached_clip_roundtrip(tmp_path):
    d = tmp_path / CLIP; d.mkdir(); rng = np.random.default_rng(2)
    for s in SENS: make_radar(s, rng).to_parquet(d / f"{s}.parquet")
    make_ego().to_parquet(d / "egomotion.parquet"); make_ext().loc[[CLIP]].to_parquet(d / "extrinsics.parquet")
    sc = load_cached_clip(str(d))
    assert sc["name"] == CLIP[:8] and len(sc["t"]) > 50
