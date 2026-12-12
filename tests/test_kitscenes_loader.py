import io, json, sys, pathlib, zipfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import pytest

from kitscenes_loader import build_scene

V = 10.0


def rz(deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


MOUNT = {"radar_front": (0.0, [0.4, 0.0, 0.0]), "radar_left": (120.0, [-0.8, 0.5, 0.0]), "radar_right": (-120.0, [-0.8, -0.5, 0.0])}


def make_scene_dir(tmp_path, dop_sign=1.0, az_sign=1.0):
    """Straight drive at V m/s along +x, static world. range_rate is written as dop_sign * y_true, azimuth as az_sign * az_true."""
    d = tmp_path / "scn"; (d / "calibration").mkdir(parents=True)
    n = 60; t = 0.05 + 0.1 * np.arange(n)
    np.savetxt(d / "poses.txt", np.c_[t, V * t, np.zeros(n), np.zeros(n), np.zeros((n, 3)), np.ones(n)], fmt="%.6f")
    calib = {"reference": "pose_frame"}
    for r, (yaw, p) in MOUNT.items():
        T = np.eye(4); T[:3, :3] = rz(yaw); T[:3, 3] = p; calib[r] = {"T_to_reference": T.tolist()}
    json.dump(calib, open(d / "calibration" / "calib.json", "w"))
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(d / "radar.zip", "w") as zf:
        for r, (yaw, p) in MOUNT.items():
            for i in range(n):
                m = 80; az = rng.uniform(-0.8, 0.8, m); el = rng.uniform(-0.1, 0.1, m); rg = rng.uniform(10, 80, m)
                u = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1) @ rz(yaw).T      # LOS in the reference frame
                y_true = -u[:, 0] * V                                                                              # static world seen from a car moving at +V
                df = pd.DataFrame(dict(azimuth=az_sign * az, elevation=el, range=rg, range_rate=dop_sign * y_true, timestamp=t[i]))
                buf = io.BytesIO(); df.to_parquet(buf); zf.writestr(f"scn/{r}/{i:010d}.parquet", buf.getvalue())
    return str(d)


def test_scene_matches_ground_truth_motion(tmp_path):
    sc = build_scene(make_scene_dir(tmp_path))
    assert sc["sensors"] == ["radar_front", "radar_left", "radar_right"] and len(sc["H"]) == len(sc["t"]) >= 50
    err = np.mean([np.mean(np.abs(H @ x - y)) for H, y, x in zip(sc["H"], sc["y"], sc["xi_gt"])])
    assert err < 0.05 and sc["xi_gt"][10, 0] == pytest.approx(V, abs=0.05)


def test_sign_options_undo_a_flipped_file(tmp_path):
    sc = build_scene(make_scene_dir(tmp_path, dop_sign=-1.0, az_sign=-1.0), dop_sign=-1.0, az_sign=-1.0)
    err = np.mean([np.mean(np.abs(H @ x - y)) for H, y, x in zip(sc["H"], sc["y"], sc["xi_gt"])])
    assert err < 0.05
    bad = build_scene(make_scene_dir(tmp_path / "b", dop_sign=-1.0))
    assert np.mean([np.mean(np.abs(H @ x - y)) for H, y, x in zip(bad["H"], bad["y"], bad["xi_gt"])]) > 1.0
