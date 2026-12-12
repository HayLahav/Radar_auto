import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pytest
from scipy.io import savemat

from kradar_loader import (KRadarConfig, canonicalize, load_tesseract, tesseract_to_points,
                           unwrap_doppler, load_kitti_poses, load_relative_poses, gt_for_sequence,
                           parse_calib_txt)

SMALL = KRadarConfig(n_d=16, n_r=64, n_a=31, n_e=9, az_sign=1.0, el_sign=1.0)   # tiny tensor (defaults are 260 MB)
rng = np.random.default_rng(0)


def tensor_with_peaks(peaks, cfg=SMALL, noise=1.0, amp=200.0):
    T = rng.uniform(0.5, 1.5, cfg.shape).astype(np.float32) * noise
    for d, r, a, e in peaks: T[d, r, a, e] = amp
    return T


def test_default_config_matches_documented_shape():
    c = KRadarConfig()
    assert c.shape == (64, 256, 107, 37)
    assert c.doppler_span == pytest.approx(3.84)


def test_canonicalize_any_stored_order():
    T = rng.random(SMALL.shape).astype(np.float32)
    for perm in [(0, 1, 2, 3), (1, 2, 3, 0), (3, 2, 1, 0), (2, 0, 3, 1)]:
        stored = np.transpose(T, perm)
        assert np.array_equal(canonicalize(stored, SMALL), T)


def test_canonicalize_rejects_wrong_shape():
    with pytest.raises(ValueError):
        canonicalize(np.zeros((5, 6, 7, 8)), SMALL)


def test_load_tesseract_from_mat(tmp_path):
    T = tensor_with_peaks([(3, 10, 5, 2)])
    p = tmp_path / "frame.mat"
    savemat(p, {"arrDREA": np.transpose(T, (1, 0, 2, 3)), "meta": np.array([1, 2])})   # R,D,A,E stored
    out = load_tesseract(str(p), SMALL)
    assert out.shape == SMALL.shape and np.allclose(out, T)


def test_peak_to_point_geometry_and_doppler():
    cfg = SMALL
    d, r, a, e = 11, 20, 20, 4                    # centre azimuth bin = 15, centre elevation bin = 4
    pts = tesseract_to_points(tensor_with_peaks([(d, r, a, e)]), cfg)
    assert len(pts.vr) == 1
    rng_m = (r + 0.5) * cfg.range_res
    az = np.radians((a - 15) * cfg.az_res_deg); el = 0.0
    assert pts.xyz[0] == pytest.approx([rng_m * np.cos(az), rng_m * np.sin(az), 0.0], abs=1e-6)
    assert pts.vr[0] == pytest.approx((d - cfg.n_d // 2) * cfg.dopp_res)
    assert pts.rcs[0] == pytest.approx(10 * np.log10(200.0))


def test_signs_are_configurable():
    cfg = KRadarConfig(n_d=16, n_r=64, n_a=31, n_e=9, az_sign=-1.0, doppler_sign=-1.0)
    pts = tesseract_to_points(tensor_with_peaks([(11, 20, 20, 4)], cfg), cfg)
    assert pts.xyz[0, 1] < 0 and pts.vr[0] == pytest.approx(-(11 - 8) * cfg.dopp_res)


def test_cfar_ignores_noise_and_caps_points():
    peaks = [(5, 10 + 5 * i, 5 + 3 * i, 4) for i in range(5)]
    assert len(tesseract_to_points(tensor_with_peaks(peaks), SMALL).vr) == 5
    assert len(tesseract_to_points(tensor_with_peaks(peaks), SMALL, max_points=2).vr) == 2
    assert len(tesseract_to_points(tensor_with_peaks([]), SMALL).vr) == 0


def test_unwrap_doppler_restores_aliased_values():
    span = 3.84
    rh = np.column_stack([np.cos(np.linspace(-1, 1, 50)), np.sin(np.linspace(-1, 1, 50)), np.zeros(50)])
    v = np.array([10.0, 0.0, 0.0])
    true_vr = -rh @ v
    wrapped = (true_vr + span / 2) % span - span / 2           # what a limited-span radar reports
    assert np.abs(wrapped - true_vr).max() > 1.0               # genuinely aliased
    fixed = unwrap_doppler(wrapped, rh, v + np.array([0.3, 0.1, 0]), span)
    assert np.allclose(fixed, true_vr, atol=1e-9)


def test_kitti_and_relative_poses(tmp_path):
    p = tmp_path / "gt.txt"
    p.write_text("1 0 0 0 0 1 0 0 0 0 1 0\n1 0 0 1 0 1 0 0 0 0 1 0\n1 0 0 2 0 1 0 0 0 0 1 0\n")
    P = load_kitti_poses(str(p))
    assert P.shape == (3, 4, 4) and np.allclose(P[2, :3, 3], [2, 0, 0])
    t, Pp, xi = gt_for_sequence(P, hz=10.0)
    assert xi[1, 0] == pytest.approx(10.0) and abs(xi[1, 1]) < 1e-9            # 1 m per 0.1 s
    q = tmp_path / "rel.txt"
    q.write_text("1 0 0 0 1 2 3\n0.7071068 0 0 0.7071068 0 0 0\n")
    T = load_relative_poses(str(q))
    assert np.allclose(T[0, :3, 3], [1, 2, 3]) and np.allclose(T[1, :2, :2], [[0, -1], [1, 0]], atol=1e-6)
    with pytest.raises(ValueError): load_kitti_poses(str(q))


def test_parse_calib_txt(tmp_path):
    p = tmp_path / "calib.txt"
    p.write_text("# radar to lidar\n-2.54, 0.30, 0.7\n\nname: 1.5 2\n")
    c = parse_calib_txt(str(p))
    assert len(c) == 2 and np.allclose(c[0], [-2.54, 0.3, 0.7]) and np.allclose(c[1], [1.5, 2])


# ------------------------------------------- official-code conventions (axes, signs, calib)
from kradar_loader import load_axes, parse_calib_radar_lidar, parse_label_header


def _axes(cfg):
    return dict(range=np.linspace(0.5, 100, cfg.n_r), azimuth_deg=np.linspace(-51, 51, cfg.n_a),
                elevation_deg=np.linspace(-17, 17, cfg.n_e), doppler=np.linspace(-1.93, 1.93, cfg.n_d))


def test_official_sign_defaults_negate_angles():
    c = KRadarConfig()
    assert c.az_sign == -1.0 and c.el_sign == -1.0           # az = -az, el = -el in the official code


def test_axes_arrays_used_for_geometry_and_doppler():
    cfg = KRadarConfig(n_d=16, n_r=64, n_a=31, n_e=9)         # official signs (-1, -1)
    cfg.axes = _axes(cfg)
    ai, ei, ri, di = 25, 6, 30, 12
    pts = tesseract_to_points(tensor_with_peaks([(di, ri, ai, ei)], cfg), cfg)
    r = cfg.axes["range"][ri]; az = -np.radians(cfg.axes["azimuth_deg"][ai]); el = -np.radians(cfg.axes["elevation_deg"][ei])
    assert pts.xyz[0] == pytest.approx([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)], abs=1e-9)
    assert pts.vr[0] == pytest.approx(cfg.axes["doppler"][di])
    assert pts.xyz[0, 1] < 0                                  # positive azimuth index -> right (negative y)


def test_load_axes_from_mat(tmp_path):
    cfg = KRadarConfig(n_d=16, n_r=64, n_a=31, n_e=9); ax = _axes(cfg)
    savemat(tmp_path / "info_arr.mat", {"arrRange": ax["range"], "arrAzimuth": ax["azimuth_deg"], "arrElevation": ax["elevation_deg"]})
    savemat(tmp_path / "arr_doppler.mat", {"arr_doppler": ax["doppler"]})
    got = load_axes(str(tmp_path / "info_arr.mat"), str(tmp_path / "arr_doppler.mat"))
    for k in ax: assert np.allclose(got[k], ax[k])
    step = 3.86 / 15                                          # linspace(-1.93, 1.93, 16)
    assert KRadarConfig(axes=got).doppler_span == pytest.approx(3.86 + step, abs=1e-6)   # = n_bins * step


def test_doppler_expectation_and_drop_first_bin():
    cfg = KRadarConfig(n_d=16, n_r=64, n_a=31, n_e=9, az_sign=1.0, el_sign=1.0, doppler_mode="expectation")
    cfg.axes = _axes(cfg)
    T = tensor_with_peaks([(5, 20, 15, 4)], cfg, noise=0.0, amp=100.0)    # noiseless: exact weights
    T[6, 20, 15, 4] = 100.0                                   # equal power in two adjacent Doppler bins
    vr = tesseract_to_points(T, cfg).vr[0]
    assert vr == pytest.approx(0.5 * (cfg.axes["doppler"][5] + cfg.axes["doppler"][6]), abs=1e-6)
    cfg2 = KRadarConfig(n_d=16, n_r=64, n_a=31, n_e=9, az_sign=1.0, el_sign=1.0, drop_first_doppler=True)
    T2 = tensor_with_peaks([(0, 20, 15, 4)], cfg2)            # peak only in Doppler bin 0
    assert len(tesseract_to_points(T2, cfg2).vr) == 0


def test_load_tesseract_prefers_official_key(tmp_path):
    cfg = SMALL; T = tensor_with_peaks([(3, 10, 5, 2)], cfg)
    other = rng.random(cfg.shape).astype(np.float32)
    savemat(tmp_path / "f.mat", {"zzz_bigger_decoy": np.concatenate([other, other], axis=0), "arrDREA": np.transpose(T, (0, 1, 3, 2))})
    assert np.allclose(load_tesseract(str(tmp_path / "f.mat"), cfg), T)


def test_parse_calib_radar_lidar_and_label_header(tmp_path):
    p = tmp_path / "calib_radar_lidar.txt"; p.write_text("# frame diff, x, y\n0, -2.54, 0.3\n")
    c = parse_calib_radar_lidar(str(p))
    assert c["frame_diff"] == 0 and np.allclose(c["offset"], [-2.54, 0.3, 0.7]) and np.allclose(c["radar_in_lidar"], [2.54, -0.3, -0.7])
    h = parse_label_header("*, idx=00001_00002_00003_00004_00005, tstamp=1659930000.5")
    assert h["rdr"] == "00001" and h["camr"] == "00005" and h["tstamp"] == pytest.approx(1659930000.5)
