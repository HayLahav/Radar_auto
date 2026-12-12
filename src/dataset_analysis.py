"""Dataset audit for nuScenes(-mini) radar vs. the Radar_ego architecture.

Usage (Colab):  !python /content/Radar_ego/src/dataset_analysis.py \
                    --root /content/nuscenes --out /content/drive/MyDrive/Radar_ego_data/results

Answers: input sizes, distributions, label balance (moving vs static), and whether
the data suits (a) the IRLS/FIM solver, (b) the BEV grid, (c) diffusion training.
"""
from __future__ import annotations

import argparse, json, os, sys
from collections import Counter, defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyquaternion import Quaternion

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_loader import _read_pcd

RADARS = ["RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT",
          "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT"]
MOVING_MPS = 0.5          # annotated object counts as moving above this speed
MIN_PTS = 15              # rough minimum for a stable 3-DoF (really 2-DoF here) fit


def pct(a, q): return float(np.percentile(a, q)) if len(a) else float("nan")


def cond_2d(rhat_xy: np.ndarray) -> float:
    """Condition number of the xy block of F = sum r r^T (z is unobservable: radar z=0)."""
    if len(rhat_xy) < 2: return float("inf")
    ev = np.linalg.eigvalsh(rhat_xy.T @ rhat_xy)
    return float(ev[-1] / ev[0]) if ev[0] > 1e-9 * max(ev[-1], 1e-12) else float("inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", default=".")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--stride", type=int, default=2, help="use every k-th radar sweep")
    a = ap.parse_args()
    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(version=a.version, dataroot=a.root, verbose=False)
    os.makedirs(a.out, exist_ok=True)
    R = {}

    # ---------------------------------------------------------------- scenes
    R["n_scenes"] = len(nusc.scene); R["n_keyframes"] = len(nusc.sample)
    scenes = [(s["name"], s["nbr_samples"], s["description"]) for s in nusc.scene]
    print("\n== SCENES =="); [print(f"  {n}: {k} keyframes | {d}") for n, k, d in scenes]
    kw = Counter(w for _, _, d in scenes for w in
                 ("night", "rain", "wet", "sunny", "clear", "dark", "parking", "intersection")
                 if w in d.lower())
    R["description_keywords"] = dict(kw); print("  keywords:", dict(kw))

    # ------------------------------------------- per-frame radar statistics
    per_ch = defaultdict(list)          # channel -> list of dicts
    ego_t, ego_p, ego_q = defaultdict(list), defaultdict(list), defaultdict(list)
    sweeps_per_ch = Counter(); key_per_ch = Counter()
    for sd in nusc.sample_data:
        ch = sd["filename"].split("/")[1] if sd["filename"].startswith(("samples", "sweeps")) else ""
        if ch not in RADARS: continue
        sweeps_per_ch[ch] += 1; key_per_ch[ch] += int(sd["is_key_frame"])
    R["radar_sweeps_per_channel"] = dict(sweeps_per_ch); R["radar_keyframes_per_channel"] = dict(key_per_ch)
    print("\n== SIZES ==\n  radar files per channel (all sweeps):", dict(sweeps_per_ch),
          "\n  keyframe radar files per channel:", dict(key_per_ch))

    cnt = 0
    for sd in nusc.sample_data:
        ch = sd["filename"].split("/")[1] if sd["filename"].startswith(("samples", "sweeps")) else ""
        if ch not in RADARS: continue
        cnt += 1
        if cnt % a.stride: continue
        d = _read_pcd(os.path.join(a.root, sd["filename"]))
        x, y = d["x"].astype(float), d["y"].astype(float)
        r = np.maximum(np.hypot(x, y), 1e-6)
        vr = (d["vx"] * x + d["vy"] * y) / r
        finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(vr) & np.isfinite(d["rcs"])
        R.setdefault("nonfinite_points", 0); R["nonfinite_points"] += int((~finite).sum())
        valid = (d["invalid_state"] == 0) & finite
        per_ch[ch].append(dict(n=len(x), nvalid=int(valid.sum()), rcs=d["rcs"][valid],
                               vr=vr[valid], rng=r[valid], az=np.arctan2(y, x)[valid],
                               dyn=d["dyn_prop"][valid], amb=d["ambig_state"][valid]))
    print("\n== POINTS PER FRAME (valid points) ==")
    R["points_per_frame"] = {}
    for ch in RADARS:
        n = np.array([f["nvalid"] for f in per_ch[ch]])
        tot = np.array([f["n"] for f in per_ch[ch]])
        R["points_per_frame"][ch] = dict(frames=len(n), median=pct(n, 50), p5=pct(n, 5), p95=pct(n, 95),
                                         frac_below_min=float((n < MIN_PTS).mean()),
                                         valid_frac=float(n.sum() / max(tot.sum(), 1)))
        print(f"  {ch:18s} frames={len(n):5d} median={pct(n,50):5.0f} p5={pct(n,5):4.0f} "
              f"p95={pct(n,95):4.0f} <{MIN_PTS}pts={100*(n<MIN_PTS).mean():5.1f}%  valid={100*n.sum()/max(tot.sum(),1):4.1f}%")

    allf = [f for ch in RADARS for f in per_ch[ch]]
    vr_all = np.concatenate([f["vr"] for f in allf]); rcs_all = np.concatenate([f["rcs"] for f in allf])
    rng_all = np.concatenate([f["rng"] for f in allf])
    R["vr_percentiles"] = {q: pct(vr_all, q) for q in (1, 5, 25, 50, 75, 95, 99)}
    R["rcs_percentiles"] = {q: pct(rcs_all, q) for q in (1, 25, 50, 75, 99)}
    R["range_percentiles"] = {q: pct(rng_all, q) for q in (5, 50, 95, 99)}
    print("\n== DISTRIBUTIONS (all radars, valid points) ==")
    for k in ("vr_percentiles", "rcs_percentiles", "range_percentiles"): print(f"  {k}: {R[k]}")
    dyn_c = Counter(np.concatenate([f["dyn"] for f in allf]).tolist())
    R["dyn_prop_counts"] = {int(k): v for k, v in dyn_c.items()}
    print("  dyn_prop (sensor's own motion class) counts:", R["dyn_prop_counts"])

    # ------------------------------------------------ ego motion / balance
    print("\n== EGO MOTION (from ego_pose of RADAR_FRONT) ==")
    sp, yr, dts = [], [], []
    for scene in nusc.scene:
        tok, prev = nusc.get("sample", scene["first_sample_token"])["data"]["RADAR_FRONT"], None
        while tok:
            sd = nusc.get("sample_data", tok); ep = nusc.get("ego_pose", sd["ego_pose_token"])
            if prev is not None:
                dt = (ep["timestamp"] - prev["timestamp"]) * 1e-6
                if 0 < dt < 0.5:
                    sp.append(np.linalg.norm(np.array(ep["translation"]) - np.array(prev["translation"])) / dt)
                    dq = Quaternion(prev["rotation"]).inverse * Quaternion(ep["rotation"])
                    yr.append(dq.angle * np.sign(dq.axis[2] or 1) / dt); dts.append(dt)
            prev = ep; tok = sd["next"]
    sp, yr, dts = map(np.array, (sp, yr, dts))
    R["ego"] = dict(speed_mps={q: pct(sp, q) for q in (5, 25, 50, 75, 95)},
                    stationary_frac=float((sp < 0.5).mean()),
                    abs_yaw_rate_dps={q: float(np.degrees(pct(np.abs(yr), q))) for q in (50, 95, 99)},
                    radar_dt_s={q: pct(dts, q) for q in (5, 50, 95)})
    print(" ", R["ego"])
    print(f"  stationary (<{0.5} m/s): {100*R['ego']['stationary_frac']:.1f}% of intervals "
          "(Doppler of static scene is ~0 there: trivial, but also uninformative for scale/sign checks)")

    # --------------------------------- labels: dynamic vs static, FIM (keyframes)
    print("\n== LABELS (keyframes only; annotations are 2 Hz) ==")
    cat_c, mov_c = Counter(), Counter()
    n_dyn_pts = n_all_pts = 0; dyn_frac_frames = []; k_single, k_merged = [], []
    from nuscenes.utils.geometry_utils import points_in_box
    for s in nusc.sample:
        for t in s["anns"]:
            ann = nusc.get("sample_annotation", t); c = ann["category_name"]
            v = nusc.box_velocity(t)[:2]; moving = bool(np.isfinite(v).all() and np.linalg.norm(v) > MOVING_MPS)
            cat_c[c] += 1; mov_c[c] += moving
        rh_ego = []
        for ch in RADARS:
            sd = nusc.get("sample_data", s["data"][ch])
            d = _read_pcd(os.path.join(a.root, sd["filename"])); ok = d["invalid_state"] == 0
            pts = np.vstack([d["x"][ok], d["y"][ok], d["z"][ok]]).astype(float)
            if pts.shape[1] == 0: continue
            _, boxes, _ = nusc.get_sample_data(sd["token"])
            mask = np.zeros(pts.shape[1], bool)
            for b in boxes:
                v = nusc.box_velocity(b.token)[:2]
                if np.isfinite(v).all() and np.linalg.norm(v) > MOVING_MPS:
                    mask |= points_in_box(b, pts, wlh_factor=1.3)
            n_dyn_pts += int(mask.sum()); n_all_pts += pts.shape[1]
            rh = (pts / np.maximum(np.linalg.norm(pts, axis=0), 1e-6)).T
            k_single.append(cond_2d(rh[:, :2]))
            cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            Rm = Quaternion(cs["rotation"]).rotation_matrix
            rh_ego.append((rh @ Rm.T)[:, :2])
    R["annotations_per_category_top"] = dict(cat_c.most_common(12))
    R["moving_share_per_category"] = {c: float(mov_c[c] / cat_c[c]) for c, _ in cat_c.most_common(12)}
    R["dynamic_point_fraction"] = float(n_dyn_pts / max(n_all_pts, 1))
    print("  top categories (count, moving share):")
    for c, k in cat_c.most_common(12): print(f"    {c:40s} {k:5d}  moving {100*mov_c[c]/k:5.1f}%")
    print(f"  radar points inside a MOVING annotated box: {100*R['dynamic_point_fraction']:.1f}% "
          "(lower bound on outliers: unlabeled movers and multipath are not counted)")
    # merged condition per keyframe (second pass is cheap: recompute from stored per-radar lists)
    # merged across 5 radars needs per-keyframe grouping; recompute compactly:
    for s in nusc.sample:
        parts = []
        for ch in RADARS:
            sd = nusc.get("sample_data", s["data"][ch]); d = _read_pcd(os.path.join(a.root, sd["filename"]))
            ok = d["invalid_state"] == 0; p = np.vstack([d["x"][ok], d["y"][ok], d["z"][ok]]).T.astype(float)
            if len(p) == 0: continue
            rh = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-6)
            Rm = Quaternion(nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])["rotation"]).rotation_matrix
            parts.append((rh @ Rm.T)[:, :2])
        k_merged.append(cond_2d(np.vstack(parts)) if parts else float("inf"))
    k_single, k_merged = np.array(k_single), np.array(k_merged)
    fin = lambda x: x[np.isfinite(x)]
    R["fim_cond_2d"] = dict(single_radar_median=pct(fin(k_single), 50), single_radar_inf_frac=float((~np.isfinite(k_single)).mean()),
                            merged_median=pct(fin(k_merged), 50), merged_p95=pct(fin(k_merged), 95),
                            merged_gt1e3_frac=float((~(k_merged < 1e3)).mean()))
    print("\n== OBSERVABILITY (xy block of FIM; z unobservable since radar z=0) ==")
    print(" ", R["fim_cond_2d"])

    # --------------------------------------------------------------- BEV / size
    med_all = np.median([f["nvalid"] for f in per_ch["RADAR_FRONT"]])
    merged_pts = 5 * np.median([np.median([f["nvalid"] for f in per_ch[c]]) for c in RADARS])
    R["bev_occupancy_pct_single"] = float(100 * med_all / 256**2)
    R["bev_occupancy_pct_merged"] = float(100 * merged_pts / 256**2)
    R["train_windows_triplets"] = int(max(R["n_keyframes"] - 2 * R["n_scenes"], 0))
    print("\n== BEV / TRAINING SIZE ==")
    print(f"  256x256 grid occupancy: single radar ~{R['bev_occupancy_pct_single']:.2f}% , 5 radars merged ~{R['bev_occupancy_pct_merged']:.2f}%")
    print(f"  keyframe (t-1,t,t+1) triplets: {R['train_windows_triplets']}  (sweeps give ~6x more at 13 Hz, but are heavily correlated)")

    # ------------------------------------------------------------------ verdict
    pf = R["points_per_frame"]["RADAR_FRONT"]
    flags = {
        "points_enough (front median >= 30)": pf["median"] >= 30,
        f"few sparse frames (<{MIN_PTS} pts) < 10%": pf["frac_below_min"] < 0.10,
        "merged 2D FIM well conditioned (median < 100)": R["fim_cond_2d"]["merged_median"] < 100,
        "dynamic points < 30%": R["dynamic_point_fraction"] < 0.30,
        "not mostly stationary (< 30%)": R["ego"]["stationary_frac"] < 0.30,
        "enough data for diffusion (>= 5000 independent windows)": R["train_windows_triplets"] >= 5000,
    }
    R["checks"] = {k: bool(v) for k, v in flags.items()}
    print("\n== SUITABILITY CHECKS =="); [print(f"  [{'OK ' if v else 'NO '}] {k}") for k, v in flags.items()]

    # -------------------------------------------------------------------- plots
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    for ch in RADARS: ax[0, 0].hist([f["nvalid"] for f in per_ch[ch]], bins=40, alpha=.5, label=ch)
    ax[0, 0].set_title("valid points / frame"); ax[0, 0].legend(fontsize=6)
    ax[0, 1].hist(vr_all, bins=100); ax[0, 1].set_yscale("log"); ax[0, 1].set_title("radial velocity (uncomp.)")
    ax[0, 2].hist(rcs_all, bins=60); ax[0, 2].set_title("RCS [dBsm]")
    ax[1, 0].hist(sp, bins=60); ax[1, 0].set_title("ego speed [m/s]")
    ax[1, 1].hist(np.degrees(np.abs(yr)), bins=60); ax[1, 1].set_yscale("log"); ax[1, 1].set_title("|yaw rate| [deg/s]")
    top = cat_c.most_common(10)
    ax[1, 2].barh([c.split(".", 1)[-1] for c, _ in top][::-1], [k for _, k in top][::-1])
    ax[1, 2].set_title("annotations per category")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "dataset_analysis.png"), dpi=110)
    with open(os.path.join(a.out, "dataset_analysis.json"), "w") as f: json.dump(R, f, indent=2, default=str)
    print(f"\nsaved {a.out}/dataset_analysis.png and .json")


if __name__ == "__main__":
    main()
