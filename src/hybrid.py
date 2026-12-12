"""Hybrid Doppler + geometry odometry (Doppler gives speed, ICP gives drift-free heading).

Per frame pair k -> k+1 the Doppler IRLS twist (trapezoid mean) gives an SE(2) initial guess
(th0, tx0, ty0). ICP then refines it on the fused 5-radar cloud. Two modes:
  "icp_init"            use the refined ICP motion directly (Doppler only initialises ICP)
  "doppler_trans_icp_rot"  rotation from ICP, translation from Doppler velocity integrated with
                        that rotation (Doppler speed is ~10x more accurate than ICP's)
If ICP matches fewer than `min_pairs` points, the Doppler motion is used unchanged.
NOTE: this is a cascade (Doppler -> ICP) - the very design the brief argues against - evaluated
here because the baselines are complementary, not as a claim about the brief's joint model.

Usage (Colab):
  !python /content/Radar_ego/src/hybrid.py --root /content/nuscenes --out <results dir>
"""
from __future__ import annotations

import argparse, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from icp_baseline import icp_2d, icp_trajectory, rot2
from evaluation_runner import load_scene, run_scene, metrics, relative_to_first, wrap
from trajectory_builder import save_tum


def se2_motion(v, th, dt):
    """Planar motion over dt for body velocity v=(vx,vy) and total rotation th.
    Returns translation (tx, ty) in the starting frame (exact SE(2) exponential)."""
    if abs(th) < 1e-6:
        return v[0] * dt, v[1] * dt
    w = th / dt; s, c = np.sin(th), np.cos(th)
    return (s * v[0] - (1 - c) * v[1]) / w, ((1 - c) * v[0] + s * v[1]) / w


def hybrid_trajectory(pts, t, xi, mode="doppler_trans_icp_rot", min_pairs=20, **icp_kw):
    """pts[k]: (N,2) ego-frame points; xi: (K,3) Doppler twists (vx, vy, wz). Returns (poses, xi_out)."""
    assert mode in ("icp_init", "doppler_trans_icp_rot")
    K = len(pts); P = np.tile(np.eye(4), (K, 1, 1)); out = np.zeros((K, 3))
    for k in range(K - 1):
        dt = t[k + 1] - t[k]
        mid = 0.5 * (xi[k] + xi[k + 1])
        th0 = mid[2] * dt; tx0, ty0 = se2_motion(mid[:2], th0, dt)
        th, tx, ty, n = icp_2d(pts[k + 1], pts[k], init=(th0, tx0, ty0), **icp_kw)
        if n < min_pairs:
            th, tx, ty = th0, tx0, ty0
        elif mode == "doppler_trans_icp_rot":
            tx, ty = se2_motion(mid[:2], th, dt)
        T = np.eye(4); T[:2, :2] = rot2(th); T[:2, 3] = [tx, ty]
        P[k + 1] = P[k] @ T
        if dt > 0: out[k] = [tx / dt, ty / dt, wrap(th) / dt]
    out[-1] = out[-2] if K > 1 else 0
    return P, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", default=".")
    ap.add_argument("--version", default="v1.0-mini"); ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--sigma", type=float, default=0.25); ap.add_argument("--sigma-vy", type=float, default=0.3)
    a = ap.parse_args()
    from nuscenes.nuscenes import NuScenes
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    nusc = NuScenes(version=a.version, dataroot=a.root, verbose=False)
    os.makedirs(a.out, exist_ok=True)

    methods = ["IRLS+prior", "ICP + CV", "Hybrid: Doppler-init ICP", "Hybrid: Doppler trans + ICP rot"]
    rows, store = {}, {}
    for s in nusc.scene:
        print("scene", s["name"], flush=True)
        sc = load_scene(nusc, s, a.root, max_frames=a.max_frames)
        dop = run_scene(sc, 1.0, a.sigma, a.sigma_vy)["IRLS+prior"]
        est = {"IRLS+prior": dop}
        P, xi = icp_trajectory(sc["pts"], sc["t"], use_cv=True)
        est["ICP + CV"] = dict(xi=xi, P=relative_to_first(P), outlier_frac=float("nan"), kappa_median=float("nan"))
        for label, mode in (("Hybrid: Doppler-init ICP", "icp_init"), ("Hybrid: Doppler trans + ICP rot", "doppler_trans_icp_rot")):
            P, xi = hybrid_trajectory(sc["pts"], sc["t"], dop["xi"], mode)
            est[label] = dict(xi=xi, P=relative_to_first(P), outlier_frac=float("nan"), kappa_median=float("nan"))
        rows[s["name"]] = metrics(sc, est); store[s["name"]] = (sc, est)
        for m in est: save_tum(os.path.join(a.out, f"hyb_{s['name']}_{''.join(ch if ch.isalnum() else '_' for ch in m)}.tum"), est[m]["P"], sc["t"] - sc["t"][0])

    moving = [n for n in rows if rows[n][methods[0]]["gt_len"] > 10]
    nm = lambda v: float(np.nanmean(np.array(v, float))) if np.isfinite(np.array(v, float)).any() else float("nan")
    keys = ["ate", "rpe_pct", "rot_deg100", "rmse_vx", "rmse_vy", "rmse_wz_dps"]
    md = ["# Hybrid Doppler + ICP vs the individual methods\n",
          f"{len(moving)} moving scenes of {len(rows)}. GT = nuScenes ego_pose. Hybrids are Doppler -> ICP cascades (see hybrid.py docstring).\n",
          "| method | ATE [m] | RPE [%] | rot [deg/100m] | RMSE vx | RMSE vy | RMSE wz [deg/s] |", "|---|---|---|---|---|---|---|"]
    for m in methods:
        md.append(f"| {m} | " + " | ".join(f"{nm([rows[n][m][k] for n in moving]):.3g}" for k in keys) + " |")
    md += ["", "## Per scene (ATE m / RPE %)\n", "| scene | GT len [m] | " + " | ".join(methods) + " |", "|---|---|" + "---|" * len(methods)]
    for n in rows:
        md.append(f"| {n} | {rows[n][methods[0]]['gt_len']:.0f} | " + " | ".join(f"{rows[n][m]['ate']:.2f} / {rows[n][m]['rpe_pct']:.1f}" for m in methods) + " |")
    text = "\n".join(md)
    open(os.path.join(a.out, "hybrid_comparison.md"), "w", encoding="utf-8").write(text)
    json.dump(rows, open(os.path.join(a.out, "hybrid_comparison.json"), "w"), indent=1)
    print("\n" + text)

    cols = dict(zip(methods, ["tab:green", "tab:purple", "tab:blue", "tab:orange"]))
    fig, ax = plt.subplots(2, 5, figsize=(22, 9))
    for axi, (n, (sc, est)) in zip(ax.ravel(), store.items()):
        axi.plot(sc["T_gt"][:, 0, 3], sc["T_gt"][:, 1, 3], "k-", lw=2, label="GT")
        for m in methods: axi.plot(est[m]["P"][:, 0, 3], est[m]["P"][:, 1, 3], cols[m], lw=1, label=m)
        axi.set_aspect("equal"); axi.set_title(n, fontsize=9)
    ax[0, 0].legend(fontsize=6); fig.tight_layout(); fig.savefig(os.path.join(a.out, "hybrid_trajectories.png"), dpi=110)


if __name__ == "__main__":
    main()
