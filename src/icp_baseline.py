"""Baseline 2 from the brief: scan-to-scan 2-D ICP on the fused 5-radar point cloud
(geometry only, Doppler ignored) vs. the Doppler IRLS solver.

Two ICP variants, both point-to-point with trimmed correspondences:
  "ICP"          initialised at identity for each frame pair
  "ICP + CV"     initialised with the previous frame's relative motion (constant velocity)
No Doppler is used (so moving targets are NOT filtered, as in the brief's "geometry only").

Usage (Colab):
  !python /content/Radar_ego/src/icp_baseline.py --root /content/nuscenes --out <results dir>
"""
from __future__ import annotations

import argparse, json, os, sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluation_runner import load_scene, run_scene, metrics, relative_to_first, wrap
from trajectory_builder import save_tum


def rot2(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def kabsch_2d(s, d):
    """Rigid (R, t) minimising ||R s + t - d||^2 over paired points."""
    cs, cd = s.mean(0), d.mean(0)
    U, _, Vt = np.linalg.svd((s - cs).T @ (d - cd))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1; R = Vt.T @ U.T
    return R, cd - R @ cs


def icp_2d(src, dst, init=(0.0, 0.0, 0.0), iters=30, max_dist=1.5, trim=0.8, min_pairs=8, tol=1e-5):
    """Estimate (theta, tx, ty) with dst ~= R(theta) src + t.  Returns (theta, tx, ty, n_pairs)."""
    th, tx, ty = init
    R, t = rot2(th), np.array([tx, ty])
    if len(src) < min_pairs or len(dst) < min_pairs: return th, tx, ty, 0
    tree = cKDTree(dst); n = 0
    for _ in range(iters):
        s = src @ R.T + t
        dist, idx = tree.query(s, distance_upper_bound=max_dist)
        ok = np.isfinite(dist)
        if ok.sum() < min_pairs: break
        cut = np.quantile(dist[ok], trim); ok &= dist <= cut
        n = int(ok.sum())
        if n < min_pairs: break
        dR, dt = kabsch_2d(s[ok], dst[idx[ok]])
        R, t = dR @ R, dR @ t + dt
        if np.linalg.norm(dt) < tol and abs(np.arctan2(dR[1, 0], dR[0, 0])) < tol: break
    return float(np.arctan2(R[1, 0], R[0, 0])), float(t[0]), float(t[1]), n


def icp_trajectory(pts_list, t, use_cv=False, matcher=None, **kw):
    """Integrate scan-to-scan matching (default ICP; `matcher(src, dst, init=..., **kw)` -> th, tx, ty, n
    for others, e.g. NDT). pts_list[k]: (N,2) ego-frame points. Returns (poses (K,4,4), xi (K,3))."""
    matcher = matcher or icp_2d
    K = len(pts_list)
    P = np.tile(np.eye(4), (K, 1, 1)); xi = np.zeros((K, 3)); prev = (0.0, 0.0, 0.0)
    for k in range(K - 1):
        # relation: p_k = R p_{k+1} + t  => (R, t) is the ego motion k -> k+1 in the frame at k
        th, tx, ty, n = matcher(pts_list[k + 1], pts_list[k], init=prev if use_cv else (0, 0, 0), **kw)
        if n == 0: th, tx, ty = prev if use_cv else (0.0, 0.0, 0.0)
        prev = (th, tx, ty)
        T = np.eye(4); T[:2, :2] = rot2(th); T[:2, 3] = [tx, ty]
        P[k + 1] = P[k] @ T
        dt = t[k + 1] - t[k]
        if dt > 0: xi[k] = [tx / dt, ty / dt, wrap(th) / dt]
    xi[-1] = xi[-2] if K > 1 else 0
    return P, xi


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

    names_show = ["OLS", "IRLS+prior"]
    rows, store = {}, {}
    for s in nusc.scene:
        print("scene", s["name"], flush=True)
        sc = load_scene(nusc, s, a.root, max_frames=a.max_frames)
        est = run_scene(sc, 1.0, a.sigma, a.sigma_vy)
        est = {m: est[m] for m in names_show}
        from ndt_baseline import ndt_trajectory
        for label, cv, fn in (("ICP", False, icp_trajectory), ("ICP + CV", True, icp_trajectory),
                              ("NDT", False, ndt_trajectory), ("NDT + CV", True, ndt_trajectory)):
            P, xi = fn(sc["pts"], sc["t"], use_cv=cv)
            est[label] = dict(xi=xi, P=relative_to_first(P), outlier_frac=float("nan"), kappa_median=float("nan"))
        rows[s["name"]] = metrics(sc, est); store[s["name"]] = (sc, est)
        for m in est: save_tum(os.path.join(a.out, f"base_{s['name']}_{m.replace(' ', '').replace('+', '_')}.tum"), est[m]["P"], sc["t"] - sc["t"][0])

    methods = ["OLS", "ICP", "ICP + CV", "NDT", "NDT + CV", "IRLS+prior"]
    moving = [n for n in rows if rows[n]["OLS"]["gt_len"] > 10]
    nm = lambda v: float(np.nanmean(np.array(v, float))) if np.isfinite(np.array(v, float)).any() else float("nan")
    keys = ["ate", "rpe_pct", "rot_deg100", "rmse_vx", "rmse_vy", "rmse_wz_dps"]
    md = ["# Baseline comparison: ICP (geometry only) vs Doppler\n",
          f"{len(moving)} moving scenes of {len(rows)}. GT = nuScenes ego_pose. ICP = scan-to-scan point-to-point 2-D ICP on the fused 5-radar cloud, no Doppler.\n",
          "| method | ATE [m] | RPE [%] | rot [deg/100m] | RMSE vx | RMSE vy | RMSE wz [deg/s] |", "|---|---|---|---|---|---|---|"]
    for m in methods:
        md.append(f"| {m} | " + " | ".join(f"{nm([rows[n][m][k] for n in moving]):.3g}" for k in keys) + " |")
    md += ["", "## Per scene (ATE m / RPE %)\n", "| scene | GT len [m] | " + " | ".join(methods) + " |", "|---|---|" + "---|" * len(methods)]
    for n in rows:
        md.append(f"| {n} | {rows[n]['OLS']['gt_len']:.0f} | " + " | ".join(f"{rows[n][m]['ate']:.2f} / {rows[n][m]['rpe_pct']:.1f}" for m in methods) + " |")
    text = "\n".join(md)
    open(os.path.join(a.out, "baseline_comparison.md"), "w", encoding="utf-8").write(text)
    json.dump(rows, open(os.path.join(a.out, "baseline_comparison.json"), "w"), indent=1)
    print("\n" + text)

    fig, ax = plt.subplots(2, 5, figsize=(22, 9)); cols = dict(zip(methods, ["tab:red", "tab:orange", "tab:purple", "tab:cyan", "tab:blue", "tab:green"]))
    for axi, (n, (sc, est)) in zip(ax.ravel(), store.items()):
        axi.plot(sc["T_gt"][:, 0, 3], sc["T_gt"][:, 1, 3], "k-", lw=2, label="GT")
        for m in methods: axi.plot(est[m]["P"][:, 0, 3], est[m]["P"][:, 1, 3], cols[m], lw=1, label=m)
        axi.set_aspect("equal"); axi.set_title(n, fontsize=9)
    ax[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(a.out, "baseline_trajectories.png"), dpi=110)


if __name__ == "__main__":
    main()
