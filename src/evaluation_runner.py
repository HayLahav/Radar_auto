"""Tier-1 evaluation on nuScenes(-mini): multi-radar planar Doppler odometry.

State per frame: xi = (v_x, v_y, w_z) in the EGO frame, from all 5 radars jointly.
Methods compared: OLS (unweighted) | IRLS-Huber | IRLS-Huber + non-holonomic prior.
Ground truth = nuScenes ego_pose (lidar-map localisation; NOT RTK-GPS), planarised to
(x, y, yaw). Radar frames are the RADAR_FRONT sweeps (~13 Hz); the other four radars use
the nearest sweep within `max_dt` (time skew between radars is ignored).

Usage (Colab):
  !python /content/Radar_ego/src/evaluation_runner.py --root /content/nuscenes \
      --out /content/drive/MyDrive/Radar_ego_data/results [--max-frames 150]
"""
from __future__ import annotations

import argparse, json, os, sys

import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from doppler_solver import (planar_rows, planar_prior_precision, solve_ols_H, solve_irls_H)
from trajectory_builder import integrate, save_tum
from dataset_loader import _read_pcd

RADARS = ["RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT",
          "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT"]
# name: (radar indices or None=all, dof, robust, prior)
# Front-only with 3 DoF REQUIRES the prior: a radar on the x-axis (l_y=0) has a w_z column
# equal to l_x times its v_y column, so v_y and w_z are confounded without it.
SPECS = {
    "OLS":              (None, 3, False, False),
    "IRLS":             (None, 3, True, False),
    "IRLS+prior":       (None, 3, True, True),
    "IRLS front+prior": ([0], 3, True, True),
    "IRLS all, wz=0":   (None, 2, True, False),
    "IRLS front, wz=0": ([0], 2, True, False),
}
METHODS = list(SPECS)


# ============================================================ pure geometry/metrics
def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def yaw_of(R):
    return np.arctan2(R[..., 1, 0], R[..., 0, 0])


def planar_pose(T: np.ndarray) -> np.ndarray:
    """Keep x, y, yaw of a 4x4 pose (drop z, roll, pitch)."""
    yaw = yaw_of(T[:3, :3]); c, s = np.cos(yaw), np.sin(yaw)
    out = np.eye(4); out[:2, :2] = [[c, -s], [s, c]]; out[:2, 3] = T[:2, 3]
    return out


def relative_to_first(P: np.ndarray) -> np.ndarray:
    inv0 = np.linalg.inv(P[0])
    return np.einsum("ij,kjl->kil", inv0, P)


def gt_twists(P: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Per-frame GT (v_x, v_y, w_z) in the ego frame by central differences (one-sided at ends)."""
    K = len(P); xi = np.zeros((K, 3))
    yaw = yaw_of(P[:, :3, :3])
    for k in range(K):
        a, b = max(k - 1, 0), min(k + 1, K - 1)
        dt = t[b] - t[a]
        if dt <= 0: continue
        v_g = (P[b, :2, 3] - P[a, :2, 3]) / dt
        c, s = np.cos(yaw[k]), np.sin(yaw[k])
        xi[k, 0] = c * v_g[0] + s * v_g[1]
        xi[k, 1] = -s * v_g[0] + c * v_g[1]
        xi[k, 2] = wrap(yaw[b] - yaw[a]) / dt
    return xi


def poses_from_twists(xi: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Integrate per-frame twists (trapezoid between consecutive frames) -> (K,4,4) poses."""
    K = len(xi)
    mid = 0.5 * (xi[:-1] + xi[1:])
    v = np.column_stack([mid[:, 0], mid[:, 1], np.zeros(K - 1)])
    w = np.column_stack([np.zeros((K - 1, 2)), mid[:, 2]])
    return integrate(v, t, omegas=w)


def ate_xy(est: np.ndarray, gt: np.ndarray) -> float:
    """sqrt(mean ||trans(T_gt^-1 T_est)||^2) = RMS position error (rotation preserves norm)."""
    d = est[:, :2, 3] - gt[:, :2, 3]
    return float(np.sqrt(np.mean(np.sum(d**2, axis=1))))


def rpe_segments(est: np.ndarray, gt: np.ndarray, lengths=(10, 25, 50, 100), step: int = 3) -> dict:
    """KITTI-style: for each length L, mean translational error (%) and rotational error
    (deg/100 m) over segments whose GT path length is L. Missing lengths are omitted."""
    dist = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(gt[:, :2, 3], axis=0), axis=1))]
    out = {}
    for L in lengths:
        te, re = [], []
        for i in range(0, len(gt), step):
            j = int(np.searchsorted(dist, dist[i] + L))
            if j >= len(gt): break
            E = np.linalg.inv(np.linalg.inv(gt[i]) @ gt[j]) @ (np.linalg.inv(est[i]) @ est[j])
            te.append(np.linalg.norm(E[:3, 3]) / L * 100.0)
            re.append(np.degrees(Rot.from_matrix(E[:3, :3]).magnitude()) / L * 100.0)
        if te: out[L] = (float(np.mean(te)), float(np.mean(re)))
    return out


def sign_test(Hs, ys, xi_gt, speed_min: float = 2.0, tol: float = 0.5) -> dict:
    """Does y match +H xi_gt or -H xi_gt? (fraction of points within `tol` m/s)."""
    plus = minus = n = 0
    for H, y, xi in zip(Hs, ys, xi_gt):
        if np.hypot(xi[0], xi[1]) < speed_min: continue
        pred = H @ xi
        plus += int((np.abs(y - pred) < tol).sum()); minus += int((np.abs(y + pred) < tol).sum()); n += len(y)
    fp, fm = plus / max(n, 1), minus / max(n, 1)
    return dict(frac_plus=fp, frac_minus=fm, n_points=n, sign=1.0 if fp >= fm else -1.0)


# ================================================================ nuScenes access
def load_scene(nusc, scene, root, max_dt=0.05, max_frames=None):
    """Return dict(t, H list, y list, T_gt (K,4,4) planar, n_radars list)."""
    from pyquaternion import Quaternion
    first = nusc.get("sample", scene["first_sample_token"])
    chains, calib = {}, {}
    for ch in RADARS:
        tok, lst = first["data"][ch], []
        while tok:
            sd = nusc.get("sample_data", tok); lst.append(sd); tok = sd["next"]
        chains[ch] = (np.array([s["timestamp"] for s in lst]) * 1e-6, lst)
        cs = nusc.get("calibrated_sensor", lst[0]["calibrated_sensor_token"])
        calib[ch] = (Quaternion(cs["rotation"]).rotation_matrix, np.array(cs["translation"])[:2])
    t_ref, ref = chains["RADAR_FRONT"]
    if max_frames: ref = ref[:max_frames]
    Hs, ys, Ps, ts, nrad, rids, ptsl = [], [], [], [], [], [], []
    for i, sd_ref in enumerate(ref):
        rows, yy, rr, pp, used = [], [], [], [], 0
        for ch in RADARS:
            tt, lst = chains[ch]
            j = int(np.argmin(np.abs(tt - t_ref[i])))
            if abs(tt[j] - t_ref[i]) > max_dt: continue
            d = _read_pcd(os.path.join(root, lst[j]["filename"]))
            x, y, z = (d[c].astype(float) for c in "xyz")
            r = np.hypot(x, y)
            vr = (d["vx"] * x + d["vy"] * y) / np.maximum(r, 1e-6)
            ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & np.isfinite(vr) \
                & (d["invalid_state"] == 0) & (r > 1.0)
            if ok.sum() == 0: continue
            p = np.stack([x, y, z], 1)[ok]
            rh = p / np.linalg.norm(p, axis=1, keepdims=True)
            R, lev = calib[ch]
            rows.append(planar_rows(rh @ R.T, lev)); yy.append(vr[ok]); used += 1
            rr.append(np.full(int(ok.sum()), RADARS.index(ch)))
            pp.append((p @ R.T)[:, :2] + lev)          # point xy in the EGO frame (for ICP baseline)
        ep = nusc.get("ego_pose", sd_ref["ego_pose_token"])
        T = np.eye(4); T[:3, :3] = Quaternion(ep["rotation"]).rotation_matrix; T[:3, 3] = ep["translation"]
        Hs.append(np.vstack(rows) if rows else np.zeros((0, 3)))
        ys.append(np.concatenate(yy) if yy else np.zeros(0))
        rids.append(np.concatenate(rr) if rr else np.zeros(0, int))
        ptsl.append(np.vstack(pp) if pp else np.zeros((0, 2)))
        Ps.append(planar_pose(T)); ts.append(t_ref[i]); nrad.append(used)
    P = relative_to_first(np.array(Ps)); t = np.array(ts)
    return dict(name=scene["name"], t=t, H=Hs, y=ys, rid=rids, pts=ptsl, T_gt=P, n_radars=nrad, xi_gt=gt_twists(P, t))


# ================================================================== estimation
def estimate(H, y, rid, spec, sigma, sigma_vy, min_pts=6, sigma_w=None, kernel="huber"):
    """Return (xi (3,), SolveResult|None); (None, None) if too few points for this spec."""
    radars, dof, robust, prior = spec
    if radars is not None:
        sel = np.isin(rid, radars); H, y = H[sel], y[sel]
    if len(y) < min_pts: return None, None
    H = H[:, :dof]
    res = None
    if not robust:
        v = solve_ols_H(H, y)
    else:
        kw = dict(sigma=sigma, kernel=kernel)
        if prior: kw.update(lam=1.0, prior_precision=planar_prior_precision(sigma_vy, sigma_w)[:dof, :dof])
        res = solve_irls_H(H, y, **kw); v = res.v
    xi = np.zeros(3); xi[:dof] = v
    return xi, res


def run_scene(sc, sign, sigma, sigma_vy, min_pts=6, kernel="huber"):
    out = {}
    for m in METHODS:
        xi = np.zeros((len(sc["t"]), 3)); out_frac = []; kappa = []
        for k, (H, y) in enumerate(zip(sc["H"], sc["y"])):
            xk, res = estimate(H, sign * y, sc["rid"][k], SPECS[m], sigma, sigma_vy, min_pts, kernel=kernel)
            if xk is None:                             # too sparse: hold previous estimate
                xi[k] = xi[k - 1] if k else 0; continue
            xi[k] = xk
            if res is not None:
                out_frac.append(1.0 - res.inlier_mask.mean()); kappa.append(res.fim.cond)
        P = relative_to_first(poses_from_twists(xi, sc["t"]))
        out[m] = dict(xi=xi, P=P, outlier_frac=float(np.mean(out_frac)) if out_frac else float("nan"),
                      kappa_median=float(np.median(kappa)) if kappa else float("nan"))
    return out


def metrics(sc, est):
    g = sc["T_gt"]; moving = np.hypot(sc["xi_gt"][:, 0], sc["xi_gt"][:, 1]) > 0.5
    row = {}
    for m, e in est.items():
        err = e["xi"] - sc["xi_gt"]
        sel = moving if moving.any() else np.ones(len(moving), bool)
        rpe = rpe_segments(e["P"], g)
        row[m] = dict(
            ate=ate_xy(e["P"], g),
            final_err=float(np.linalg.norm(e["P"][-1, :2, 3] - g[-1, :2, 3])),
            gt_len=float(np.sum(np.linalg.norm(np.diff(g[:, :2, 3], axis=0), axis=1))),
            rpe_pct=float(np.nanmean([v[0] for v in rpe.values()])) if rpe else float("nan"),
            rot_deg100=float(np.nanmean([v[1] for v in rpe.values()])) if rpe else float("nan"),
            rmse_vx=float(np.sqrt(np.mean(err[sel, 0] ** 2))),
            rmse_vy=float(np.sqrt(np.mean(err[sel, 1] ** 2))),
            rmse_wz_dps=float(np.degrees(np.sqrt(np.mean(err[sel, 2] ** 2)))),
            rpe_by_len={str(L): v[0] for L, v in rpe.items()},
            outlier_frac=e["outlier_frac"], kappa_median=e["kappa_median"])
    return row


# ======================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", default=".")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--sigma", type=float, default=0.25, help="nominal Doppler sigma (m/s), not tuned")
    ap.add_argument("--sigma-vy", type=float, default=0.3)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--sign", type=float, default=0, help="+1/-1 to force; 0 = auto-detect")
    a = ap.parse_args()
    from nuscenes.nuscenes import NuScenes
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    nusc = NuScenes(version=a.version, dataroot=a.root, verbose=False)
    os.makedirs(a.out, exist_ok=True)

    scenes = []
    for s in nusc.scene:
        print("loading", s["name"], flush=True); scenes.append(load_scene(nusc, s, a.root, max_frames=a.max_frames))

    st = sign_test([h for sc in scenes for h in sc["H"]], [y for sc in scenes for y in sc["y"]],
                   [x for sc in scenes for x in sc["xi_gt"]])
    print(f"\n== SIGN CHECK ==\n  within 0.5 m/s of +H*xi_gt: {100*st['frac_plus']:.1f}%  |  of -H*xi_gt: {100*st['frac_minus']:.1f}%"
          f"  ({st['n_points']} points)")
    sign = a.sign or st["sign"]
    print(f"  using sign = {sign:+.0f}", "(AUTO)" if not a.sign else "(forced)")
    if max(st["frac_plus"], st["frac_minus"]) < 0.3:
        print("  WARNING: neither sign matches well (<30%); results below are not trustworthy.")

    rows, fig_data = {}, {}
    for sc in scenes:
        est = run_scene(sc, sign, a.sigma, a.sigma_vy)
        rows[sc["name"]] = metrics(sc, est); fig_data[sc["name"]] = (sc, est)
        key = lambda m: "".join(c if c.isalnum() else "_" for c in m)
        np.savez(os.path.join(a.out, f"xi_{sc['name']}.npz"), t=sc["t"], gt=sc["xi_gt"],
                 **{key(m): est[m]["xi"] for m in METHODS})
        for m in METHODS:
            save_tum(os.path.join(a.out, f"traj_{sc['name']}_{m.replace('+','_')}.tum"), est[m]["P"], sc["t"] - sc["t"][0])
        save_tum(os.path.join(a.out, f"traj_{sc['name']}_GT.tum"), sc["T_gt"], sc["t"] - sc["t"][0])

    keys = ["ate", "final_err", "rpe_pct", "rot_deg100", "rmse_vx", "rmse_vy", "rmse_wz_dps", "outlier_frac", "kappa_median"]
    md = ["# Tier 1 results: nuScenes-mini, 5-radar planar Doppler odometry\n",
          f"sign={sign:+.0f}, sigma={a.sigma} m/s, sigma_vy={a.sigma_vy} m/s. GT = nuScenes ego_pose (lidar localisation, planarised).",
          "Velocity RMSEs use frames with GT speed > 0.5 m/s. RPE averaged over 10/25/50/100 m segments where available.",
          f"max_frames={a.max_frames} (None = full scenes). Ablations: 'front' = RADAR_FRONT only; 'wz=0' = 2-DoF (no yaw rate).\n",
          "## Mean over scenes\n", "| method | ATE [m] | final err [m] | RPE [%] | rot [deg/100m] | RMSE vx | RMSE vy | RMSE wz [deg/s] | outlier frac | median kappa |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    def nm(vals):
        a = np.array(vals, float)
        return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")
    for m in METHODS:
        v = {k: nm([rows[n][m][k] for n in rows]) for k in keys}
        md.append(f"| {m} | " + " | ".join(f"{v[k]:.3g}" for k in keys) + " |")
    moving = [n for n in rows if rows[n]["OLS"]["gt_len"] > 10]
    md += ["", f"## Mean over MOVING scenes only (GT path > 10 m; {len(moving)} of {len(rows)} scenes)\n",
           "| method | ATE [m] | final err [m] | RPE [%] | rot [deg/100m] | RMSE vx | RMSE vy | RMSE wz [deg/s] |",
           "|---|---|---|---|---|---|---|---|"]
    for m in METHODS:
        v = {k: nm([rows[n][m][k] for n in moving]) for k in keys[:7]}
        md.append(f"| {m} | " + " | ".join(f"{v[k]:.3g}" for k in keys[:7]) + " |")
    lens = ["10", "25", "50", "100"]
    md += ["", "## Relative translation error [%] by segment length (moving scenes; blank = no scene long enough)\n",
           "| method | " + " | ".join(f"{L} m" for L in lens) + " |", "|---|" + "---|" * len(lens)]
    for m in METHODS:
        md.append(f"| {m} | " + " | ".join(
            (lambda x: "" if not np.isfinite(x) else f"{x:.2f}")(nm([rows[n][m]["rpe_by_len"].get(L, np.nan) for n in moving]))
            for L in lens) + " |")
    md += ["", "## Per scene (ATE m / RPE % / wz RMSE deg/s)\n", "| scene | GT length [m] | " + " | ".join(METHODS) + " |", "|---|---|" + "---|" * len(METHODS)]
    for n in rows:
        md.append(f"| {n} | {rows[n]['OLS']['gt_len']:.0f} | " + " | ".join(
            f"{rows[n][m]['ate']:.2f} / {rows[n][m]['rpe_pct']:.1f} / {rows[n][m]['rmse_wz_dps']:.2f}" for m in METHODS) + " |")
    with open(os.path.join(a.out, "tier1_results.md"), "w", encoding="utf-8") as f: f.write("\n".join(md))
    with open(os.path.join(a.out, "tier1_results.json"), "w") as f: json.dump(rows, f, indent=2)
    print("\n" + "\n".join(md))

    fig, ax = plt.subplots(2, 5, figsize=(22, 9))
    for axi, (n, (sc, est)) in zip(ax.ravel(), fig_data.items()):
        axi.plot(sc["T_gt"][:, 0, 3], sc["T_gt"][:, 1, 3], "k-", lw=2, label="GT")
        for m, c in zip(METHODS, ["tab:red", "tab:blue", "tab:green", "tab:orange", "tab:purple", "tab:brown"]):
            axi.plot(est[m]["P"][:, 0, 3], est[m]["P"][:, 1, 3], c, lw=1, label=m)
        axi.set_aspect("equal"); axi.set_title(n, fontsize=9)
    ax[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(a.out, "tier1_trajectories.png"), dpi=110)
    print(f"\nsaved results to {a.out}")


if __name__ == "__main__":
    main()
