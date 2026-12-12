"""Diagnostics for the systematic heading drift of the Tier-1 solver.

1. Leave-one-radar-out (and single-radar) ablation: which radar helps/hurts?
2. Signed error analysis of the default estimator (IRLS+prior, all radars):
   est = a * gt + b  for v_x, v_y, w_z  (a != 1 -> scale error, b != 0 -> constant offset),
   plus signed/RMS yaw-rate error by speed bin and per scene.

Usage (Colab):
  !python /content/Radar_ego/src/diagnostics.py --root /content/nuscenes --out <results dir>
"""
from __future__ import annotations

import argparse, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluation_runner import load_scene, estimate, RADARS
from tuning import score

SPEC_ALL = (None, 3, True, True)
SPEED_EDGES = [0.5, 2.0, 5.0, 10.0, 100.0]


def fit_scale_offset(est: np.ndarray, gt: np.ndarray):
    """Least-squares est = a*gt + b. Returns (a, b)."""
    A = np.column_stack([gt, np.ones(len(gt))])
    a, b = np.linalg.lstsq(A, est, rcond=None)[0]
    return float(a), float(b)


def binned_error(err: np.ndarray, speed: np.ndarray, edges=SPEED_EDGES):
    """List of (lo, hi, n, mean_signed, rmse) per speed bin."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (speed >= lo) & (speed < hi)
        if m.sum() == 0: out.append((lo, hi, 0, float("nan"), float("nan"))); continue
        out.append((lo, hi, int(m.sum()), float(err[m].mean()), float(np.sqrt(np.mean(err[m] ** 2)))))
    return out


def xi_for_spec(sc, spec, sigma=0.25, sigma_vy=0.3):
    xi = np.zeros((len(sc["t"]), 3))
    for k, (H, y) in enumerate(zip(sc["H"], sc["y"])):
        xk, _ = estimate(H, y, sc["rid"][k], spec, sigma, sigma_vy)
        xi[k] = xk if xk is not None else (xi[k - 1] if k else 0)
    return xi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", default=".")
    ap.add_argument("--version", default="v1.0-mini"); ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args()
    from nuscenes.nuscenes import NuScenes
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    nusc = NuScenes(version=a.version, dataroot=a.root, verbose=False)
    os.makedirs(a.out, exist_ok=True)

    scs = []
    for s in nusc.scene:
        print("loading", s["name"], flush=True)
        sc = load_scene(nusc, s, a.root, max_frames=a.max_frames)
        L = float(np.sum(np.linalg.norm(np.diff(sc["T_gt"][:, :2, 3], axis=0), axis=1)))
        if L > 10: scs.append(sc)
    names = [sc["name"] for sc in scs]

    # ------------------------------------------------ 1. radar ablation
    configs = {"all 5 radars": SPEC_ALL}
    for j, ch in enumerate(RADARS):
        configs[f"drop {ch[6:]}"] = ([i for i in range(5) if i != j], 3, True, True)
    for j, ch in enumerate(RADARS):
        configs[f"only {ch[6:]}"] = ([j], 3, True, True)
    abl = {}
    for name, spec in configs.items():
        print("ablation:", name, flush=True)
        abl[name] = {sc["name"]: score(sc, xi_for_spec(sc, spec)) for sc in scs}

    # ------------------------------------------------ 2. signed errors
    est = {sc["name"]: xi_for_spec(sc, SPEC_ALL) for sc in scs}
    E, G, S, SC = [], [], [], []
    for sc in scs:
        sp = np.hypot(sc["xi_gt"][:, 0], sc["xi_gt"][:, 1]); m = sp > 0.5
        E.append(est[sc["name"]][m]); G.append(sc["xi_gt"][m]); S.append(sp[m]); SC += [sc["name"]] * int(m.sum())
    E, G, S, SC = np.vstack(E), np.vstack(G), np.concatenate(S), np.array(SC)
    fits = {lab: fit_scale_offset(E[:, i], G[:, i]) for i, lab in enumerate(["vx", "vy", "wz"])}
    err_wz = np.degrees(E[:, 2] - G[:, 2])
    bins = binned_error(err_wz, S)
    per_scene = {n: dict(mean_wz_err=float(err_wz[SC == n].mean()), rmse_wz=float(np.sqrt(np.mean(err_wz[SC == n] ** 2))),
                         frac_same_sign=float(np.mean(np.sign(E[SC == n, 2]) == np.sign(G[SC == n, 2]))))
                 for n in names}

    md = ["# Tier-1 diagnostics\n", f"{len(names)} moving scenes, frames with GT speed > 0.5 m/s. Default estimator: IRLS + prior, sigma 0.25.\n",
          "## 1. Radar ablation (mean over moving scenes)\n",
          "| config | score ATE/len [%] | RPE [%] | rot [deg/100m] | wz RMSE [deg/s] |", "|---|---|---|---|---|"]
    for name in configs:
        r = abl[name]
        md.append(f"| {name} | " + " | ".join(f"{np.mean([r[n][k] for n in names]):.2f}" for k in ("score", "rpe", "rot", "wz")) + " |")
    md += ["", "## 2. est = a * gt + b (pooled over moving frames)\n", "| quantity | scale a | offset b |", "|---|---|---|"]
    for lab, (sa, sb) in fits.items():
        unit = " rad/s" if lab == "wz" else " m/s"
        md.append(f"| {lab} | {sa:.3f} | {sb:+.4f}{unit} |")
    md += ["", "## 3. Yaw-rate error by speed (deg/s)\n", "| speed [m/s] | frames | mean signed error | RMSE |", "|---|---|---|---|"]
    for lo, hi, n, ms, rm in bins:
        md.append(f"| {lo:g}-{hi:g} | {n} | {ms:+.2f} | {rm:.2f} |")
    md += ["", "## 4. Per scene yaw-rate error\n", "| scene | mean signed [deg/s] | RMSE [deg/s] |", "|---|---|---|"]
    for n, v in per_scene.items():
        md.append(f"| {n} | {v['mean_wz_err']:+.2f} | {v['rmse_wz']:.2f} |")
    text = "\n".join(md)
    with open(os.path.join(a.out, "diagnostics_results.md"), "w", encoding="utf-8") as f: f.write(text)
    with open(os.path.join(a.out, "diagnostics_results.json"), "w") as f:
        json.dump(dict(ablation=abl, fits=fits, bins=bins, per_scene=per_scene), f, indent=1)
    print("\n" + text)

    fig, ax = plt.subplots(2, 2, figsize=(14, 11))
    ax[0, 0].scatter(np.degrees(G[:, 2]), np.degrees(E[:, 2]), s=4, alpha=.3)
    lim = np.degrees(np.abs(G[:, 2]).max()); ax[0, 0].plot([-lim, lim], [-lim, lim], 'k--')
    ax[0, 0].set_xlabel('GT yaw rate [deg/s]'); ax[0, 0].set_ylabel('estimated [deg/s]')
    ax[0, 0].set_title(f"yaw rate: est = {fits['wz'][0]:.2f} * gt {fits['wz'][1] * 57.3:+.2f} deg/s")
    ax[0, 1].scatter(S, err_wz, s=4, alpha=.3); ax[0, 1].axhline(0, color='k')
    ax[0, 1].set_xlabel('speed [m/s]'); ax[0, 1].set_ylabel('yaw-rate error [deg/s]'); ax[0, 1].set_title('yaw-rate error vs speed')
    ax[1, 0].scatter(G[:, 0], E[:, 0], s=4, alpha=.3); l2 = G[:, 0].max(); ax[1, 0].plot([0, l2], [0, l2], 'k--')
    ax[1, 0].set_xlabel('GT v_x [m/s]'); ax[1, 0].set_ylabel('estimated v_x'); ax[1, 0].set_title(f"v_x: est = {fits['vx'][0]:.3f} * gt {fits['vx'][1]:+.3f}")
    labs = list(configs); sc_vals = [np.mean([abl[l][n]['score'] for n in names]) for l in labs]
    ax[1, 1].barh(labs[::-1], sc_vals[::-1], color=['tab:green' if l == 'all 5 radars' else 'tab:blue' for l in labs[::-1]])
    ax[1, 1].set_xlabel('mean ATE / path length [%]'); ax[1, 1].set_title('radar ablation')
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "diagnostics.png"), dpi=110)


if __name__ == "__main__":
    main()
