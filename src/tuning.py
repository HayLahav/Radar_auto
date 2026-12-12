"""Leave-one-scene-out tuning of the Tier-1 solver (IRLS + prior, 5 radars, 3 DoF).

Tunes: Doppler sigma, a weak zero-yaw-rate prior sigma_w (rad/s, None = off), and a causal
EMA smoothing factor alpha on the per-frame twist (alpha=1 = no smoothing).
Selection score = ATE / GT path length * 100  (scale-free, penalises heading drift).
Each scene is evaluated with the config chosen on the OTHER moving scenes, so the reported
held-out number is not tuned on its own scene. With ~8 moving scenes this is still noisy.

Usage (Colab):
  !python /content/Radar_ego/src/tuning.py --root /content/nuscenes --out <results dir>
"""
from __future__ import annotations

import argparse, itertools, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluation_runner import (load_scene, estimate, SPECS, poses_from_twists, metrics)

SIGMAS = [0.1, 0.15, 0.25, 0.4, 0.6]
SIGMA_WS = [None, 0.5, 0.2, 0.1]          # rad/s (0.1 rad/s = 5.7 deg/s)
ALPHAS = [1.0, 0.5, 0.3]
DEFAULT = (0.25, None, 1.0)


def ema(xi: np.ndarray, alpha: float) -> np.ndarray:
    """Causal exponential smoothing along axis 0 (alpha=1 returns xi unchanged)."""
    if alpha >= 1.0: return xi.copy()
    out = xi.copy()
    for k in range(1, len(xi)):
        out[k] = alpha * xi[k] + (1 - alpha) * out[k - 1]
    return out


def raw_xi(sc, sigma, sigma_w, sigma_vy=0.3):
    xi = np.zeros((len(sc["t"]), 3))
    for k, (H, y) in enumerate(zip(sc["H"], sc["y"])):
        xk, _ = estimate(H, y, sc["rid"][k], SPECS["IRLS+prior"], sigma, sigma_vy, 6, sigma_w)
        xi[k] = xk if xk is not None else (xi[k - 1] if k else 0)
    return xi


def score(sc, xi):
    P = poses_from_twists(xi, sc["t"])
    m = metrics(sc, {"cfg": dict(xi=xi, P=P, outlier_frac=float("nan"), kappa_median=float("nan"))})["cfg"]
    return dict(score=m["ate"] / max(m["gt_len"], 1e-9) * 100.0, ate=m["ate"], rpe=m["rpe_pct"],
                rot=m["rot_deg100"], wz=m["rmse_wz_dps"])


def cfg_str(c):
    return f"sigma={c[0]}, sigma_w={'off' if c[1] is None else c[1]}, alpha={c[2]}"


def loso(table, scenes, cfgs):
    """table[cfg][scene] -> score dict. Returns per-held-out results."""
    out = {}
    for held in scenes:
        rest = [s for s in scenes if s != held]
        best = min(cfgs, key=lambda c: np.mean([table[c][s]["score"] for s in rest]))
        out[held] = dict(chosen=best, tuned=table[best][held], default=table[DEFAULT][held])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", default=".")
    ap.add_argument("--version", default="v1.0-mini"); ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args()
    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(version=a.version, dataroot=a.root, verbose=False)
    os.makedirs(a.out, exist_ok=True)

    scs = []
    for s in nusc.scene:
        print("loading", s["name"], flush=True)
        sc = load_scene(nusc, s, a.root, max_frames=a.max_frames)
        L = float(np.sum(np.linalg.norm(np.diff(sc["T_gt"][:, :2, 3], axis=0), axis=1)))
        if L > 10: sc["gt_len"] = L; scs.append(sc)
    names = [sc["name"] for sc in scs]
    print(f"{len(scs)} moving scenes: {names}")

    cfgs = list(itertools.product(SIGMAS, SIGMA_WS, ALPHAS))
    table = {c: {} for c in cfgs}
    for sigma, sw in itertools.product(SIGMAS, SIGMA_WS):
        print(f"sigma={sigma} sigma_w={sw}", flush=True)
        for sc in scs:
            xi_raw = raw_xi(sc, sigma, sw)
            for al in ALPHAS:
                table[(sigma, sw, al)][sc["name"]] = score(sc, ema(xi_raw, al))

    mean_score = {c: float(np.mean([table[c][n]["score"] for n in names])) for c in cfgs}
    ranked = sorted(cfgs, key=lambda c: mean_score[c])
    res = loso(table, names, cfgs)

    md = ["# Tier-1 tuning: leave-one-scene-out\n",
          f"{len(names)} moving scenes. Score = ATE / path length * 100 (%). Default = {cfg_str(DEFAULT)}.\n",
          "## Top 10 configs (in-sample mean score; optimistic)\n", "| rank | config | mean score [%] | mean RPE [%] | mean wz RMSE [deg/s] |", "|---|---|---|---|---|"]
    for i, c in enumerate(ranked[:10], 1):
        md.append(f"| {i} | {cfg_str(c)} | {mean_score[c]:.2f} | {np.mean([table[c][n]['rpe'] for n in names]):.2f} | "
                  f"{np.mean([table[c][n]['wz'] for n in names]):.2f} |")
    md.append(f"\nDefault config: mean score {mean_score[DEFAULT]:.2f} % (rank {ranked.index(DEFAULT) + 1} of {len(cfgs)}).\n")
    md += ["## Held-out comparison (config chosen on the other scenes)\n",
           "| scene | chosen config | tuned score | default score | tuned RPE | default RPE | tuned wz | default wz |", "|---|---|---|---|---|---|---|---|"]
    for n in names:
        r = res[n]
        md.append(f"| {n} | {cfg_str(r['chosen'])} | {r['tuned']['score']:.2f} | {r['default']['score']:.2f} | "
                  f"{r['tuned']['rpe']:.2f} | {r['default']['rpe']:.2f} | {r['tuned']['wz']:.2f} | {r['default']['wz']:.2f} |")
    mt = np.mean([res[n]["tuned"]["score"] for n in names]); md_ = np.mean([res[n]["default"]["score"] for n in names])
    wins = sum(res[n]["tuned"]["score"] < res[n]["default"]["score"] for n in names)
    md.append(f"\n**Held-out mean score: tuned {mt:.2f} % vs default {md_:.2f} %; tuned better on {wins} of {len(names)} scenes.**")
    md.append("Only trust a gain if it holds on most held-out scenes and the chosen configs are stable across folds.")
    text = "\n".join(md)
    with open(os.path.join(a.out, "tuning_results.md"), "w", encoding="utf-8") as f: f.write(text)
    with open(os.path.join(a.out, "tuning_results.json"), "w") as f:
        json.dump({cfg_str(c): {n: table[c][n] for n in names} for c in cfgs}, f, indent=1)
    print("\n" + text)


if __name__ == "__main__":
    main()
