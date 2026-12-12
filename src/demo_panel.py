"""Multi-panel demo: camera + Doppler-coloured radar | BEV occupancy | IRLS telemetry.

Run synthetic (no data):   python src/demo_panel.py --out demo.png
With real data call make_demo_figure(frame, image, K, T_cam_radar, out_path).
"""
from __future__ import annotations

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from doppler_solver import los_unit_vectors, solve_irls, nonholonomic_precision
from bev_grid import points_to_bev
from telemetry_overlay import doppler_colors, to_state_dict, to_prompt
from dataset_loader import RadarFrame


def project_points(xyz: np.ndarray, K: np.ndarray, T_cam_radar: np.ndarray):
    """Radar-frame points -> pixels. Returns (uv (M,2), keep mask (N,)) for z_cam>0."""
    pc = xyz @ T_cam_radar[:3, :3].T + T_cam_radar[:3, 3]
    keep = pc[:, 2] > 0.5
    uvw = pc[keep] @ K.T
    return uvw[:, :2] / uvw[:, 2:3], keep


def make_demo_figure(frame: RadarFrame, image: np.ndarray | None, K: np.ndarray,
                     T_cam_radar: np.ndarray, out_path: str,
                     sigma: float = 0.1, R_bs: np.ndarray | None = None):
    r_hat = los_unit_vectors(frame.xyz)
    res = solve_irls(r_hat, frame.vr, sigma=sigma, kernel="huber", lam=1.0,
                     prior_precision=nonholonomic_precision(R_bs, 0.1, 0.1))
    comp = frame.vr + r_hat @ res.v                   # ego-compensated radial velocity
    pts = frame.as_array()
    bev = points_to_bev(pts, mask=res.inlier_mask)
    state = to_state_dict(res, frame.t, len(frame.vr))

    fig, ax = plt.subplots(1, 3, figsize=(18, 6), gridspec_kw={"width_ratios": [1.4, 1, 0.9]})
    # Panel 1: camera + Doppler colours (warm = closing)
    if image is None:
        image = np.full((int(2 * K[1, 2]), int(2 * K[0, 2]), 3), 0.15)
    ax[0].imshow(image)
    uv, keep = project_points(frame.xyz, K, T_cam_radar)
    ax[0].scatter(uv[:, 0], uv[:, 1], c=doppler_colors(comp[keep]), s=14,
                  edgecolors="k", linewidths=0.2)
    ax[0].set_xlim(0, image.shape[1]); ax[0].set_ylim(image.shape[0], 0)
    ax[0].set_title("Camera + radar (warm=closing, cool=receding, ego-compensated)")
    ax[0].axis("off")
    # Panel 2: BEV occupancy (static inliers), dynamic points marked
    H, W = bev.shape[1:]
    ax[1].imshow(bev[0], origin="lower", extent=(-25.6, 25.6, 0, 51.2), cmap="gray_r")
    dyn = ~res.inlier_mask
    ax[1].scatter(frame.xyz[dyn, 1], frame.xyz[dyn, 0], c="r", s=10, label="dynamic/multipath")
    ax[1].set_xlabel("y [m]"); ax[1].set_ylabel("x [m] (forward)")
    ax[1].set_title("BEV occupancy (static inliers, 0.2 m)"); ax[1].legend(loc="upper right")
    # Panel 3: telemetry
    ax[2].axis("off")
    ax[2].text(0, 1, to_prompt(state), va="top", family="monospace", fontsize=9, wrap=True)
    ax[2].set_title("IRLS telemetry")
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)
    return state


def synthetic_frame(n=300, v=(8.0, 0.0, 0.0), sigma=0.05, seed=0) -> RadarFrame:
    rng = np.random.default_rng(seed)
    az = rng.uniform(-1.0, 1.0, n); r = rng.uniform(5, 45, n); el = rng.uniform(-0.05, 0.15, n)
    xyz = np.column_stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)])
    rh = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    vr = -rh @ np.array(v) + rng.normal(0, sigma, n)
    dyn = rng.random(n) < 0.15
    vr[dyn] += rng.uniform(-6, 6, dyn.sum())
    return RadarFrame(xyz, vr, rng.uniform(0, 30, n), t=0.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="demo.png")
    a = ap.parse_args()
    K = np.array([[700.0, 0, 480], [0, 700.0, 270], [0, 0, 1]])
    # camera: x right, y down, z forward;  radar: x forward, y left, z up
    T = np.eye(4); T[:3, :3] = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    make_demo_figure(synthetic_frame(), None, K, T, a.out)
    print("wrote", a.out)
