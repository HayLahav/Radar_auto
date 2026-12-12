"""Doppler de-aliasing for radars whose radial velocity wraps at +-span/2.

Observed on NVIDIA PhysicalAI-AV 'low' radars at ego speeds around 18 m/s: the front and rear
radars show residuals clustered near +-29 m/s versus the true motion (their reported
`doppler_ambiguity` of 52-58 does not explain it, so the span is estimated from data, see
Radar_ego_nvidia_dealias.ipynb).

A measured value y is one of  y_true - span * k  for an integer k. Given a prediction
pred = H @ xi from the motion estimate, the unwrapped value is  y + span * round((pred - y) / span).
The estimate itself is made from the unwrapped values and iterated; the first frame is bootstrapped
by trying forward speeds and keeping the one with the most consistent points.
"""
from __future__ import annotations

import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluation_runner import estimate, SPECS


# Measured on NVIDIA 'low' (srr_0) radars, clip 038678de, from |residual| against the true motion:
# pooled median 29.61 m/s, IQR 29.2-31.0, n = 71k points, same on 7 of 9 radars. One clip only: re-check
# on more high-speed clips before trusting it as a universal constant.
NVIDIA_LOW_SPAN = 29.6
# Better: span = K / doppler_ambiguity. Measured on 20 clips (13k frame-radar samples, speed > 10 m/s):
# median(span x amb) = 1679, IQR 1674-1689, same on every radar. Use dealias_scene(sc, NVIDIA_LOW_SPAN, span_k=NVIDIA_LOW_K).
# K was fitted with the ground truth on clips that include the held-out ones, so the held-out gain is in-sample.
NVIDIA_LOW_K = 1679.0


def unwrap_to(y, pred, span):
    y = np.asarray(y, float)
    return y + span * np.round((np.asarray(pred, float) - y) / span)


def bootstrap_velocity(H, y, span, grid=None, tol=0.5):
    """Forward speed (vy = wz = 0) that makes the most points consistent after unwrapping."""
    grid = np.arange(-10.0, 40.5, 0.5) if grid is None else grid
    best, best_score = 0.0, -1.0
    for vx in grid:
        pred = H @ np.array([vx, 0.0, 0.0])
        score = float(np.mean(np.abs(unwrap_to(y, pred, span) - pred) < tol))
        if score > best_score + 1e-9 or (abs(score - best_score) <= 1e-9 and abs(vx) < abs(best)):
            best, best_score = float(vx), score
    return np.array([best, 0.0, 0.0])


def dealias_scene(sc: dict, span: float, sigma: float = 0.25, sigma_vy: float = 0.3,
                  min_pts: int = 6, passes: int = 2, span_per_amb: float | None = None,
                  span_k: float | None = None) -> dict:
    """Copy of the scene with y replaced by unwrapped Doppler (raw kept in 'y_raw').

    span: constant wrap span [m/s]. If the scene carries per-point `doppler_ambiguity` ('amb') the span
    can follow it (falling back to `span` where amb is missing):
      span_per_amb: span = span_per_amb * amb        (tested, NOT supported by the data)
      span_k:       span = span_k / amb              (measured on NVIDIA 'low' radars: span * amb ~ 1680)"""
    out = dict(sc); ys = []; xi_prev = None
    for k, (H, y, rid) in enumerate(zip(sc["H"], sc["y"], sc["rid"])):
        if len(y) < min_pts:
            ys.append(np.asarray(y, float)); continue
        sp = span
        if "amb" in sc and (span_per_amb is not None or span_k is not None):
            a = np.asarray(sc["amb"][k], float)
            if span_k is not None: sp = np.where(np.isfinite(a) & (a > 0), span_k / np.where(a > 0, a, 1.0), span)
            else: sp = np.where(np.isfinite(a), span_per_amb * a, span)
        xi = xi_prev if xi_prev is not None else bootstrap_velocity(H, y, sp)
        for _ in range(passes):
            xk, _ = estimate(H, unwrap_to(y, H @ xi, sp), rid, SPECS["IRLS+prior"], sigma, sigma_vy, min_pts)
            if xk is None: break
            xi = xk
        xi_prev = xi
        ys.append(unwrap_to(y, H @ xi, sp))
    out["y"], out["y_raw"] = ys, sc["y"]
    return out
