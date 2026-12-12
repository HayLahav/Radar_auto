"""Doppler ego-velocity estimation from 4D radar (OLS, robust IRLS, FIM).

Single-sensor model (spec 2.1):  y = H v + eps,  y_i = v_r,i,  H = -[r_hat_i]^T  (N x 3).
Residual:          e_i = y_i - H_i v = v_r,i + r_hat_i^T v.

Multi-radar planar model (this file, section "planar"): state xi = (v_x, v_y, w_z) in the
EGO frame. A radar mounted at lever arm l = (l_x, l_y) sees sensor velocity v + w x l, so
    v_r = -( r_x v_x + r_y v_y + (l_x r_y - l_y r_x) w_z ),   r = LOS unit vector in EGO frame.
Rotation is observable ONLY because radars sit away from the rotation centre (the brief's
"zero Doppler from rotation" holds for a sensor at the origin: then the w_z column is 0).

Notes on deviations from the brief (consistency fixes):
  * OLS: with y = H v the least-squares solution is v = (H^T H)^-1 H^T y (the brief's
    leading minus belongs to the R = -H form).
  * Prior: written as (lambda/2)(v-vp)^T P (v-vp) to match the 1/2 in the quadratic zone
    of the robust loss. Measurement weights include 1/sigma_i^2.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-12


# ----------------------------------------------------------------- geometry
def los_unit_vectors(xyz: np.ndarray) -> np.ndarray:
    """r_hat_i = p_i / ||p_i||  (N x 3). Points at the origin are rejected."""
    xyz = np.asarray(xyz, dtype=float)
    rng = np.linalg.norm(xyz, axis=1, keepdims=True)
    if np.any(rng < EPS):
        raise ValueError("zero-range point(s); filter before calling")
    return xyz / rng


def los_from_angles(azimuth: np.ndarray, elevation: np.ndarray) -> np.ndarray:
    """r_hat from azimuth theta and elevation phi (radians)."""
    ca, sa = np.cos(azimuth), np.sin(azimuth)
    ce, se = np.cos(elevation), np.sin(elevation)
    return np.stack([ce * ca, ce * sa, se], axis=1)


def build_H(r_hat: np.ndarray) -> np.ndarray:
    """H = -[r_hat_1 ... r_hat_N]^T."""
    return -np.asarray(r_hat, dtype=float)


# ---------------------------------------------------------------------- FIM
@dataclass
class FIMInfo:
    F: np.ndarray
    eigvals: np.ndarray  # ascending
    cond: float
    rank: int
    degenerate: bool


def fim_from_H(H: np.ndarray, sigma: float | np.ndarray = 1.0,
               weights: np.ndarray | None = None, cond_thresh: float = 1e3) -> FIMInfo:
    """F = H^T diag(w/sigma^2) H for any number of unknowns p (rank test against p)."""
    H = np.asarray(H, dtype=float)
    n, p = H.shape
    s = np.broadcast_to(np.asarray(sigma, dtype=float), (n,))
    w = 1.0 / s**2
    if weights is not None:
        w = w * weights
    F = (H * w[:, None]).T @ H
    ev = np.linalg.eigvalsh(F)
    tol = max(ev[-1], EPS) * 1e-9
    rank = int(np.sum(ev > tol))
    cond = float(ev[-1] / ev[0]) if ev[0] > tol else float("inf")
    return FIMInfo(F, ev, cond, rank, rank < p or cond > cond_thresh)


def fim(r_hat: np.ndarray, sigma: float | np.ndarray = 1.0,
        weights: np.ndarray | None = None, cond_thresh: float = 1e3) -> FIMInfo:
    """F = sum_i w_i / sigma_i^2 r_hat_i r_hat_i^T  (= H^T Sigma^-1 H)."""
    return fim_from_H(build_H(r_hat), sigma, weights, cond_thresh)


def crlb_cov(F: np.ndarray) -> np.ndarray:
    """Cramer-Rao bound F^-1 (pseudo-inverse if rank deficient)."""
    return np.linalg.pinv(F)


# ------------------------------------------------------------ robust kernels
def huber_weight(u: np.ndarray, k: float = 1.345) -> np.ndarray:
    a = np.abs(u)
    return np.where(a <= k, 1.0, k / np.maximum(a, EPS))


def cauchy_weight(u: np.ndarray, c: float = 2.385) -> np.ndarray:
    return 1.0 / (1.0 + (u / c) ** 2)


KERNELS = {"huber": huber_weight, "cauchy": cauchy_weight}


# ------------------------------------------------------ kinematic prior (3D)
def nonholonomic_precision(R_bs: np.ndarray | None = None,
                           sigma_y: float = 0.1, sigma_z: float = 0.1) -> np.ndarray:
    """Precision (Sigma_prior^-1) in the SENSOR frame for v_y^b=0, v_z^b=0.

    R_bs rotates sensor-frame vectors into the body frame (v_b = R_bs v_s).
    Forward speed v_x^b is unconstrained (zero precision).
    """
    R = np.eye(3) if R_bs is None else np.asarray(R_bs, dtype=float)
    P_b = np.diag([0.0, 1.0 / sigma_y**2, 1.0 / sigma_z**2])
    return R.T @ P_b @ R


# --------------------------------------------------------------------- OLS
def solve_ols_H(H: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Unweighted least squares for any H (lstsq: safe if rank deficient)."""
    return np.linalg.lstsq(np.asarray(H, float), np.asarray(y, float), rcond=None)[0]


def solve_ols(r_hat: np.ndarray, v_r: np.ndarray) -> np.ndarray:
    return solve_ols_H(build_H(r_hat), v_r)


# -------------------------------------------------------------------- IRLS
@dataclass
class SolveResult:
    v: np.ndarray
    weights: np.ndarray
    residuals: np.ndarray
    inlier_mask: np.ndarray          # True = static (kept)
    fim: FIMInfo
    iters: int
    converged: bool
    sigma_hat: float
    cov: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))


def solve_irls_H(H: np.ndarray, y: np.ndarray, sigma: float | np.ndarray = 0.1,
                 kernel: str = "huber", k: float | None = None,
                 lam: float = 0.0, prior_precision: np.ndarray | None = None,
                 v_prior: np.ndarray | None = None, gamma: float = 3.0,
                 max_iter: int = 50, tol: float = 1e-6,
                 v_init: np.ndarray | None = None) -> SolveResult:
    """IRLS for  sum rho(e_i/sigma_i) + (lam/2)(v-vp)^T P (v-vp), any H (n x p).

    v^{k+1} = (H^T W' H + lam P)^-1 (H^T W' y + lam P vp),  W' = diag(w_i/sigma_i^2)
    """
    H = np.asarray(H, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = H.shape
    s = np.broadcast_to(np.asarray(sigma, dtype=float), (n,)).copy()
    wfun = KERNELS[kernel]
    kw = {} if k is None else ({"k": k} if kernel == "huber" else {"c": k})
    P = np.zeros((p, p)) if prior_precision is None else np.asarray(prior_precision, float)
    vp = np.zeros(p) if v_prior is None else np.asarray(v_prior, float)
    A_prior, b_prior = lam * P, lam * (P @ vp)

    v = solve_ols_H(H, y) if v_init is None else np.asarray(v_init, float)
    if lam > 0 and v_init is None:  # well-posed init under degeneracy
        v = np.linalg.solve(H.T @ H / np.mean(s**2) + A_prior + 1e-12 * np.eye(p),
                            H.T @ y / np.mean(s**2) + b_prior)
    w = np.ones(n)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        e = y - H @ v
        w = wfun(e / s, **kw)
        Wp = w / s**2
        A = (H * Wp[:, None]).T @ H + A_prior
        b = (H * Wp[:, None]).T @ y + b_prior
        try:
            v_new = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            v_new = np.linalg.lstsq(A, b, rcond=None)[0]
        if np.linalg.norm(v_new - v) < tol * (1 + np.linalg.norm(v)):
            v, converged = v_new, True
            break
        v = v_new

    e = y - H @ v
    # robust scale (MAD) for outlier gating, floored by nominal sigma
    mad = 1.4826 * np.median(np.abs(e - np.median(e)))
    sigma_hat = float(max(mad, float(np.min(s))))
    inl = np.abs(e) <= gamma * sigma_hat
    info = fim_from_H(H, s, weights=w)
    return SolveResult(v, w, e, inl, info, it, converged, sigma_hat,
                       cov=np.linalg.pinv(info.F + A_prior))


def solve_irls(r_hat: np.ndarray, v_r: np.ndarray, **kw) -> SolveResult:
    """Single-sensor 3-DoF IRLS (v_x, v_y, v_z). Keyword args as solve_irls_H."""
    return solve_irls_H(build_H(r_hat), v_r, **kw)


def outlier_mask(r_hat, v_r, v_hat, sigma, gamma: float = 3.0) -> np.ndarray:
    """True where |v_r + r_hat^T v_hat| > gamma*sigma (dynamic / multipath)."""
    return np.abs(np.asarray(v_r) + np.asarray(r_hat) @ v_hat) > gamma * np.asarray(sigma)


# ------------------------------------------------------------------ planar
def planar_rows(r_hat_ego: np.ndarray, lever_xy: np.ndarray) -> np.ndarray:
    """Rows of H for state (v_x, v_y, w_z) in the ego frame.

    r_hat_ego: (N,3) LOS unit vectors ALREADY rotated into the ego frame.
    lever_xy:  (2,) or (N,2) radar position in the ego frame.
    """
    r = np.asarray(r_hat_ego, float)
    lev = np.broadcast_to(np.asarray(lever_xy, float), (len(r), 2))
    rx, ry = r[:, 0], r[:, 1]
    return -np.column_stack([rx, ry, lev[:, 0] * ry - lev[:, 1] * rx])


def planar_prior_precision(sigma_vy: float = 0.3, sigma_w: float | None = None) -> np.ndarray:
    """Non-holonomic prior in the ego frame: v_y ~ 0 (rear-axle origin).
    Optionally a weak zero-yaw-rate prior (sigma_w, rad/s); default none."""
    return np.diag([0.0, 1.0 / sigma_vy**2, 0.0 if sigma_w is None else 1.0 / sigma_w**2])
