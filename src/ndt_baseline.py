"""Geometry-only baseline: scan-to-scan 2-D Normal Distributions Transform (NDT).

The reference scan is binned into square cells (two grids offset by half a cell, so a point is
never far from a cell centre). Each cell with >= `min_pts` points becomes a Gaussian N(mu, Sigma).
The source scan is moved by (theta, tx, ty) to maximise the robustified sum of Mahalanobis scores,
by Gauss-Newton with analytic Jacobians. Same interface and frame convention as `icp_2d`:
    dst ~= R(theta) src + t        ->  returns (theta, tx, ty, n_matched)
so `icp_trajectory(..., matcher=ndt_2d)` integrates it.  Doppler is not used.
"""
from __future__ import annotations

import numpy as np

from icp_baseline import icp_trajectory, rot2

_OFF = 1 << 20          # makes cell indices positive for the integer key
_M = 1 << 22


def _keys(p, cell, shift):
    ij = np.floor(p / cell + shift).astype(np.int64) + _OFF
    return ij[:, 0] * _M + ij[:, 1]


class NDTMap:
    def __init__(self, pts, cell=2.0, min_pts=4, reg=0.05):
        self.cell = cell
        self.grids = []                                     # per grid: (sorted keys, mu, info)
        for shift in (0.0, 0.5):
            k = _keys(pts, cell, shift)
            order = np.argsort(k); k = k[order]; p = pts[order]
            uk, start, cnt = np.unique(k, return_index=True, return_counts=True)
            keep = cnt >= min_pts
            mus, infos, kept = [], [], []
            for u, s, c in zip(uk[keep], start[keep], cnt[keep]):
                q = p[s:s + c]
                mu = q.mean(0); d = q - mu
                C = d.T @ d / max(c - 1, 1)
                w, V = np.linalg.eigh(C)
                w = np.maximum(w, reg * max(w[-1], 1e-6))   # keep the cell Gaussian from collapsing to a line
                w = np.maximum(w, 0.05 ** 2)                # and never tighter than 5 cm
                infos.append((V / w) @ V.T); mus.append(mu); kept.append(u)
            self.grids.append((np.array(kept, dtype=np.int64), np.array(mus).reshape(-1, 2),
                               np.array(infos).reshape(-1, 2, 2)))
        self.shifts = (0.0, 0.5)

    def lookup(self, q):
        """For each point q (N,2): list of (point idx, mu, info) over both grids."""
        out_i, out_mu, out_info = [], [], []
        for (keys, mu, info), shift in zip(self.grids, self.shifts):
            if len(keys) == 0: continue
            k = _keys(q, self.cell, shift)
            pos = np.searchsorted(keys, k); pos = np.clip(pos, 0, len(keys) - 1)
            hit = keys[pos] == k
            out_i.append(np.flatnonzero(hit)); out_mu.append(mu[pos[hit]]); out_info.append(info[pos[hit]])
        if not out_i: return np.zeros(0, int), np.zeros((0, 2)), np.zeros((0, 2, 2))
        return np.concatenate(out_i), np.concatenate(out_mu), np.concatenate(out_info)


def ndt_2d(src, dst, init=(0.0, 0.0, 0.0), iters=30, cell=2.0, min_pts=4, min_pairs=8,
           d2_scale=9.0, lm=1e-3, tol=1e-5, max_step=(0.5, 0.5, 0.2)):
    """Estimate (theta, tx, ty) with dst ~= R(theta) src + t.  Returns (theta, tx, ty, n_matched)."""
    th, tx, ty = init
    if len(src) < min_pairs or len(dst) < min_pairs: return th, tx, ty, 0
    nm = NDTMap(dst, cell, min_pts)
    n = 0
    for _ in range(iters):
        R = rot2(th); rp = src @ R.T; q = rp + np.array([tx, ty])
        i, mu, info = nm.lookup(q)
        if len(i) < min_pairs: n = len(i); break
        n = len(i)
        r = q[i] - mu                                              # (m,2)
        Ir = np.einsum("mab,mb->ma", info, r)
        d2 = np.einsum("ma,ma->m", r, Ir)
        w = 1.0 / (1.0 + d2 / d2_scale) ** 2                       # Cauchy-like: tolerant to non-overlap and movers
        J = np.zeros((len(i), 2, 3)); J[:, 0, 0] = 1; J[:, 1, 1] = 1
        J[:, 0, 2] = -rp[i, 1]; J[:, 1, 2] = rp[i, 0]
        IJ = np.einsum("mab,mbc->mac", info, J)
        H = np.einsum("m,mac,mad->cd", w, J, IJ)
        g = np.einsum("m,mac,ma->c", w, J, Ir)
        step = -np.linalg.solve(H + lm * np.eye(3) * max(np.trace(H), 1e-9) / 3, g)
        step = np.clip(step, -np.array(max_step), np.array(max_step))
        tx, ty, th = tx + step[0], ty + step[1], th + step[2]
        if np.linalg.norm(step[:2]) < tol and abs(step[2]) < tol: break
    return float(th), float(tx), float(ty), int(n)


def ndt_trajectory(pts_list, t, use_cv=False, **kw):
    """Scan-to-scan NDT dead reckoning; same outputs as `icp_trajectory`."""
    return icp_trajectory(pts_list, t, use_cv=use_cv, matcher=ndt_2d, **kw)
