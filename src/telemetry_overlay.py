"""Format Tier-1 solver output as a structured state for a driving VLM, and
Doppler colour-coding for camera overlays.

The prompt format is model-agnostic text/JSON. I have not verified Alpamayo 2's
actual input schema; adapt `to_state_dict` once you have its interface.
"""
from __future__ import annotations

import json
import numpy as np

from doppler_solver import SolveResult


def observability(res: SolveResult, cond_thresh: float = 1e3, weak_frac: float = 1e-2):
    """Gate + list of weakly observed sensor-frame axes (eigvecs of F)."""
    F = res.fim.F
    ev, V = np.linalg.eigh(F)
    weak = ev < weak_frac * ev[-1]
    dirs = [V[:, i].round(3).tolist() for i in range(3) if weak[i]]
    ok = (res.fim.rank == 3) and (res.fim.cond < cond_thresh)
    return {"observable": bool(ok), "cond": float(res.fim.cond),
            "rank": int(res.fim.rank), "weak_axes_sensor": dirs}


def to_state_dict(res: SolveResult, t: float, n_points: int,
                  v_body: np.ndarray | None = None, cond_thresh: float = 1e3) -> dict:
    v = res.v if v_body is None else v_body
    std = np.sqrt(np.clip(np.diag(res.cov), 0, None))
    return {
        "t": float(t),
        "ego_velocity_mps": {"vx": float(v[0]), "vy": float(v[1]), "vz": float(v[2])},
        "ego_speed_mps": float(np.linalg.norm(v)),
        "velocity_std_mps": std.round(4).tolist(),
        "observability": observability(res, cond_thresh),
        "radar": {"n_points": int(n_points),
                  "n_dynamic_or_multipath": int((~res.inlier_mask).sum()),
                  "dynamic_fraction": float((~res.inlier_mask).mean()),
                  "robust_sigma_mps": float(res.sigma_hat)},
        "solver": {"iters": int(res.iters), "converged": bool(res.converged)},
    }


def to_prompt(state: dict) -> str:
    o, r, v = state["observability"], state["radar"], state["ego_velocity_mps"]
    lines = [
        f"[Radar ego-motion @ t={state['t']:.2f}s]",
        f"Ego velocity (m/s): vx={v['vx']:.2f} vy={v['vy']:.2f} vz={v['vz']:.2f}"
        f" (speed {state['ego_speed_mps']:.2f}, 1-sigma {state['velocity_std_mps']})",
        f"Radar returns: {r['n_points']}, {100*r['dynamic_fraction']:.0f}% moving/multipath.",
    ]
    if o["observable"]:
        lines.append(f"Motion estimate reliable (cond={o['cond']:.0f}).")
    else:
        lines.append(f"WARNING: geometric degeneracy (cond={o['cond']:.2g}, rank={o['rank']}); "
                     f"weakly observed axes {o['weak_axes_sensor']}. Do not trust motion along these; "
                     f"rely on the kinematic prior and other sensors.")
    lines.append("Radar colours: warm = closing target, cool = receding.")
    return "\n".join(lines)


# ----------------------------------------------------------------- planar (vx, vy, wz) state
PLANAR_AXES = ("vx", "vy", "wz")


def observability_planar(res: SolveResult, cond_thresh: float = 1e3, weak_frac: float = 1e-2) -> dict:
    """Gate for the 3-DoF planar solve (state = vx, vy, wz). Weak directions are returned as
    unit vectors in STATE space with the dominant axis named, e.g. a single front radar gives a
    weak direction mostly along vy/wz (their columns are collinear). Note: the state mixes m/s and
    rad/s, so `cond` depends on those units; it is still the right quantity for a fixed convention."""
    ev, V = np.linalg.eigh(res.fim.F)
    weak = ev < weak_frac * ev[-1]
    dirs = [{"vector": V[:, i].round(3).tolist(), "dominant": PLANAR_AXES[int(np.argmax(np.abs(V[:, i])))]}
            for i in range(3) if weak[i]]
    ok = (res.fim.rank == 3) and (res.fim.cond < cond_thresh)
    return {"observable": bool(ok), "cond": float(res.fim.cond), "rank": int(res.fim.rank),
            "weak_axes_state": dirs}


def to_state_dict_planar(res: SolveResult, t: float, n_points: int, cond_thresh: float = 1e3) -> dict:
    """Planar ego-motion state for a downstream consumer. res.v = (vx, vy, wz) in the ego frame."""
    v = np.asarray(res.v, float)
    std = np.sqrt(np.clip(np.diag(res.cov), 0, None))
    return {
        "t": float(t),
        "ego_velocity_mps": {"vx": float(v[0]), "vy": float(v[1])},
        "longitudinal_speed_mps": float(v[0]),
        "lateral_speed_mps": float(v[1]),
        "ego_speed_mps": float(np.hypot(v[0], v[1])),
        "yaw_rate_rads": float(v[2]), "yaw_rate_dps": float(np.degrees(v[2])),
        "velocity_std_mps": std[:2].round(4).tolist(),
        "yaw_rate_std_dps": float(np.degrees(std[2])),
        "fim_condition_number": float(res.fim.cond),
        "observability": observability_planar(res, cond_thresh),
        "radar": {"n_points": int(n_points),
                  "n_dynamic_or_multipath": int((~res.inlier_mask).sum()),
                  "dynamic_fraction": float((~res.inlier_mask).mean()),
                  "robust_sigma_mps": float(res.sigma_hat)},
        "solver": {"iters": int(res.iters), "converged": bool(res.converged)},
    }


def to_prompt_planar(state: dict) -> str:
    o, r = state["observability"], state["radar"]
    lines = [
        f"[Radar ego-motion @ t={state['t']:.2f}s]",
        f"Longitudinal {state['longitudinal_speed_mps']:.2f} m/s, lateral {state['lateral_speed_mps']:.2f} m/s "
        f"(1-sigma {state['velocity_std_mps']}), yaw rate {state['yaw_rate_dps']:.2f} deg/s "
        f"(1-sigma {state['yaw_rate_std_dps']:.2f}).",
        f"Radar returns: {r['n_points']}, {100 * r['dynamic_fraction']:.0f}% moving/multipath.",
    ]
    if o["observable"]:
        lines.append(f"Motion estimate reliable (FIM cond={o['cond']:.0f}).")
    else:
        names = ", ".join(d["dominant"] for d in o["weak_axes_state"]) or "n/a"
        lines.append(f"WARNING: weakly observed (FIM cond={o['cond']:.2g}, rank={o['rank']}); least reliable: "
                     f"{names}. Rely on the kinematic prior and other sensors for these.")
    return "\n".join(lines)


def state_json(state: dict) -> str:
    return json.dumps(state, indent=2)


def doppler_colors(vr_static_compensated: np.ndarray, vmax: float = 5.0) -> np.ndarray:
    """RGB (N,3) in [0,1]: warm (red) for closing (v_r<0), cool (blue) for receding.

    Pass ego-compensated radial velocity (v_r + r_hat.v_ego) so static scenery is
    neutral and only truly moving targets are coloured. Uses the solver convention
    (closing => negative).
    """
    s = np.clip(-np.asarray(vr_static_compensated) / vmax, -1, 1)   # + = closing
    rgb = np.ones((len(s), 3))
    pos, neg = s > 0, s < 0
    rgb[pos, 1] = rgb[pos, 2] = 1 - s[pos]            # white -> red
    rgb[neg, 0] = rgb[neg, 1] = 1 + s[neg]            # white -> blue
    return rgb
