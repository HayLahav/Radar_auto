"""One call that turns a cached NVIDIA clip into a scene ready for the Doppler solver:
load -> per-point Doppler de-aliasing (K/amb span) -> ground-truth-free yaw self-calibration.

The self-calibration uses the thresholds fixed before its validation (min_gain 0.15, min_abs 0.3 deg); see eval/benchmark_results.md.
It is applied only when it passes them, otherwise `sc_cal` is the de-aliased scene itself. It helps the Doppler-only solver; the
hybrid (Doppler translation + ICP rotation) did not benefit, so feed the hybrid the translation from `sc`, not from `sc_cal`.
"""
from __future__ import annotations

import os, sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nvidia_loader import load_cached_clip, extrinsics_for_clip
from dealias import dealias_scene, NVIDIA_LOW_SPAN, NVIDIA_LOW_K
from self_calib import self_calibrate


def prepare_clip(clip_dir: str, dealias: bool = True, self_cal: bool = True, sc0: dict | None = None, **cal_kw):
    """Returns (sc, sc_cal, info).
    sc      scene after de-aliasing (or the raw scene if dealias=False), H untouched.
    sc_cal  same scene with the self-calibrated H (identical to sc if self_cal=False or the correction was not accepted).
    info    dict from `calibrate` (a_deg, applied, gain, ...) or None if self_cal=False.
    sc0     optional already-loaded raw scene, to avoid reading the clip twice."""
    sc0 = load_cached_clip(clip_dir) if sc0 is None else sc0
    sc = dealias_scene(sc0, NVIDIA_LOW_SPAN, span_k=NVIDIA_LOW_K) if dealias else sc0
    if not self_cal: return sc, sc, None
    clip_id = os.path.basename(os.path.normpath(clip_dir))
    ext = extrinsics_for_clip(pd.read_parquet(os.path.join(clip_dir, "extrinsics.parquet")), clip_id)
    sc_cal, info = self_calibrate(sc, ext, **cal_kw)
    if not info["applied"]: sc_cal = sc
    return sc, sc_cal, info
