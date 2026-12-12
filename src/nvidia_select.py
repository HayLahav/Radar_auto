"""Choose NVIDIA clips for a held-out, winter-vs-control evaluation, and grab one camera frame per clip
so the weather can be labelled by eye (the dataset has no weather label).

Selection logic (pure pandas, tested): keep valid 'low'-config clips that have all 9 srr_0 radars and
egomotion, restricted to daylight hours; pick the few chunks with the most winter-month clips (a chunk costs
about 11 x 16 MB of zip index reads), then sample winter and non-winter clips inside those chunks.
Month is only a PROXY for snow/rain: the camera frames decide.
"""
from __future__ import annotations

import os, sys, tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nvidia_loader import BASE, SENSORS_LOW

WINTER = (12, 1, 2)


def _flat(df: pd.DataFrame) -> pd.DataFrame:
    return df.reset_index() if "clip_id" not in df.columns else df


def select_clips(ci, dc, fp, n_chunks: int = 4, winter_per_chunk: int = 5, control_per_chunk: int = 3,
                 hours=(8, 16), min_winter: int = 3, seed: int = 0, exclude=()) -> pd.DataFrame:
    """Returns a table (clip_id, chunk, month, country, hour_of_day, winter)."""
    ci, dc, fp = _flat(ci), _flat(dc), _flat(fp)
    need = ["egomotion"] + SENSORS_LOW
    ok_ids = fp.loc[fp[need].all(axis=1), "clip_id"]
    m = ci.merge(dc, on="clip_id")
    m = m[m.clip_is_valid.astype(bool) & (m.radar_config == "low") & m.clip_id.isin(ok_ids)]
    m = m[(m.hour_of_day >= hours[0]) & (m.hour_of_day <= hours[1]) & ~m.clip_id.isin(list(exclude))].copy()
    m["winter"] = m.month.isin(WINTER)
    cnt = m.groupby("chunk").winter.sum()
    chunks = cnt[cnt >= min_winter].sort_values(ascending=False, kind="stable").index[:n_chunks]
    rng = np.random.default_rng(seed); picks = []
    for c in chunks:
        sub = m[m.chunk == c]
        for flag, k in ((True, winter_per_chunk), (False, control_per_chunk)):
            g = sub[sub.winter == flag]
            if len(g): picks.append(g.sample(min(k, len(g)), random_state=int(rng.integers(1 << 30))))
    cols = ["clip_id", "chunk", "month", "country", "hour_of_day", "winter"]
    return pd.concat(picks)[cols].sort_values(["chunk", "winter"], ascending=[True, False]).reset_index(drop=True) if picks \
        else pd.DataFrame(columns=cols)


def camera_frame(headers: dict, chunk: int, clip_id: str, out_path: str, zips: dict | None = None,
                 cam: str = "camera_front_wide_120fov", t_sec: float = 6.0):
    """Decode one frame (about t_sec into the clip) from the clip's mp4 inside the camera chunk zip; save as JPEG.
    `zips` caches the opened remote zip per chunk. Returns the frame (BGR) or raises with a readable message."""
    import cv2
    from kradar_stream import open_zip
    zips = zips if zips is not None else {}
    if chunk not in zips:
        zips[chunk] = open_zip(f"{BASE}/camera/{cam}/{cam}.chunk_{chunk:04d}.zip", headers)
    z = zips[chunk]
    name = next((n for n in z.namelist() if clip_id in n and n.endswith(".mp4")), None)
    if name is None: raise FileNotFoundError(f"no mp4 for {clip_id} in camera chunk {chunk}")
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "v.mp4"); open(p, "wb").write(z.read(name))
        cap = cv2.VideoCapture(p); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t_sec * fps)); ok, fr = cap.read(); cap.release()
    if not ok: raise IOError(f"could not decode a frame from {name} (codec unsupported by this OpenCV?)")
    h, w = fr.shape[:2]; fr = cv2.resize(fr, (640, int(640 * h / w)))
    os.makedirs(os.path.dirname(out_path), exist_ok=True); cv2.imwrite(out_path, fr)
    return fr


def contact_sheet(frames: list, labels: list, cols: int = 4):
    """Tile BGR frames with a caption each; returns one BGR image."""
    import cv2
    h, w = frames[0].shape[:2]; rows = int(np.ceil(len(frames) / cols))
    sheet = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, (f, lab) in enumerate(zip(frames, labels)):
        f = f.copy(); cv2.rectangle(f, (0, 0), (w, 26), (0, 0, 0), -1)
        cv2.putText(f, lab, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        r, c = divmod(i, cols); sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = cv2.resize(f, (w, h))
    return sheet
