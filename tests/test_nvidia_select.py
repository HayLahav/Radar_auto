import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

from nvidia_select import select_clips, WINTER
from nvidia_loader import SENSORS_LOW


def make_tables(n=400, seed=0):
    rng = np.random.default_rng(seed)
    ids = [f"clip{i:04d}" for i in range(n)]
    ci = pd.DataFrame(dict(clip_id=ids, clip_is_valid=True, chunk=np.repeat(np.arange(n // 40), 40))).set_index("clip_id")
    dc = pd.DataFrame(dict(clip_id=ids, country="Germany", month=rng.integers(1, 13, n), hour_of_day=rng.integers(0, 24, n),
                           platform_class="hyperion_8", radar_config=np.where(np.arange(n) % 5 == 0, "med", "low"))).set_index("clip_id")
    fp = pd.DataFrame({"clip_id": ids, "egomotion": True, **{s: True for s in SENSORS_LOW}}).set_index("clip_id")
    fp.loc[ids[7], "egomotion"] = False
    return ci, dc, fp


def test_selection_respects_filters_and_balances_groups():
    ci, dc, fp = make_tables()
    sel = select_clips(ci, dc, fp, n_chunks=3, winter_per_chunk=4, control_per_chunk=2, min_winter=2)
    assert 0 < sel.chunk.nunique() <= 3 and len(sel) <= 3 * 6
    assert sel.hour_of_day.between(8, 16).all() and sel.month.isin(range(1, 13)).all()
    assert (sel.winter == sel.month.isin(WINTER)).all()
    d = dc.reset_index().set_index("clip_id")
    assert (d.loc[sel.clip_id, "radar_config"] == "low").all() and "clip0007" not in set(sel.clip_id)
    assert sel.groupby("chunk").winter.sum().min() >= 1 and (~sel.winter).any()


def test_selection_is_deterministic_and_respects_exclude():
    ci, dc, fp = make_tables()
    a = select_clips(ci, dc, fp, seed=3); b = select_clips(ci, dc, fp, seed=3)
    assert a.equals(b)
    c = select_clips(ci, dc, fp, seed=3, exclude=list(a.clip_id[:2]))
    assert not set(a.clip_id[:2]) & set(c.clip_id)


def test_empty_when_no_chunk_has_enough_winter_clips():
    ci, dc, fp = make_tables()
    assert len(select_clips(ci, dc, fp, min_winter=10_000)) == 0
