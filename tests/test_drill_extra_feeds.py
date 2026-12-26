"""N15 の球出しの仮の正解（``agent/truth/drill_extra_feeds.csv``）と、打ち合いの形にする ``compare_feeds.extra_streaks``。"""

import importlib.util
from pathlib import Path

import pandas as pd

from smash_speed.drill import truth_streaks

TRUTH = Path(__file__).resolve().parents[1] / "agent" / "truth"
spec = importlib.util.spec_from_file_location("compare_feeds", TRUTH / "compare_feeds.py")
cf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cf)


def _streaks(mode):
    return sum(len(truth_streaks(d, w)) for d, ws in cf.extra_streaks(mode).values() for w in ws)


def test_feed_labels_are_marked_provisional_and_point_at_hits():
    f = pd.read_csv(TRUTH / "drill_extra_feeds.csv")
    assert (f.labeled_by == "model").all() and set(f.verdict) == {"とぎれ", "続き", cf.UNSURE}
    for name, g in f.groupby("video"):
        t = set(pd.read_csv(TRUTH / f"{name}_extra_hits.csv").t_s.round(2))
        assert set(g.t_prev.round(2)) | set(g.t_next.round(2)) <= t


def test_unsure_feeds_are_handled_three_ways():
    n = int((pd.read_csv(TRUTH / "drill_extra_feeds.csv").verdict == cf.UNSURE).sum())
    skipped, split, joined = (_streaks(m) for m in cf.MODES)
    assert split == joined + n and skipped < joined
