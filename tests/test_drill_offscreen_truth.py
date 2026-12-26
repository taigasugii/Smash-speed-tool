"""N13b の増やした仮の正解と、比べ方（``agent/truth/compare_offscreen.py``）。"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

TRUTH = Path(__file__).resolve().parents[1] / "agent" / "truth"
spec = importlib.util.spec_from_file_location("compare_offscreen", TRUTH / "compare_offscreen.py")
co = importlib.util.module_from_spec(spec)
spec.loader.exec_module(co)
WINDOWS = json.loads((TRUTH / "drill_extra_windows.json").read_text(encoding="utf-8"))
OLD = json.loads((TRUTH / "drill_windows.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(WINDOWS))
def test_extra_truth_is_marked_provisional_and_inside_new_windows(name):
    d = pd.read_csv(TRUTH / f"{name}_extra_hits.csv")
    assert (d.labeled_by == "model").all()
    assert d.side.isin(["h", "o"]).all() and d.t_s.is_monotonic_increasing
    assert set(d.note.dropna()) <= {"つなぎ", "画面の外", "決められない", "画面の外・決められない"}
    assert all(any(a <= t <= b for a, b in WINDOWS[name]) for t in d.t_s)
    assert all(b <= c or a >= e for a, b in WINDOWS[name] for c, e in OLD[name])


def test_unsure_hits_are_counted_three_ways():
    truth = pd.DataFrame({"t_s": [1.0, 2.0, 3.0], "side": list("hoh"), "rally": np.nan,
                          "note": ["画面の外", "決められない", None]})
    got = [co.count(np.array([1.0, 2.0]), truth, [[0, 5]], m).tolist() for m in co.MODES]
    assert got == [[1, 0, 1], [2, 0, 1], [1, 1, 1]]


def test_spread_is_zero_when_nothing_changes():
    a = np.array([[5, 1, 1], [4, 0, 2], [6, 2, 0]])
    assert all(v == [0.0, 0.0] for v in co.spread(a, a, ["x", "x", "y"], n=50).values())
