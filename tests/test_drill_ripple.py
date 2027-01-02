"""離れた打球の変わり方を測る道具（agent/checks/drill_ripple.py）の数え方。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "agent" / "checks" / "drill_ripple.py"
spec = importlib.util.spec_from_file_location("drill_ripple", PATH)
ripple = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ripple)


def test_only_far_changes_are_counted():
    before = [(1.0, "h"), (2.0, "o"), (10.0, "h"), (11.0, "o"), (12.0, "h")]
    # 近くの 2.0 が消え、遠くの 11.0 は側が変わり、12.0 が消えて 13.0 が増えた。10.0 は 0.05 秒動いただけ
    after = [(1.0, "h"), (10.05, "h"), (11.0, "h"), (13.0, "h")]
    assert ripple.far_changes(before, after, 1.0) == (2, 1)
    assert ripple.far_changes(before, before, 1.0) == (0, 0)


def test_one_hit_is_not_paired_twice():
    assert ripple.pair_hits([(1.0, "h"), (1.05, "o")], [(1.02, "h")], 0.1) == [(0, 0)]


def test_scene_without_a_shifted_click_keeps_the_same_hits(monkeypatch):
    monkeypatch.setattr(ripple, "SHIFTS_S", (0.0,))
    monkeypatch.setattr(ripple, "CLICKS", 1)
    r = ripple.measure(("drive", "corner", 0))
    assert r["shifts"] == 1 and r["seen"] > 0
    assert r["shifts_changed"] == r["presence"] == r["side"] == 0
    assert r["matched"] >= 0.8 * r["n_true"]
