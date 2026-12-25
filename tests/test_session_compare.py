"""前回の同じ練習との比べ（session_compare.py）。"""

import json

import numpy as np

from smash_speed.practice_summary import summary_for
from smash_speed.session_change import streak_rows
from smash_speed.session_compare import compare_streaks, compare_with_previous, compare_words


def _rows(rng, n=40, tempo=0.8, hits=6.0):
    return [{"t": 10.0 * i, "n": max(1, int(round(hits * np.exp(rng.normal(0, 0.5))))),
             "tempo": tempo * float(np.exp(rng.normal(0, 0.08)))} for i in range(n)]


def _write(root, name, at, rows, kind="drive", detector="tracknet", video=None):
    d = root / name
    d.mkdir(parents=True)
    (d / "drill_detect.json").write_text(json.dumps(
        {"video": video or f"{name}.mov", "recorded_at": at, "detector": detector}), encoding="utf-8")
    n = [r["n"] for r in rows]
    (d / "drill_stats.json").write_text(json.dumps(
        {"video": video or f"{name}.mov", "kind": kind, "n_hits": sum(n), "n_streaks": len(n), "active_s": 300.0,
         "streak_hits": {"median": float(np.median(n)), "max": max(n), "share_10_plus": 0.2},
         "tempo": {"median_s": 0.8, "mean_s": 0.8}, "trend": [], "change": {}, "streaks": rows}), encoding="utf-8")
    return d


def test_same_practice_is_rarely_called_different():
    rng = np.random.default_rng(1)
    c = [compare_streaks(_rows(rng), _rows(rng)) for _ in range(200)]
    assert np.mean([x["tempo"]["changed"] or x["n"]["changed"] for x in c]) < 0.03


def test_clear_differences_are_found_with_the_right_direction():
    rng = np.random.default_rng(2)
    c = compare_streaks(_rows(rng), _rows(rng, tempo=0.65, hits=14))
    assert c["tempo"]["changed"] and c["tempo"]["ratio"] < 1 and c["n"]["changed"] and c["n"]["ratio"] > 1
    w = "".join(compare_words(c))
    assert "テンポが速くなった" in w and "増えた" in w
    w = "".join(compare_words(compare_streaks(_rows(rng), _rows(rng))))
    assert w.count("はっきりした差はない") == 2 and "見分けられない" in w


def test_differences_a_camera_move_can_make_are_not_called_changes():
    rng = np.random.default_rng(3)
    c = compare_streaks(_rows(rng, 2000), _rows(rng, 2000, tempo=0.8 * 1.07, hits=6.0 * 1.1))
    assert c["tempo"]["lo"] > 0 and not c["tempo"]["changed"] and not c["n"]["changed"]


def test_too_few_streaks_and_identical_values():
    rng = np.random.default_rng(4)
    assert compare_streaks(_rows(rng, 5), _rows(rng)) == {"tempo": None, "n": None}
    same = [{"t": i, "n": 4, "tempo": 0.8} for i in range(10)]
    c = compare_streaks(same, same)
    assert not c["tempo"]["changed"] and not c["n"]["changed"]


def test_streak_rows_follow_time_and_need_enough_intervals():
    import pandas as pd

    iv = pd.DataFrame({"t": [0.0, 1.0, 2.0, 10.0], "dt": [1.0, 1.2, 0.8, 2.0]})
    r = streak_rows(iv, [10.0, 0.0], [2, 4])
    assert [x["n"] for x in r] == [4, 2] and abs(r[0]["tempo"] - 1.0) < 1e-9 and r[1]["tempo"] is None
    assert streak_rows(iv, [], []) == []


def test_previous_session_is_the_latest_earlier_one_of_the_same_kind(tmp_path):
    rng = np.random.default_rng(5)
    slow = _rows(rng, tempo=1.0)
    _write(tmp_path, "old", "2026-01-01T10:00:00Z", _rows(rng))
    _write(tmp_path, "prev", "2026-02-01T10:00:00Z", slow)
    _write(tmp_path, "short", "2026-02-10T10:00:00Z", _rows(rng, 3))                 # 短すぎるので飛ばす
    _write(tmp_path, "other_kind", "2026-02-11T10:00:00Z", _rows(rng), kind="smash")
    _write(tmp_path, "other_way", "2026-02-12T10:00:00Z", _rows(rng), detector="baseline")
    _write(tmp_path, "no_time", None, _rows(rng))
    _write(tmp_path, "later", "2026-04-01T10:00:00Z", _rows(rng))
    now = _write(tmp_path, "now", "2026-03-01T10:00:00Z", _rows(rng))
    _write(tmp_path, "again", "2026-02-20T10:00:00Z", _rows(rng), video="now.mov")   # 同じ動画をもう一度解析したもの
    p = compare_with_previous(now)
    assert p["video"] == "prev.mov" and p["tempo"]["changed"] and p["tempo"]["ratio"] < 1
    assert compare_with_previous(tmp_path / "old") is None
    f = tmp_path / "now" / "drill_detect.json"
    info = json.loads(f.read_text(encoding="utf-8"))
    page = summary_for([now])
    assert "前回の同じ練習（2026-02-01）とくらべて" in page and "テンポが速くなった" in page
    f.write_text(json.dumps({**info, "hits_version": 2}), encoding="utf-8")          # 打球の数え方が違う版どうしは比べない
    assert compare_with_previous(now) is None


def test_no_section_without_a_previous_session(tmp_path):
    now = _write(tmp_path, "now", "2026-03-01T10:00:00Z", _rows(np.random.default_rng(6)))
    assert compare_with_previous(now) is None and "前回の同じ練習" not in summary_for([now])
