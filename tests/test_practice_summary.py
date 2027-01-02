"""1 枚の練習まとめ（practice_summary.py）のテスト。"""

import json

import numpy as np
import pytest

from smash_speed.errors import AnalysisError
from smash_speed.practice_summary import (DRILL_STATS_FILE, DRILL_SUMMARY_FILE, SUMMARY_FILE, build_summary, choose_points,
                                          drill_points, half_court, shot_points, summary_for)
from smash_speed.rally_report import write_drill_report, write_report
from smash_speed.shots import RALLIES_FILE, SHOTS_FILE, Rally, Shot, write_rallies, write_shots


def _shot(i, kind="clear", side="h", depth=6.0, y=None, v=150.0):
    x = depth if side == "h" else -depth
    return Shot(t_hit_s=float(i), side=side, shot_type=kind, speed_kmh=v, hit_x_m=-x, hit_y_m=0.0, hit_z_m=2.0, land_x_m=x,
                land_y_m=(2.0 if i % 2 else -2.0) if y is None else y, rally_id=i // 4 + 1, index_in_rally=i % 4 + 1)


def _rallies(reasons, winner="o"):
    return [Rally(k + 1, 10.0 * k, 10.0 * k + 5, 4, winner_side=winner, end_reason=r) for k, r in enumerate(reasons)]


def _drill(share=0.2, n=30, change=None):
    return {"kind": "drive", "video": "x/a.mp4", "duration_s": 600, "n_hits": 300, "active_s": 240, "active_share": 0.4,
            "n_streaks": n, "streak_hits": {"median": 7.0, "max": 25, "share_10_plus": share},
            "tempo": {"median_s": 0.6, "mean_s": 0.61, "alternating": False, "iqr_s": 0.1, "cv": 0.2},
            "tempo_by_side": {"h": {"n": 0}, "o": {"n": 0}}, "trend": [], "change": change or {}}


def _kinds(points):
    return [(p["side"], p["kind"]) for p in points]


def test_errors_point_needs_enough_lost_rallies_and_a_majority():
    assert _kinds(shot_points([], _rallies(["net"] * 6 + ["out"] * 2 + ["in"] * 4))[0]) == [("h", "errors")]
    assert shot_points([], _rallies(["net"] * 5 + ["in"] * 7))[0] == []     # 半分に届かない
    assert shot_points([], _rallies(["net"] * 8))[0] == []                  # 少ない
    assert shot_points([], _rallies([""] * 20))[0] == []                    # 終わり方が分からない
    text = shot_points([], _rallies(["net"] * 6 + ["out"] * 2 + ["in"] * 4))[0][0]["text"]
    assert "12 回のうち 8 回（67%）" in text and "ネット（6 回）" in text


def test_short_clears_and_long_drops():
    short = [_shot(i, depth=4.0) for i in range(12)]
    assert ("h", "deep") in _kinds(shot_points(short, [])[0])
    assert shot_points([_shot(i, depth=6.0) for i in range(12)], [])[0] == []
    drops = [_shot(i, "drop", "o", depth=3.0) for i in range(12)]
    assert _kinds(shot_points(drops, [])[0]) == [("o", "short")]
    assert shot_points(short[:9], [])[0] == []


def test_practice_and_half_court_do_not_report_match_habits():
    shots = [_shot(i, "smash", depth=4.0, y=1.5) for i in range(40)]
    assert half_court(shots) and shot_points(shots, _rallies(["net"] * 20))[0] == []
    assert not half_court([_shot(i) for i in range(40)])
    wide = [_shot(i, "smash") for i in range(40)]
    assert shot_points(wide, _rallies(["net"] * 20), practice=True)[0] == []


def test_depth_is_judged_only_when_the_practice_aims_at_it():
    shots = [_shot(i, k, depth=4.0) for i in range(24) for k in ("clear", "drop")]
    assert _kinds(shot_points(shots, [], practice=True, kind="clear")[0]) == [("h", "deep")]
    assert shot_points(shots, [], practice=True, kind="smash")[0] == []
    assert len(shot_points(shots, [], practice=True, kind="other")[0]) == 2


def test_impossible_player_speed_is_left_out():
    p = {"side": "h", "player": 0, "distance_m": 400.0, "distance_per_min_m": 25.0, "rally_mean_distance_m": 4.0}
    m = {"players": {"h0": {**p, "max_speed_mps": 6.0}, "o0": {**p, "side": "o", "distance_m": 834.0, "max_speed_mps": 21.7}}}
    html = build_summary("a.mp4", [_shot(0)], [], movement=m)
    assert ">400<" in html and "834" not in html and "取り違え" in html


def test_speed_drop_is_a_point_and_a_rise_is_not():
    rng = np.random.default_rng(0)
    v = np.linspace(260, 180, 45) + rng.normal(0, 8, 45)
    down, better = shot_points([_shot(i, "smash", v=float(x)) for i, x in enumerate(v)], [], practice=True)
    assert _kinds(down) == [("h", "change")] and "下がりました" in down[0]["text"] and not better
    points, better = shot_points([_shot(i, "smash", v=float(x)) for i, x in enumerate(v[::-1])], [], practice=True)
    assert not points and "上がりました" in better[0]["text"]


def test_drill_points():
    assert [p["kind"] for p in drill_points(_drill(share=0.2))[0]] == ["streak"]
    assert drill_points(_drill(share=0.7)) == ([], []) and drill_points(_drill(share=0.0, n=5)) == ([], [])
    c = {"streak_hits": {"changed": True, "diff": -0.8, "first": 15.0, "last": 6.0},
         "tempo": {"changed": False, "diff": 0.1, "first": 0.6, "last": 0.7}}
    points, better = drill_points(_drill(share=0.7, change=c))
    assert "15 本から終わりのおよそ 6 本へ減りました" in points[0]["text"] and not better
    assert drill_points({"n_streaks": 0, "streak_hits": {"share_10_plus": None}}) == ([], [])   # 古い・空のまとめ


def test_choose_points_limits():
    p = [{"side": s, "kind": k, "head": "", "text": "", "watch": ""} for s in "ho"
         for k in ("contact", "contact", "placement", "errors", "deep")]
    assert _kinds(choose_points(p)) == [("h", "errors"), ("h", "deep"), ("o", "errors"), ("o", "deep")]
    assert len(choose_points([q for q in p if q["side"] == "h"])) == 3


def test_page_says_so_when_there_is_nothing_to_say():
    html = build_summary("a.mp4", [_shot(i) for i in range(4)], [])
    assert "見つかりませんでした" in html and "<ol" not in html
    assert "<script" not in html and "http" not in html and 'name="viewport"' in html and "@page" in html


def test_numbers_to_compare_next_time_when_there_is_no_point():
    assert "次の練習と比べる数字：続いた本数のまん中の値 7 本（10 本以上続いたのは 70%）" in build_summary("a.mp4", drill=_drill(share=0.7))
    assert "次の練習と比べる" not in build_summary("a.mp4", drill=_drill(share=0.2))


def test_names_are_escaped():
    assert "<b>x" not in build_summary("<b>x.mp4", [_shot(0)], [])


def test_reports_write_the_summary_next_to_them(tmp_path):
    shots = [_shot(i, depth=4.0) for i in range(12)]
    write_shots(tmp_path / SHOTS_FILE, shots)
    write_rallies(tmp_path / RALLIES_FILE, _rallies(["in"] * 3))
    (tmp_path / "shot_list.json").write_text(json.dumps({"video": "x/a.mp4"}), encoding="utf-8")
    assert f'href="{SUMMARY_FILE}"' in write_report(tmp_path).read_text(encoding="utf-8")
    assert "クリアとロブを奥まで飛ばす" in (tmp_path / SUMMARY_FILE).read_text(encoding="utf-8")
    d = tmp_path / "drill"
    d.mkdir()
    (d / DRILL_STATS_FILE).write_text(json.dumps(_drill()), encoding="utf-8")
    assert f'href="{DRILL_SUMMARY_FILE}"' in write_drill_report(d, _drill()).read_text(encoding="utf-8")
    assert "10 本続ける" in (d / DRILL_SUMMARY_FILE).read_text(encoding="utf-8")
    both = summary_for([tmp_path, d])
    assert "10 本続ける" in both and "打ったショット" in both


def test_reports_call_the_sides_as_seen_from_the_camera(tmp_path):
    """レポートと練習まとめは「h の側」ではなく、カメラから見た「手前の側・奥の側」（真横なら左・右）と書く。"""
    from smash_speed.camera import look_at
    from smash_speed.rally_stats import write_stats
    from smash_speed.side_names import rename, side_names

    assert side_names((-12.0, 0.5)) == {"h": "手前", "o": "奥"} and side_names((12.0, 0.5)) == {"h": "奥", "o": "手前"}
    assert side_names((0.5, -9.0)) == {"h": "左", "o": "右"} and side_names((0.5, 9.0)) == {"h": "右", "o": "左"}
    cam = look_at((-12.0, 0.5, 3.0), (0.0, 0.0, 1.0), 1000.0, 1280, 720)
    (tmp_path / "c.json").write_text(json.dumps({"camera": cam.to_dict()}), encoding="utf-8")
    write_shots(tmp_path / SHOTS_FILE, [_shot(i, side="ho"[i % 2]) for i in range(12)])
    write_rallies(tmp_path / RALLIES_FILE, _rallies(["net"] * 6 + ["out"] * 2 + ["in"] * 4))
    (tmp_path / "shot_list.json").write_text(json.dumps({"video": "a.mp4", "calib": str(tmp_path / "c.json")}), encoding="utf-8")
    write_stats(tmp_path)
    report = write_report(tmp_path).read_text(encoding="utf-8")
    summary = (tmp_path / SUMMARY_FILE).read_text(encoding="utf-8")
    for html in (report, summary):
        assert "手前の側" in html and "h の側" not in html and "o の側" not in html
    assert ">手前 本数<" in summary
    fig = (tmp_path / "landing.svg").read_text(encoding="utf-8")            # 図だけを開いたときも
    assert "手前の側・" in fig and "h の側" not in fig and "y−" not in fig and "y+" not in fig
    assert rename("h の側", None) == rename("h の側", tmp_path / "ない.json") == "h の側"      # 合わせが読めないときは、そのまま


def test_mixing_videos_or_empty_folder_is_refused(tmp_path):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / DRILL_STATS_FILE).write_text(json.dumps({**_drill(), "video": f"{name}.mp4"}), encoding="utf-8")
    with pytest.raises(AnalysisError, match="違う動画"):
        summary_for([tmp_path / "a", tmp_path / "b"])
    with pytest.raises(AnalysisError, match="ありません"):
        summary_for([tmp_path])
