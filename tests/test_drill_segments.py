"""基礎打ちの続いた打ち合いの区切り（drill.py の G4）のテスト。"""

import json

import numpy as np
import pandas as pd
import pytest

from smash_speed.config import load_config
from smash_speed.drill import (DETECT_INFO_FILE, END_IN_VIEW, END_OUT_OF_VIEW, HITS_FILE, SEGMENT_COLUMNS,
                               SEGMENTS_FILE, hits_table, match_breaks, match_segments, segments_for_dir,
                               split_streaks, synthetic_segments_benchmark)
from smash_speed.hits import Hit
from smash_speed.shot_list import DETECTIONS_FILE
from smash_speed.synth_drill import DrillOptions

CFG = load_config()
W, H, FPS = 1920, 1080, 30.0


def _det(t_end: float, visible: list[tuple[float, float]]) -> pd.DataFrame:
    """``visible`` の区間だけシャトルが見える検出（画面の中ほどを回る点）。"""
    t = np.arange(int(t_end * FPS)) / FPS
    vis = np.zeros(len(t), bool)
    for a, b in visible:
        vis |= (t >= a) & (t <= b)
    x = np.where(vis, 900.0 - 100 * np.cos(t), np.nan)
    y = np.where(vis, 800.0 - 100 * np.sin(t), np.nan)
    return pd.DataFrame({"frame": np.arange(len(t)), "timestamp": t, "x_px": x, "y_px": y, "visible": vis.astype(int),
                         "confidence": 1.0, "track_id": 0})


def _hits(times, sides=None):
    sides = sides or ["ho"[k % 2] for k in range(len(times))]
    return [Hit(float(t), side=s) for t, s in zip(times, sides)]


def test_long_gap_and_invisible_pause_split():
    # 0.6 秒ごとに 8 本 → 6 秒の空き（シャトルは見えない）→ 6 本
    a = 1.0 + 0.6 * np.arange(8)
    b = a[-1] + 6.0 + 0.6 * np.arange(6)
    det = _det(b[-1] + 2, [(a[0], a[-1] + 0.5), (b[0], b[-1] + 0.5)])
    seg = split_streaks(_hits(np.r_[a, b]), det, W, H)
    assert list(seg.columns) == SEGMENT_COLUMNS
    assert seg.n_hits.tolist() == [8, 6] and seg.reason.tolist() == ["gap", ""]
    assert seg.n_h.tolist() == [4, 3] and seg.n_o.tolist() == [4, 3]


def test_short_gap_with_shuttle_flying_does_not_split():
    # 1 本見落として 1.2 秒空いても、シャトルが見えていれば同じ打ち合い
    t = np.r_[1.0 + 0.6 * np.arange(5), 4.4 + 0.6 * np.arange(5)]
    det = _det(t[-1] + 1, [(0.9, t[-1] + 0.5)])
    seg = split_streaks(_hits(t), det, W, H)
    assert len(seg) == 1 and seg.n_hits.iloc[0] == 10


def test_same_side_twice_after_a_pause_splits():
    # 落ちた球を同じ人がすぐ出し直す（2.5 秒。シャトルは見えている）：同じ人が続けて打てば区切る
    t = [1.0, 1.6, 2.2, 4.7, 5.3, 5.9]
    sides = ["h", "o", "h", "h", "o", "h"]
    det = _det(7.0, [(0.9, 6.5)])
    seg = split_streaks(_hits(t, sides), det, W, H)
    assert seg.n_hits.tolist() == [3, 3] and seg.reason.iloc[0] == "same_side"


def test_end_kind_in_view_and_out_of_view():
    t = 1.0 + 0.6 * np.arange(4)
    det = _det(5.0, [(0.9, t[-1] + 0.8)])
    in_view = split_streaks(_hits(t), det, W, H)
    last = det.index[det.visible > 0][-1]
    det.loc[last, ["x_px", "y_px"]] = (5.0, 400.0)   # 最後の点が画面の左の端
    out = split_streaks(_hits(t), det, W, H)
    assert in_view.end.iloc[0] == END_IN_VIEW and out.end.iloc[0] == END_OUT_OF_VIEW


def test_match_segments_and_breaks():
    truth = pd.DataFrame({"t_start": [0.0, 10.0, 20.0], "t_end": [5.0, 15.0, 25.0]})
    pred = pd.DataFrame({"t_start": [0.5, 10.2, 13.0, 20.0], "t_end": [5.2, 12.0, 15.0, 26.5]})
    m = match_segments(pred, truth)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 3, 2)
    b = match_breaks(pred, truth)
    assert (b["tp"], b["fp"], b["fn"]) == (2, 1, 0)


def test_segments_for_dir_writes_csv(tmp_path):
    a = 1.0 + 0.6 * np.arange(6)
    b = a[-1] + 7.0 + 0.6 * np.arange(4)
    _det(b[-1] + 2, [(a[0], a[-1] + 0.5), (b[0], b[-1] + 0.5)]).to_csv(tmp_path / DETECTIONS_FILE, index=False)
    hits_table(_hits(np.r_[a, b])).to_csv(tmp_path / HITS_FILE, index=False)
    (tmp_path / DETECT_INFO_FILE).write_text(json.dumps({"frame_size": [W, H]}), encoding="utf-8")
    seg = segments_for_dir(tmp_path, progress=lambda s: None)
    saved = pd.read_csv(tmp_path / SEGMENTS_FILE)
    assert saved.n_hits.tolist() == seg.n_hits.tolist() == [6, 4]


@pytest.fixture(scope="module")
def bench():
    small = DrillOptions(n_streaks=3, streak_hits=(3, 10), pause_s=(3.0, 6.0))
    return synthetic_segments_benchmark(("drive", "smash_receive"), n_scenes=1, opts=small, cfg=CFG)


def test_synthetic_drill_segments(bench):
    # 正解の打球の時刻なら、区切りの再現率・適合率 0.9 以上（±1 秒。完了の条件）
    r = bench["truth_hits/segments"]
    assert r["tp"] + r["fn"] >= 6
    assert r["recall"] >= 0.9 and r["precision"] >= 0.9
