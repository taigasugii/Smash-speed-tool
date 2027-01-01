"""基礎打ちのまとめを打球の見落とし・見つけすぎに強くする（drill.py の G5 の続き）のテスト。"""

import numpy as np
import pandas as pd

from smash_speed.drill import (NO_REPAIR, SEGMENT_COLUMNS, SegmentOptions, TempoRepair, _streak_intervals,
                               join_maybe_miss, repair_intervals, split_streaks, summarize)
from smash_speed.hits import Hit

W, H, FPS = 1920, 1080, 30.0
SEG_COLS = ["segment", "t_start", "t_end", "n_hits", "n_h", "n_o", "end", "reason"]


def _table(times, sides=None):
    sides = sides or ["ho"[k % 2] for k in range(len(times))]
    return pd.DataFrame({"t": np.asarray(times, float), "side": sides})


def _seg(rows, maybe_miss=None):
    seg = pd.DataFrame([(k, a, b, n, 0, 0, "", "") for k, (a, b, n) in enumerate(rows)], columns=SEG_COLS)
    if maybe_miss is not None:
        seg["maybe_miss"] = maybe_miss
    return seg


def test_streak_intervals_keep_the_first_hit_rounded_up():
    # drill_segments.csv の時刻は小数 3 桁。1.0006 秒の打球の始まりは 1.001 秒と書かれるが、打ち合いの最初の打球として数える
    t = [1.0006, 2.0, 3.0, 4.0]
    iv = _streak_intervals(_table(t), _seg([(round(t[0], 3), round(t[-1], 3), 4)]))
    assert len(iv) == 3
    assert iv.t.iloc[0] == t[0]
    assert iv.side_b.tolist() == ["o", "h", "o"]


def test_repair_splits_a_same_side_gap_and_counts_the_missed_hit():
    # 1 秒ごとの打ち合いで 1 本見落とす（前後の打球が同じ側になり、間が 2 秒）
    t = np.r_[np.arange(0.0, 6.0), np.arange(7.0, 12.0)]
    sides = ["ho"[k % 2] for k in range(6)] + ["ho"[(k + 1) % 2] for k in range(5)]
    hits, seg = _table(t, sides), _seg([(0.0, 11.0, len(t))])
    iv = _streak_intervals(hits, seg)
    rep = repair_intervals(iv, alternating=False)
    assert len(rep) == len(iv) + 1 and np.allclose(rep.dt, 1.0)
    st = summarize(hits, seg)
    assert st["streak_hits"]["median"] == 12             # 見落とした 1 本も数える
    assert summarize(hits, seg, repair=NO_REPAIR)["streak_hits"]["median"] == 11


def test_repair_merges_a_short_extra_hit():
    # 1 秒ごとの打ち合いの 1 つの間に、見つけすぎの打球（0.3 秒後）
    t = np.r_[np.arange(0.0, 5.0), 4.3, np.arange(5.0, 10.0)]
    hits, seg = _table(t), _seg([(0.0, 9.0, len(t))])
    rep = repair_intervals(_streak_intervals(hits, seg), alternating=False)
    assert len(rep) == 9 and np.allclose(rep.dt, 1.0)
    assert summarize(hits, seg)["streak_hits"]["median"] == 10


def test_repair_keeps_the_mean_of_an_alternating_drill():
    # スマッシュとレシーブのように 0.6 秒と 1.4 秒が交互（平均 1 秒）。2 本続けて見落とすと 3.4 秒の間ができ、平均が延びる
    dts = [0.6, 1.4] * 8
    t = np.r_[0.0, np.cumsum(dts)]
    keep = np.ones(len(t), bool)
    keep[[2, 3]] = False
    sides = [s for s, k in zip(["ho"[k % 2] for k in range(len(t))], keep) if k]
    hits, seg = _table(t[keep], sides), _seg([(0.0, t[-1], int(keep.sum()))])
    iv = _streak_intervals(hits, seg)
    assert np.mean(iv.dt) > 1.1
    rep = repair_intervals(iv, alternating=True)
    assert len(rep) == len(dts) and abs(np.mean(rep.dt) - 1.0) < 1e-9


def test_repair_leaves_clean_hits_alone():
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(0.8, 1.2, 30))
    hits, seg = _table(t), _seg([(t[0], t[-1], len(t))])
    a, b = summarize(hits, seg), summarize(hits, seg, repair=NO_REPAIR)
    assert a["tempo"] == b["tempo"] and a["streak_hits"] == b["streak_hits"]
    assert repair_intervals(_streak_intervals(hits, seg), False, TempoRepair(enabled=False)).dt.tolist() == \
        _streak_intervals(hits, seg).dt.tolist()


def test_join_maybe_miss_joins_marked_breaks_only():
    seg = _seg([(0.0, 5.0, 6), (7.0, 12.0, 6), (20.0, 25.0, 6)], maybe_miss=[True, False, False])
    j = join_maybe_miss(seg)
    assert j[["t_start", "t_end", "n_hits"]].values.tolist() == [[0.0, 12.0, 12], [20.0, 25.0, 6]]
    assert j.segment.tolist() == [0, 1]
    # 古い drill_segments.csv（印の列がない）はそのまま
    assert len(join_maybe_miss(seg.drop(columns="maybe_miss"))) == 3


def test_summarize_counts_joined_streaks():
    # 1 本見落として区切られた（前後の打球が同じ側）打ち合いと、別の打ち合い
    t = np.r_[np.arange(0.0, 6.0), np.arange(7.0, 12.0), np.arange(20.0, 26.0)]
    sides = ["ho"[k % 2] for k in range(6)] + ["ho"[(k + 1) % 2] for k in range(5)] + ["ho"[k % 2] for k in range(6)]
    seg = _seg([(0.0, 5.0, 6), (7.0, 11.0, 5), (20.0, 25.0, 6)], maybe_miss=[True, False, False])
    st = summarize(_table(t, sides), seg)
    assert st["n_streaks"] == 2 and st["n_streaks_joined"] == 1
    assert st["streak_hits"]["max"] == 12          # 6 + 見落とし 1 + 5
    assert summarize(_table(t, sides), seg, join_misses=False)["n_streaks"] == 3


def _det(t_end: float, low: list[tuple[float, float]]) -> pd.DataFrame:
    """シャトルがずっと見えていて、画面の中ほどを上下する検出。``low`` の区間だけ画面の下の端（床）まで落ちる。"""
    t = np.arange(int(t_end * FPS)) / FPS
    y = 500.0 + 150 * np.sin(2 * np.pi * t)
    for a, b in low:
        y = np.where((t > a) & (t < b), 1050.0, y)
    return pd.DataFrame({"frame": np.arange(len(t)), "timestamp": t, "x_px": 900.0 + 300 * np.sin(np.pi * t), "y_px": y,
                         "visible": 1, "confidence": 1.0, "track_id": 0})


def test_split_streaks_marks_a_missed_hit_but_keeps_the_split():
    # 0.6 秒ごと。8 本目の後に 1 本見落とし（同じ側が続く・1.25 秒）、14 本目の後はシャトルが床まで落ちて同じ側が球を出し直す
    a = 1.0 + 0.6 * np.arange(8)
    b = a[-1] + 1.25 + 0.6 * np.arange(6)
    c = b[-1] + 1.25 + 0.6 * np.arange(6)
    t = np.r_[a, b, c]
    sides = ["ho"[k % 2] for k in range(8)] + ["ho"[(k + 1) % 2] for k in range(6)] + ["ho"[k % 2] for k in range(6)]
    hits = [Hit(float(x), side=s) for x, s in zip(t, sides)]
    det = _det(t[-1] + 1, [(b[-1] + 0.2, b[-1] + 1.0)])
    seg = split_streaks(hits, det, W, H)
    plain = split_streaks(hits, det, W, H, SegmentOptions(join_max_factor=0.0))
    assert list(seg.columns) == SEGMENT_COLUMNS
    assert seg.drop(columns="maybe_miss").equals(plain.drop(columns="maybe_miss"))   # 区切り方は変えない
    assert seg.n_hits.tolist() == [8, 6, 6] and seg.reason.tolist()[0] == "same_side" and seg.reason.iloc[1]
    assert seg.maybe_miss.tolist() == [True, False, False]
    assert not plain.maybe_miss.any()


def test_only_same_side_breaks_of_about_one_missed_hit_are_marked():
    # 0.6 秒ごと。同じ側が続いても間が 3 本分（1.8 秒）なら、とぎれとみて印を付けない
    a = 1.0 + 0.6 * np.arange(8)
    t = np.r_[a, a[-1] + 1.8 + 0.6 * np.arange(6)]
    hits = [Hit(float(x), side="ho"[k % 2]) for k, x in enumerate(t[:8])]
    hits += [Hit(float(x), side="ho"[(k + 1) % 2]) for k, x in enumerate(t[8:])]
    det = _det(t[-1] + 1, [])
    seg = split_streaks(hits, det, W, H)
    assert seg.reason.tolist() == ["same_side", ""] and not seg.maybe_miss.any()
    assert split_streaks(hits, det, W, H, SegmentOptions(join_max_factor=3.5)).maybe_miss.tolist() == [True, False]
    # 床まで落ちて区切った所（相手が続けて打つ）は、間が短くても印を付けない
    t = np.r_[a, a[-1] + 1.2 + 0.6 * np.arange(6)]
    hits = [Hit(float(x), side="ho"[k % 2]) for k, x in enumerate(t)]
    seg = split_streaks(hits, _det(t[-1] + 1, [(a[-1] + 0.2, a[-1] + 1.0)]), W, H)
    assert seg.reason.iloc[0] == "floor" and not seg.maybe_miss.any()


def test_weak_points_of_the_normal_detector_do_not_join_two_streaks():
    # 0.6 秒ごと。8 本目の後 2 秒空き、その間シャトルは見えず、ふつうの見つけ方の弱い点（手で持った球など）だけが写る（S68）
    a = 1.0 + 0.6 * np.arange(8)
    t = np.r_[a, a[-1] + 2.0 + 0.6 * np.arange(8)]
    hits = [Hit(float(x), side="ho"[k % 2]) for k, x in enumerate(t)]
    det = _det(t[-1] + 1, []).assign(length_px=40.0, confidence=0.95)
    pause = (det.timestamp > a[-1] + 0.1) & (det.timestamp < a[-1] + 1.9)
    det.loc[pause, "confidence"] = 0.6
    seg = split_streaks(hits, det, W, H)
    assert seg.n_hits.tolist() == [8, 8] and seg.reason.iloc[0] == "blank"
    # 確からしさが高い点なら飛んでいる球として見て、区切らない
    assert split_streaks(hits, det.assign(confidence=0.95), W, H).n_hits.tolist() == [16]
    # 学習したモデルの検出（length_px なし）は、確からしさで点を外さない
    assert split_streaks(hits, det.drop(columns="length_px"), W, H).n_hits.tolist() == [16]
