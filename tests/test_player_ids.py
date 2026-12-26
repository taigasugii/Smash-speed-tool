"""2 人を同じ番号のまま追う処理の部品（smash_speed.player_ids）のテスト（ROADMAP M6）。

``test_doubles.py`` は合成のダブルス全体で確かめている。ここでは、壊れても全体の数字がすぐには変わらない部品
（区間の切り出し・ビタビ・入れ替わりうる所・動きからの判定）を、答えの分かる小さな入力で確かめる。
"""

import itertools

import numpy as np
import pandas as pd
import pytest

from smash_speed.player_ids import (IdOptions, _dense, _motion_logodds, _runs, _viterbi, resolve_identities,
                                    swap_events)

FPS = 30.0
N = 90
FRAMES = np.arange(N)
T = FRAMES / FPS
H = 200.0          # 枠の高さ [px]


def _rows(frames, u, v, y, tid=None):
    """``choose_chains`` の検出の形（足元 u, v・枠・コートの y）。"""
    u, v = np.broadcast_to(np.asarray(u, float), frames.shape), np.broadcast_to(np.asarray(v, float), frames.shape)
    df = pd.DataFrame({"frame": frames, "u": u, "v": v, "x0": u - 40, "x1": u + 40, "y0": v - H, "y1": v,
                       "y": np.broadcast_to(np.asarray(y, float), frames.shape)})
    if tid is not None:
        df["tid"] = tid
    return df


def _dense_of(df):
    return _dense(df, FRAMES)


def test_runs_gives_half_open_true_runs():
    m = np.array([1, 1, 0, 0, 1, 0, 1, 1, 1], bool)
    assert [tuple(map(int, r)) for r in _runs(m)] == [(0, 2), (4, 5), (6, 9)]
    assert _runs(np.zeros(4, bool)) == []
    assert [tuple(map(int, r)) for r in _runs(np.ones(3, bool))] == [(0, 3)]


@pytest.mark.parametrize("seed", range(6))
def test_viterbi_matches_brute_force(seed):
    # 区間ごとの「そのまま − 入れ替え」と、隣どうしが同じ状態である分から、合計がいちばん大きい並びを選ぶ
    rng = np.random.default_rng(seed)
    n = 6
    unary = rng.normal(0, 3, n)
    stay = rng.normal(1, 3, n - 1)

    def total(path):
        p = np.asarray(path)
        return float(np.sum(np.where(p == 0, unary, -unary)) + np.sum(np.where(p[1:] == p[:-1], stay, -stay)))

    best = max(itertools.product((0, 1), repeat=n), key=total)
    got = _viterbi(unary, stay)
    assert total(got) == pytest.approx(total(best))
    assert len(got) == n


def test_viterbi_single_segment_and_strong_stay():
    assert _viterbi(np.array([-2.0]), np.array([])).tolist() == [1]
    # 隣どうしを同じにする分が大きければ、1 区間だけの弱い手がかりでは切り替えない
    assert _viterbi(np.array([1.0, -0.5, 1.0]), np.array([5.0, 5.0])).tolist() == [0, 0, 0]
    # 手がかりが強ければ切り替える
    assert _viterbi(np.array([4.0, -9.0, 4.0]), np.array([1.0, 1.0])).tolist() == [0, 1, 0]


def test_swap_events_contact_is_padded_and_far_apart_is_not_an_event():
    o = IdOptions()
    # 離れて立つ 2 人：入れ替わりうる所はない
    a = _dense_of(_rows(FRAMES, 200, 500, -1))
    b = _dense_of(_rows(FRAMES, 800, 500, 1))
    assert not swap_events(a, b, T, o).any()
    # 45 コマ目の前後 5 コマだけ足元が近い：その前後 pad_s（3 コマ）まで含める
    ub = np.where(np.abs(FRAMES - 45) <= 5, 220.0, 800.0)
    b = _dense_of(_rows(FRAMES, ub, 500, 1))
    ev = swap_events(a, b, T, o)
    pad = int(round(o.pad_s * FPS))
    assert np.flatnonzero(ev).tolist() == list(range(40 - pad, 51 + pad))


def test_swap_events_join_short_gaps_between_contacts():
    o = IdOptions()
    a = _dense_of(_rows(FRAMES, 200, 500, -1))
    # 2 つの重なりの間が join_s（9 コマ）より短ければ 1 つにまとめ、長ければ分けたまま
    for gap, joined in ((6, True), (20, False)):
        close = (np.abs(FRAMES - 30) <= 2) | (np.abs(FRAMES - (30 + 2 + gap + 2 + 6)) <= 2)
        b = _dense_of(_rows(FRAMES, np.where(close, 220.0, 800.0), 500, 1))
        assert (len(_runs(swap_events(a, b, T, o))) == 1) == joined


def test_swap_events_vanishing_next_to_the_other_or_for_long():
    o = IdOptions()
    a_full = _rows(FRAMES, 200, 500, -1)
    b_rows = _rows(FRAMES, 800, 500, 1)
    # a が 50〜59 コマで見えない。消えた所の近くに b がいなければ、短い途切れは入れ替わりうる所にしない
    hole = (FRAMES < 50) | (FRAMES >= 60)
    a = _dense_of(a_full[hole])
    b = _dense_of(b_rows)
    assert not swap_events(a, b, T, o).any()
    # b が a の近くにいるときに消えた（1 つの枠にまとまった）なら、途切れの間は入れ替わりうる所
    b_near = _dense_of(_rows(FRAMES, np.where(np.abs(FRAMES - 55) <= 8, 260.0, 800.0), 500, 1))
    ev = swap_events(a, b_near, T, o)
    assert ev[49:61].all()
    # link_gap_s より長く見えなかった所も、近くに相手がいなくても入れ替わりうる所
    t_long = FRAMES / 10.0          # 10 コマの途切れが 2 秒を超えるように、コマの間隔を広げる
    long_hole = (FRAMES < 30) | (FRAMES >= 60)
    a_long = _dense_of(a_full[long_hole])
    ev = swap_events(a_long, b, t_long, o)
    assert ev[29:61].all() and not ev[:20].any()


def _crossing(tracker_swaps: bool, tid: bool = False, span: float = 1800.0):
    """A が左から右へ、B が右から左へ走ってすれ違う（45 コマ目）。``tracker_swaps`` なら並びがそこで入れ替わる。

    既定の ``span``（3 秒で 1800 px）は枠の高さ 3 個分/秒（選手の身長で 5 m/s ほど）。これより遅いすれ違い（2 個分/秒以下）で
    並びが入れ替わったときは、区切りの前後の動きだけでは「入れ替え」を選べない（M6 で測った。JOURNAL）。
    """
    ua = np.linspace(960 - span / 2, 960 + span / 2, N)
    ub = ua[::-1]
    va, vb = np.full(N, 500.0), np.full(N, 520.0)
    ya, yb = -1.0, 1.0                     # A の方が y が小さい → A が 0 番
    sw = (FRAMES >= 45) if tracker_swaps else np.zeros(N, bool)
    s0 = _rows(FRAMES, np.where(sw, ub, ua), np.where(sw, vb, va), np.where(sw, yb, ya),
               tid=np.zeros(N, int) if tid else None)
    s1 = _rows(FRAMES, np.where(sw, ua, ub), np.where(sw, va, vb), np.where(sw, ya, yb),
               tid=np.ones(N, int) if tid else None)
    who0 = np.where(sw, 1, 0)              # 並び 0 の行が本当はだれか（0：A、1：B）
    return [s0, s1], who0


def test_motion_logodds_prefers_the_continuing_motion():
    o = IdOptions()
    (s0, s1), _ = _crossing(tracker_swaps=True)
    a, b = _dense_of(s0), _dense_of(s1)
    ev = swap_events(a, b, T, o)
    segs = _runs(~ev)
    assert len(segs) == 2
    # 並びは入れ替わっているので、動きの続き具合は「入れ替え」（負）を選ぶ
    assert _motion_logodds(a, b, T, segs[0], segs[1], o) < 0
    (s0, s1), _ = _crossing(tracker_swaps=False)
    a, b = _dense_of(s0), _dense_of(s1)
    assert _motion_logodds(a, b, T, segs[0], segs[1], o) > 0


@pytest.mark.parametrize("tracker_swaps", [False, True])
def test_resolve_identities_undoes_a_swap_at_a_crossing(tracker_swaps):
    slots, who0 = _crossing(tracker_swaps)
    frame_t = pd.Series(T, index=FRAMES)
    ident, info = resolve_identities(slots, frame_t)
    assert info["n_events"] == 1
    assert info["n_swaps"] == int(tracker_swaps)
    # 並び 0 の行の番号は本当の人（y が小さい A が 0 番）、並び 1 はその逆
    ok = np.abs(FRAMES - 45) > 6           # 重なっている所の真ん中では、どちらでもよい
    assert (ident[0][ok] == who0[ok]).all()
    assert (ident[1][ok] == 1 - who0[ok]).all()


def test_resolve_identities_same_track_keeps_the_numbers():
    # 区切りの前後がコマごとに続けて追えていた（同じ軌跡）なら、すれ違いでも番号を入れ替えない
    slots, _ = _crossing(tracker_swaps=False, tid=True)
    ident, info = resolve_identities(slots, pd.Series(T, index=FRAMES))
    assert info["n_swaps"] == 0
    assert (ident[0] == 0).all() and (ident[1] == 1).all()


def test_resolve_identities_number_zero_is_the_smaller_y():
    # 並び 0 に y の大きい人が入っていても、0 番は y が小さい方
    s0 = _rows(FRAMES, 200, 500, 2.0)
    s1 = _rows(FRAMES, 800, 500, -2.0)
    ident, info = resolve_identities([s0, s1], pd.Series(T, index=FRAMES))
    assert info["n_events"] == 0
    assert (ident[0] == 1).all() and (ident[1] == 0).all()


def test_resolve_identities_with_one_slot_empty():
    s0 = _rows(FRAMES, 200, 500, 2.0)
    s1 = _rows(FRAMES[:0], 800, 500, -2.0)
    ident, info = resolve_identities([s0, s1], pd.Series(T, index=FRAMES))
    assert len(ident[0]) == N and len(ident[1]) == 0
    assert info["n_swaps"] == 0 and len(set(ident[0].tolist())) == 1
