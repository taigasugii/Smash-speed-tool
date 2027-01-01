"""ラリーの区切り（rallies.py）と、続けて打った合成ラリー（synth_rally.make_session）のテスト。"""

import numpy as np
import pandas as pd
import pytest

from smash_speed.config import load_config
from smash_speed.physics import PhysicsParams
from smash_speed.rallies import (REASON_END, REASON_GAP, REASON_LANDED, REASON_PICKUP, RallyOptions, rally_outcome, rally_scores,
                                 split_rallies, synthetic_benchmark, visible_fraction)
from smash_speed.shots import Rally, Shot
from smash_speed.synth_rally import make_session, observe_session, rally_camera

CFG = load_config()
PHYS = PhysicsParams.from_config(CFG)


def _shot(t, side="h", t_land=None, land=(None, None), ok=True):
    sign = -1.0 if side == "h" else 1.0
    return Shot(t_hit_s=t, side=side, speed_kmh=100.0 if ok else None, hit_x_m=sign * 3.0, t_land_s=t_land,
                land_x_m=land[0], land_y_m=land[1])


def _det(t0, t1, fps=30.0, visible=lambda t: False):
    t = np.arange(t0, t1, 1 / fps)
    return pd.DataFrame({"timestamp": t, "visible": [int(visible(x)) for x in t]})


def test_landing_splits_a_short_gap_and_interception_does_not():
    # 1 本目は 2 本目より前に床に着く（打ち返されていない）→ 2.2 秒しか空いていなくても区切る
    # 2 本目は 3 本目の後に床に着く（打ち返された）→ 同じラリー
    shots = [_shot(0.0, "h", t_land=1.0, land=(4.0, 1.0)), _shot(2.2, "o", t_land=3.6), _shot(3.5, "h", t_land=4.4,
                                                                                         land=(3.0, -1.0))]
    rallies = split_rallies(shots)
    assert [(r.rally_id, r.n_shots) for r in rallies] == [(1, 1), (2, 2)]
    assert [s.rally_id for s in shots] == [1, 2, 2] and [s.index_in_rally for s in shots] == [1, 1, 2]
    assert rallies[0].t_end_s == 1.0 and rallies[0].note == f"終わり：{REASON_LANDED}"
    assert rallies[1].t_end_s == 4.4 and rallies[1].note == f"終わり：{REASON_END}"
    # どちらも相手のコートの中に落ちた → 最後に打った側の得点
    assert (rallies[0].end_reason, rallies[0].winner_side) == ("in", "h")
    assert (rallies[1].end_reason, rallies[1].winner_side) == ("in", "h")


def test_failed_fit_landing_is_not_used():
    # 当てはめに失敗したショット（初速なし）の着地の時刻は、打球を見落とした軌道かもしれないので使わない
    shots = [_shot(0.0, t_land=1.0, ok=False), _shot(2.2, "o")]
    assert len(split_rallies(shots)) == 1


def test_landing_is_used_when_only_the_hit_point_was_hidden():
    """打点が人の打てない所で初速と打点を消したショットは、着地が残るので、消す前と同じ区切り・終わり方になる。"""
    shots = [_shot(0.0, t_land=1.0, land=(4.0, 1.0)), _shot(2.2, "o", t_land=3.0, land=(-4.0, 1.0))]
    hidden = [Shot(**{**vars(s), "speed_kmh": None, "hit_x_m": None}) for s in shots]
    still = _det(-0.5, 5.0, visible=lambda t: t < 0.5)     # 打った後に見えなくても、拾う打球として外さない
    rallies = split_rallies(hidden, still)
    assert len(rallies) == 2 and rallies == split_rallies(shots, still)
    assert (rallies[1].end_reason, rallies[1].winner_side) == ("in", "o")


def test_short_rally_with_an_impossible_hit_point_is_dropped():
    """打点が人の打てない所で消してある短いラリーは、隣のコートの球などなので、打つ人が近くにいないときと同じに落とす。"""
    t = np.arange(0.0, 6.0, 1 / 15)
    players = pd.concat([pd.DataFrame({"frame": (t * 30).astype(int), "t": t, "side": side, "player": 1, "x": x, "y": 0.5,
                                       "x0": 0.0, "y0": 0.0, "x1": 50.0, "y1": 120.0, "score": 0.9})
                         for side, x in (("h", -3.0), ("o", 3.0))], ignore_index=True)
    near = [_shot(3.0, t_land=4.0, land=(4.0, 1.0))]
    near[0].hit_y_m = 0.5
    hidden = [Shot(**{**vars(near[0]), "speed_kmh": None, "hit_x_m": None, "hit_y_m": None, "land_x_m": None, "land_y_m": None})]
    assert len(split_rallies(near, players=players)) == 1
    assert split_rallies(hidden, players=players) == [] and "打った人がいない" in hidden[0].note


def test_long_gap_splits_only_when_the_shuttle_is_not_flying():
    shots = [_shot(0.0), _shot(4.0, "o")]
    # 間ずっとシャトルが見えている → 打球を見落としただけとみなして同じラリー
    flying = _det(-0.5, 5.0, visible=lambda t: True)
    assert len(split_rallies([Shot(**vars(s)) for s in shots], flying)) == 1
    # 見えていない（検出がない）→ 区切る
    still = _det(-0.5, 5.0, visible=lambda t: t < 0.5)
    rallies = split_rallies([Shot(**vars(s)) for s in shots], still)
    assert len(rallies) == 2 and rallies[0].note == f"終わり：{REASON_GAP}"
    # 最後に見えた時刻をラリーの終わりにする（着地が分からないとき）
    assert rallies[0].t_end_s == pytest.approx(0.5, abs=0.04)
    assert rallies[0].end_reason == "" and rallies[0].winner_side == ""
    # 検出がなければ、今までどおり間隔だけで区切る
    assert len(split_rallies([Shot(**vars(s)) for s in shots])) == 2
    # とても長い間は、シャトルが見えていても区切る
    far = [_shot(0.0), _shot(9.0, "o")]
    assert len(split_rallies(far, _det(-0.5, 10.0, visible=lambda t: True))) == 2


def test_pickups_after_the_rally_are_trimmed():
    # 1.0 s にスマッシュ（2.0 s に着地）、1.6 s に打ち返せなかった「打球」（当てはめに失敗。シャトルはまだ飛んでいる）、
    # 2.6・3.0 s に拾って渡すときの「打球」（当てはめに失敗。シャトルは見えない）、6.5 s に次のサーブ
    shots = [_shot(0.0, "h", t_land=1.5), _shot(1.0, "o", t_land=2.0), _shot(1.6, "h", ok=False),
             _shot(2.6, "o", ok=False), _shot(3.0, "h", ok=False), _shot(6.5, "o")]
    det = _det(-0.5, 7.5, visible=lambda t: t < 2.0 or t > 6.5)
    rallies = split_rallies([Shot(**vars(s)) for s in shots], det, RallyOptions(trim_pickups=False))
    assert [r.n_shots for r in rallies] == [5, 1] and rallies[0].t_end_s == 3.0   # 前：終わりが拾う打球の時刻
    out = [Shot(**vars(s)) for s in shots]
    rallies = split_rallies(out, det)
    assert [r.n_shots for r in rallies] == [3, 1]
    assert [s.rally_id for s in out] == [1, 1, 1, None, None, 2]
    assert out[3].note.startswith(f"ラリーの外：{REASON_PICKUP}")
    # 終わりは、打ち返せなかった打球の前のスマッシュの着地（終わり方は分からない）
    assert rallies[0].t_end_s == 2.0 and rallies[0].end_reason == ""
    # 打った後シャトルが飛んでいる、当てはめに失敗した打球は外さない
    flying = [Shot(**vars(s)) for s in shots]
    assert [r.n_shots for r in split_rallies(flying, _det(-0.5, 7.5, visible=lambda t: True))] == [6]
    # シャトルの検出がなければ外さない
    assert [r.n_shots for r in split_rallies([Shot(**vars(s)) for s in shots])] == [5, 1]


def test_visible_fraction():
    vis = np.arange(0.0, 10.0, 1 / 30)
    assert visible_fraction(vis, 1 / 30, 1.0, 3.0) == pytest.approx(1.0, abs=0.05)
    assert visible_fraction(vis[vis < 2.0], 1 / 30, 1.0, 3.0) == pytest.approx(0.5, abs=0.05)
    assert visible_fraction(vis, None, 1.0, 3.0) is None


@pytest.mark.parametrize("land, singles, expected", [
    ((3.0, 1.0), False, ("in", "h", "")),
    ((7.2, 0.0), False, ("out", "o", "")),
    ((3.0, 2.8), False, ("in", "h", "")),       # ダブルスなら中
    ((3.0, 2.8), True, ("out", "o", "")),       # シングルスなら外
    ((6.65, 0.0), False, ("in", "h", "線の近く")),
    ((-0.5, 0.0), False, ("net", "o", "")),     # ネットを越えずに自分の側に落ちた
])
def test_rally_outcome(land, singles, expected):
    s = _shot(0.0, "h", t_land=1.0, land=land)
    assert rally_outcome(s, RallyOptions(singles=singles), CFG["court"]) == expected


def test_rally_outcome_unknown_without_landing():
    assert rally_outcome(_shot(0.0, "h"), RallyOptions()) == ("", "", "")
    assert rally_outcome(_shot(0.0, "h", t_land=1.0, land=(3.0, 0.0), ok=False), RallyOptions()) == ("", "", "")


def test_rally_scores_counts_boundaries_and_exact_rallies():
    truth = [Shot(t_hit_s=t, rally_id=r) for t, r in ((0.0, 1), (1.0, 1), (2.0, 2), (3.0, 2), (4.0, 3))]
    true_r = [Rally(1, 0.0, 1.5, winner_side="h"), Rally(2, 2.0, 3.5, winner_side="o"), Rally(3, 4.0, 4.5)]
    # 2 と 3 のラリーをまとめてしまった推定（区切りを 1 つ見落とした）
    pred = [Shot(t_hit_s=t + 0.01, rally_id=r) for t, r in ((0.0, 1), (1.0, 1), (2.0, 2), (3.0, 2), (4.0, 2))]
    pred_r = [Rally(1, 0.0, 1.6, winner_side="h"), Rally(2, 2.0, 4.5)]
    s = rally_scores(pred, pred_r, truth, true_r)
    assert (s["boundary_tp"], s["boundary_fp"], s["boundary_fn"]) == (1, 0, 1)
    assert s["exact"] == pytest.approx(1 / 3)
    assert s["end_err_s"] == pytest.approx(0.1)
    assert s["outcome_acc"] == 1.0 and s["n_outcome"] == 1


def test_session_rallies_follow_each_other():
    rng = np.random.default_rng(0)
    session = make_session(rng, PHYS, n_rallies=4, rest_s=(1.0, 2.0))
    assert len(session) == 4
    for a, b in zip(session[:-1], session[1:]):
        assert 1.0 <= b.t_start - a.t_end <= 2.0
        assert b.segments[0].side == a.segments[-1].side  # 得点した側がサーブ
        assert b.segments[0].shot_type == "serve"
    det = observe_session(session, rally_camera(CFG), 30.0, PHYS, np.random.default_rng(1))
    assert set(det.rally_index.unique()) == {-1, 0, 1, 2, 3}
    # 休みの間は見えない
    rest = (det.timestamp > session[0].t_end + 0.05) & (det.timestamp < session[1].t_start - 0.05)
    assert rest.any() and not det.visible[rest].any()
    assert np.allclose(np.diff(det.timestamp), 1 / 30)


def test_truth_benchmark_beats_gap_only_with_short_rests():
    # 休みが短い（1〜2 秒）と、打球の間隔だけでは多くのラリーがつながってしまう
    r = synthetic_benchmark(n_sessions=2, n_rallies=5, fps=30.0, seed=0, mode="truth", rest_s=(1.0, 2.0))
    assert r["new"]["boundary_recall"] >= 0.95 and r["new"]["boundary_precision"] >= 0.95
    assert r["new"]["exact"] >= 0.9
    assert r["gap"]["boundary_recall"] < r["new"]["boundary_recall"]
    assert r["new"]["outcome_acc"] >= 0.9


def test_fit_benchmark_on_a_short_session():
    # 動画全体の検出 → 打球 → 当てはめ → 区切り（実際の流れと同じ）
    r = synthetic_benchmark(n_sessions=1, n_rallies=3, fps=30.0, seed=1, mode="fit", rest_s=(1.0, 2.0), workers=2)
    assert r["new"]["boundary_recall"] == 1.0 and r["new"]["boundary_precision"] == 1.0
    assert r["new"]["exact"] == 1.0 and r["new"]["outcome_acc"] >= 0.6


@pytest.mark.parametrize("end", ["out", "net"])
def test_synthetic_rally_can_end_out_or_in_the_net(end):
    from smash_speed.synth_rally import make_rally

    rng = np.random.default_rng(4)
    rally = make_rally(rng, PHYS, n_shots=4, end=end)
    while rally.end != end:  # 打点がネットに近すぎると作れないので、作れるまで引き直す
        rally = make_rally(rng, PHYS, n_shots=4, end=end)
    last = rally.to_shots(phys=PHYS)[-1]
    truth = rally.to_rally()
    # 外・ネットなら相手の得点。split_rallies の終わり方の判定とも合う
    assert truth.end_reason == end and truth.winner_side != last.side
    assert rally_outcome(last, RallyOptions(), CFG["court"])[:2] == (end, truth.winner_side)
    if end == "net":
        assert np.sign(last.land_x_m) == np.sign(last.hit_x_m)


def test_session_server_is_the_rally_winner():
    session = make_session(np.random.default_rng(5), PHYS, n_rallies=5, ends={"in": 0.3, "out": 0.4, "net": 0.3})
    assert {r.end for r in session} - {"in"}  # 外・ネットで終わるラリーがある
    for a, b in zip(session[:-1], session[1:]):
        assert b.segments[0].side == a.to_rally().winner_side


def test_truth_benchmark_judges_how_rallies_end():
    r = synthetic_benchmark(n_sessions=2, n_rallies=5, fps=30.0, seed=2, mode="truth", rest_s=(1.0, 3.0),
                            ends={"in": 0.3, "out": 0.4, "net": 0.3})
    by = r["new"]["by_reason"]
    assert set(by) >= {"out", "net"}
    assert all(ok == n for ok, n in by.values())
