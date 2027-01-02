"""すべての打球を見つける（hits.py）のテスト。"""

import numpy as np
import pandas as pd
import pytest
from scipy.io import wavfile

from smash_speed.config import load_config
from smash_speed.events import audio_onsets
from smash_speed.hits import (Hit, _drop_same_side, _most_likely_sides, find_hits, hits_to_shots, match_hits,
                              player_reach, synthetic_benchmark, track_breaks, unused_onsets)
from smash_speed.physics import PhysicsParams
from smash_speed.synth import write_click_audio
from smash_speed.synth_rally import make_rally, observe_rally, rally_camera

PHYS = PhysicsParams()


@pytest.fixture(scope="module")
def cam():
    return rally_camera(load_config())


def _det(t, uv):
    t, uv = np.asarray(t, float), np.asarray(uv, float)
    return pd.DataFrame({"frame": np.arange(len(t)), "timestamp": t, "x_px": uv[:, 0], "y_px": uv[:, 1],
                         "visible": 1, "confidence": 1.0})


def _rally_audio(rally, cam, tmp_path, t0, extra=()):
    """打つたびのクリック音（音の遅れつき）と ``extra`` の音を入れて、``audio_onsets`` で拾った結果（映像の時刻）。"""
    clicks = [(s.t_hit - t0 + np.linalg.norm(cam.center - s.p0) / 343.0, 0.5) for s in rally.segments]
    clicks += [(t - t0, a) for t, a in extra]
    write_click_audio(tmp_path / "a.wav", rally.t_end - t0 + 0.5, clicks, 48000, 0)
    rate, x = wavfile.read(tmp_path / "a.wav")
    return [(t + t0, s) for t, s in audio_onsets(x.astype(float) / 32768.0, rate)]


@pytest.mark.parametrize("fps", [30.0, 120.0])
def test_track_only_finds_every_hit_and_side(cam, fps):
    """音がなくても、軌道の向きが変わる所から、合成ラリーのすべての打球と打った側が出る。"""
    rng = np.random.default_rng(7)
    total = {"tp": 0, "fp": 0, "fn": 0, "side": 0}
    for _ in range(3):
        rally = make_rally(rng, PHYS, n_shots=8)
        det = observe_rally(rally, cam, fps, PHYS, rng)
        hits = find_hits(det, fps, camera=cam)
        m = match_hits(hits, [s.t_hit for s in rally.segments], [s.side for s in rally.segments])
        total["tp"] += m["tp"]
        total["fp"] += m["fp"]
        total["fn"] += m["fn"]
        total["side"] += m["side_correct"]
        assert m["mean_abs_dt_s"] < (0.012 if fps < 60 else 0.005)
    assert total["fn"] <= 1 and total["fp"] <= 1
    assert total["side"] >= total["tp"] - 1


def test_audio_sets_the_time_and_drops_clicks_without_a_hit(cam, tmp_path):
    """打球音は軌道の変化と組み合わせて時刻に使い（音の遅れは見積もって引く）、
    ラリーの外・シャトルの向きが変わっていない所の音は捨てる。"""
    rally = make_rally(np.random.default_rng(3), PHYS, n_shots=8)
    fps = 60.0
    det = observe_rally(rally, cam, fps, PHYS, np.random.default_rng(1))
    segs = rally.segments
    # ラリーの前・後と、飛んでいる途中（打球と打球のまん中）の音
    mid = 0.5 * (segs[1].t_hit + segs[2].t_hit)
    extra = [(rally.t_start - 0.25, 0.5), (rally.t_end + 0.3, 0.5), (mid, 0.5)]
    onsets = _rally_audio(rally, cam, tmp_path, rally.t_start - 0.4, extra)
    assert len(onsets) == len(segs) + 3
    hits = find_hits(det, fps, onsets, camera=cam)
    m = match_hits(hits, [s.t_hit for s in segs], [s.side for s in segs], tol_s=0.02)
    assert m["fp"] == 0 and m["fn"] == 0
    assert m["side_correct"] == len(segs)
    # 音が届くまでの遅れ（約 45 ms）を引いて、打った時刻に 10 ms 以内で合う
    assert m["mean_abs_dt_s"] < 0.01
    assert sum(h.method == "audio+track" for h in hits) >= len(segs) - 1
    # 打球音の時刻（遅れを引く前）は、音を使った打球だけに残る（shot_fit が打点からの距離で遅れを引き直す）
    for h in hits:
        if h.method.startswith("audio"):
            assert h.t_audio is not None and 0.0 < h.t_audio - h.t < 0.1
        else:
            assert h.t_audio is None


def test_audio_before_a_late_track_start_keeps_the_audio_time(cam):
    """サーブのように打つ前の軌道がなく、打った直後のコマが抜けて検出の始まりが遅れても、打球音の時刻を使う
    （音の時刻は shot_fit が打点からの距離で引き直す）。"""
    rally = make_rally(np.random.default_rng(3), PHYS, n_shots=6)
    fps = 30.0
    det = observe_rally(rally, cam, fps, PHYS, np.random.default_rng(1), dropout=0.0)
    segs = rally.segments
    hide = (det.timestamp >= segs[0].t_hit) & (det.timestamp < segs[0].t_hit + 0.08)
    det.loc[hide, ["x_px", "y_px"]] = np.nan
    det.loc[hide, "visible"] = 0
    onsets = [(s.t_hit + float(np.linalg.norm(cam.center - s.p0)) / 343.0, 30.0) for s in segs]
    serve = [h for h in find_hits(det, fps, onsets, camera=cam) if abs(h.t - segs[0].t_hit) < 0.12]
    assert len(serve) == 1 and serve[0].t_track - segs[0].t_hit > 0.06
    assert abs(serve[0].t - segs[0].t_hit) < 0.01 and serve[0].t_audio is not None
    # 前のやり方：軌道の時刻（遅れた始まり）になり、音の時刻は捨てる
    old = [h for h in find_hits(det, fps, onsets, camera=cam, audio_before_start=False)
           if abs(h.t - segs[0].t_hit) < 0.12]
    assert len(old) == 1 and old[0].t == old[0].t_track and old[0].t_audio is None


def test_audio_only_without_detections(tmp_path, cam):
    rally = make_rally(np.random.default_rng(4), PHYS, n_shots=5)
    onsets = _rally_audio(rally, cam, tmp_path, rally.t_start - 0.4)
    hits = find_hits(None, 30.0, onsets)
    assert [h.method for h in hits] == ["audio"] * len(rally.segments)
    assert all(h.side == "" for h in hits)


def test_landing_and_frame_edge_are_not_hits():
    """床に落ちて止まった所・画面の上から出て戻ってきた所は、打球にしない（音がないとき）。"""
    fps = 60.0
    # 右へ飛んで、床で止まる
    t = np.arange(0, 1.5, 1 / fps)
    x = np.where(t < 1.0, 200 + 600 * t, 800.0)
    y = np.where(t < 1.0, 300 + 400 * t ** 2, 700.0)
    br = track_breaks(_det(t, np.c_[x, y]), fps, noise_px=1.0, frame_size=(1920, 1080))
    assert [b.kind for b in br] == ["track_start"]
    # 上へ飛んで画面の上から出て、0.5 秒後に下りてくる（向きは逆だが打球ではない）
    t1 = np.arange(0, 0.4, 1 / fps)
    t2 = np.arange(0.9, 1.4, 1 / fps)
    up = np.c_[500 + 200 * t1, 200 - 500 * t1]
    down = np.c_[500 + 200 * t2, 500 * (t2 - 0.9)]
    br = track_breaks(_det(np.r_[t1, t2], np.r_[up, down]), fps, noise_px=1.0, frame_size=(1920, 1080))
    assert [b.kind for b in br] == ["track_start", "track_edge"]
    hits = find_hits(_det(np.r_[t1, t2], np.r_[up, down]), fps, noise_px=1.0, frame_size=(1920, 1080))
    assert len(hits) == 1 and hits[0].method == "track_start"


def test_apex_out_of_the_frame_is_not_a_hit_even_with_a_click():
    """高く上げた球が画面の上から出て、同じ 1 本の軌道で戻ってきた所（``track_edge`` で ``apex``）は、見えない間に別の音
    （隣のコート・足音）があっても打球にしない（S81）。画面の外で打ち返して速く戻ってきた球は、前と同じに音と組にして打球。
    ``edge_apex=False`` なら前と同じ。"""
    fps = 30.0
    t = np.arange(0, 1.2, 1 / fps)
    y = 900 * (t - 0.6) ** 2 - 120
    vis = y > 0
    uv = np.c_[500 + 150 * t, y][vis]
    kw = dict(noise_px=1.0, frame_size=(1920, 1080))
    br = track_breaks(_det(t[vis], uv), fps, **kw)
    edge = [b for b in br if b.kind == "track_edge"]
    assert len(edge) == 1 and edge[0].apex and abs(edge[0].t - 0.6) < 0.05
    clicks = [(0.62, 20.0)]
    assert not any(abs(h.t - 0.6) < 0.1 for h in find_hits(_det(t[vis], uv), fps, clicks, **kw))
    old = find_hits(_det(t[vis], uv), fps, clicks, edge_apex=False, **kw)
    assert any(abs(h.t - 0.62) < 0.01 and h.method == "audio+track" for h in old)
    # 画面の外で打ち返して、向きを変えて速く戻ってきた球は打球
    t2 = t[(t > 0.9)]
    back = np.c_[650 - 600 * (t2 - 0.9), 20 + 1200 * (t2 - 0.9)]
    up = t < 0.24
    det2 = _det(np.r_[t[up], t2], np.r_[np.c_[500 + 150 * t, y][up], back])
    br2 = track_breaks(det2, fps, **kw)
    assert [b.apex for b in br2 if b.kind == "track_edge"] == [False]
    got = find_hits(det2, fps, [(0.88, 20.0)], **kw)
    assert any(abs(h.t - 0.88) < 0.01 and h.method == "audio+track" for h in got)


def test_reversal_inside_a_gap_is_a_hit():
    """検出が途切れた間に向きが変わっていれば、その間に打球を置く。"""
    fps = 30.0
    t1 = np.arange(0, 0.5, 1 / fps)
    t2 = np.arange(0.8, 1.3, 1 / fps)
    uv = np.r_[np.c_[300 + 800 * t1, 500 + 0 * t1], np.c_[820 - 800 * (t2 - 0.65), 500 + 0 * t2]]
    br = track_breaks(_det(np.r_[t1, t2], uv), fps, noise_px=1.0)
    assert [b.kind for b in br] == ["track_start", "track_gap"]
    assert br[1].t == pytest.approx(0.65, abs=0.05)
    assert not br[1].apex


def test_unseen_apex_without_a_click_is_not_a_hit():
    """頂点の近くでシャトルを見落とすと、上がる所と下りる所で向きが逆に見える。音のある動画で、見えない間に
    打球音がなく、前後が 1 本の 2 次式に乗るときは打球にしない（音がない動画・見えない間に音があるときは前のまま）。"""
    fps = 240.0
    t1 = np.arange(0, 0.3, 1 / fps)
    t2 = np.arange(0.65, 1.0, 1 / fps)
    t = np.r_[t1, t2]
    rng = np.random.default_rng(0)
    uv = np.c_[600 + 120 * t, 600 - 940 * t + 1000 * t ** 2] + rng.normal(0, 0.5, (len(t), 2))
    det = _det(t, uv)
    br = track_breaks(det, fps)
    assert [b.kind for b in br] == ["track_start", "track_gap"] and br[1].apex
    clicks = [(0.0, 30.0), (1.2, 30.0)]   # 打った所と、相手が打ち返した所（どちらも見えない間の外）
    assert [h.method for h in find_hits(det, fps, clicks)] == ["audio+track"]
    # 見えない間に打球音があれば、前のまま打球にする
    hs = find_hits(det, fps, clicks + [(0.55, 30.0)])
    assert len(hs) == 2 and hs[1].method == "audio+track"
    # 音のない動画は前のまま
    assert [h.method for h in find_hits(det, fps)] == ["track_start", "track_gap"]
    # 打ち返した所（横の向きも逆になる）は印を付けない
    uv2 = np.r_[uv[:len(t1)], np.c_[700 - 300 * (t2 - 0.65), 560 + 200 * (t2 - 0.65)]]
    br2 = track_breaks(_det(t, uv2), fps)
    assert br2[-1].kind == "track_gap" and not br2[-1].apex


@pytest.mark.parametrize("t_cross", [2.15, 2.135])
def test_click_inside_a_gap_keeps_its_time(t_cross):
    """途切れた所の打球は、前後の式を延ばして交わる時刻が確かでないので、強い打球音の遅れを引いた時刻が見えなかった間に
    入っていれば、軌道の時刻と 30 ms より離れていても音の時刻にする（S34。弱い音・見える所では前のまま軌道の時刻）。"""
    fps = 240.0
    t = np.arange(0, 2.6, 1 / fps)
    uv = np.zeros((len(t), 2))
    hits_true = [0.5, 1.0, 1.5, 2.2]
    for i, (a, b) in enumerate(zip([0.0, 0.5, 1.0], hits_true[:3])):   # 左右に打ち返す
        m = (t >= a) & (t < b)
        s = t[m] - a
        uv[m] = np.c_[(600 + 800 * s) if i % 2 == 0 else (1000 - 800 * s), 500 - 300 * s + 600 * s ** 2]

    def after(tt):   # 2.2 s に打ったロブ
        s = tt - 2.2
        return np.c_[1000 - 150 * s, 540 - 1400 * s + 900 * s ** 2]
    m = (t >= 1.5) & (t < 2.2)   # 画面の上ではほとんど動かないプッシュ。延ばすと t_cross のロブの位置に向かう
    uv[m] = after(np.array([t_cross]))[0] + np.c_[60 * (t[m] - t_cross), 30 * (t[m] - t_cross)]
    uv[t >= 2.2] = after(t[t >= 2.2])
    keep = (t <= 1.8) | (t >= 2.2)
    rng = np.random.default_rng(0)
    det = _det(t[keep], uv[keep] + rng.normal(0, 0.3, (keep.sum(), 2)))
    clicks = [(h + 0.01, 50.0) for h in hits_true]
    hs = find_hits(det, fps, clicks)
    assert len(hs) == 4 and hs[-1].method == "audio+track"
    assert abs(hs[-1].t_track - 2.2) > 0.03       # 軌道の時刻はずれる
    assert hs[-1].t == pytest.approx(2.2, abs=0.005)
    # 弱い音は前のまま軌道の時刻
    hs = find_hits(det, fps, clicks[:3] + [(2.21, 20.0)])
    assert hs[-1].method == "track" and hs[-1].t == hs[-1].t_track
    # 見える所の打球で音の時刻が離れていれば、前のまま軌道の時刻
    hs = find_hits(det, fps, [clicks[0], (1.0 + 0.01 + 0.05, 50.0), clicks[2]])
    assert hs[1].method == "track" and hs[1].t == pytest.approx(1.0, abs=0.005)


def _gap_rally(apex):
    """240 fps で 0.5・1.0・1.6・2.3 s に打つ。1.3〜2.0 s は見えない。``apex`` なら 1.0 s からの球は上がって下りる 1 本の
    軌道で、1.6 s に頂点の近くで打たれる。偽なら、1.6 s の打球の後は見えなくなる前の軌道を延ばした線と 1.42 s で交わる直線。"""
    fps = 240.0
    t = np.arange(0, 2.8, 1 / fps)
    uv = np.zeros((len(t), 2))
    for i, (a, b) in enumerate(zip([0.0, 0.5, 1.0], [0.5, 1.0, 1.6])):   # 左右に打ち返す
        m = (t >= a) & (t < b)
        s = t[m] - a
        uv[m] = np.c_[(600 + 800 * s) if i % 2 == 0 else (1000 - 800 * s), 500 - 300 * s + 600 * s ** 2]
    m = (t >= 1.0) & (t < 2.3) if apex else (t >= 1.6) & (t < 2.3)
    if apex:
        s = t[m] - 1.0
        uv[m] = np.c_[600 + 300 * s, 500 - 600 * s + 500 * s ** 2]
    else:
        p, vb, va, tc = np.array([840.0, 464.0]), np.array([800.0, 60.0]), np.array([-700.0, 150.0]), 1.42
        uv[m] = p + vb * (tc - 1.3) + va * (t[m] - tc)[:, None]
    m = t >= 2.3
    uv[m] = uv[np.flatnonzero(m)[0] - 1] + np.c_[-700 * (t[m] - 2.3), -200 * (t[m] - 2.3)]
    keep = (t <= 1.3) | (t >= 2.0)
    rng = np.random.default_rng(0)
    return _det(t[keep], uv[keep] + rng.normal(0, 0.3, (keep.sum(), 2))), fps


def test_click_inside_an_apex_gap_is_the_same_hit():
    """前後が上がって下りる 1 本の軌道に乗る途切れた所は、前後の式を延ばして交わる時刻が打球から大きくずれ、見えない間の
    打球音と組にならず、途切れた所の打球と音だけの打球の 2 本になっていた（S44。合成の角 240 fps 乱数 0 で 7.32 秒と 7.61 秒）。
    見えない間の強い打球音は、途切れた所の打球と組にして音の時刻にする（弱い音・頂点に見えない途切れは前のまま交わる時刻）。"""
    hits_true = [0.5, 1.0, 1.6, 2.3]
    clicks = [(h + 0.01, 50.0) for h in hits_true]
    det, fps = _gap_rally(apex=True)
    hs = find_hits(det, fps, clicks)
    m = match_hits(hs, hits_true, tol_s=0.01)
    assert len(hs) == 4 and m["fp"] == 0 and m["fn"] == 0
    assert hs[2].method == "audio+track" and abs(hs[2].t_track - 1.6) > 0.1   # 軌道の時刻は大きくずれている
    # 弱い音（見えない所の音だけでは打球にしない強さ）は前のまま交わる時刻
    hs = find_hits(det, fps, clicks[:2] + [(1.61, 20.0)] + clicks[3:])
    assert len(hs) == 4 and hs[2].method == "track_gap" and hs[2].t == hs[2].t_track
    # 頂点に見えない途切れは、向きの変化が音のない別の打球のことがあるので、前のまま交わる時刻の打球を残す
    det, fps = _gap_rally(apex=False)
    hs = find_hits(det, fps, clicks)
    assert any(h.method == "track_gap" and abs(h.t - 1.6) > 0.1 for h in hs)


def test_click_near_the_crossing_of_a_gap_is_the_same_hit():
    """頂点に見えない途切れた所でも、見えない間の強い打球音が前後の式の交わる時刻から 0.08 秒より離れると組にならず、
    途切れた所の打球と音だけの打球の 2 本になっていた（S73。雑音を足した合成の角の低いカメラで 0.095・0.121 秒離れたもの）。
    交わる時刻の ``gap_click_s`` 以内の強い音は同じ打球として音の時刻にする（それより離れた音は前のまま 2 本。S44 のテスト）。"""
    det, fps = _gap_rally(apex=False)   # 前後の式は 1.42 s で交わる
    clicks = [(0.51, 50.0), (1.01, 50.0), (1.53, 50.0), (2.31, 50.0)]   # 3 本目は交わる時刻の 0.11 s 後
    hs = find_hits(det, fps, clicks, gap_click_s=0.0)
    assert len(hs) == 5 and any(h.method == "track_gap" for h in hs)   # 前の形：同じ打球が 2 本
    hs = find_hits(det, fps, clicks)
    m = match_hits(hs, [0.5, 1.0, 1.52, 2.3], tol_s=0.01)
    assert len(hs) == 4 and m["fp"] == 0 and m["fn"] == 0
    assert hs[2].method == "audio+track" and hs[2].t_track == pytest.approx(1.42, abs=0.03)
    # 弱い音（見えない所の音だけでは打球にしない強さ）は前のまま交わる時刻
    hs = find_hits(det, fps, clicks[:2] + [(1.53, 20.0)] + clicks[3:])
    assert len(hs) == 4 and hs[2].method == "track_gap" and hs[2].t == hs[2].t_track


def test_racket_points_on_the_track_do_not_move_the_hit_away_from_a_strong_click():
    """打つ前後にシャトルが隠れ、振ったラケットの点が飛んできた軌道の続きになると、向きの変化は打球から 0.1〜0.2 秒ずれて
    打球音と組にならない（S41。雑音を足した合成の角の低いカメラで、時刻のずれた打球の 19/20 組がこれ）。強い音の 0.2 秒以内の
    音のない向きの変化は、同じ打球として音の時刻にする（前の形は変化の時刻のままで、音は捨てていた）。"""
    fps = 30.0
    t = np.arange(0, 2.5, 1 / fps)
    hits_true = [0.5, 1.0, 1.5, 2.0]
    uv = np.full((len(t), 2), np.nan)
    for i, (a, b) in enumerate(zip([0.0, *hits_true], [*hits_true, 2.5])):   # 左右に打ち返す
        m = (t >= a) & (t < b)
        s = t[m] - a
        uv[m] = np.c_[(500 + 900 * s) if i % 2 == 0 else (950 - 900 * s), 400 - 200 * s + 500 * s ** 2]
    # 1.0 s の打球：0.95 s から 1.14 s まで、シャトルの代わりに近くでゆっくり動くラケットの点が同じ軌道に続く
    m = (t >= 0.95) & (t < 1.14)
    uv[m] = uv[np.flatnonzero(m)[0] - 1] + np.c_[60 * (t[m] - 0.95), 120 * (t[m] - 0.95)]
    rng = np.random.default_rng(0)
    det = _det(t, uv + rng.normal(0, 1.0, uv.shape))
    clicks = [(h + 0.03, 40.0) for h in hits_true]
    near = lambda hs: [h for h in hs if abs(h.t - 1.0) < 0.25]   # noqa: E731
    old = near(find_hits(det, fps, clicks, wide_match_s=0.08))
    assert len(old) == 1 and old[0].method == "track" and old[0].t - 1.0 > 0.08
    hs = find_hits(det, fps, clicks)
    m = match_hits(hs, hits_true, tol_s=0.02)
    assert m["fp"] == 0 and m["fn"] == 0
    new = near(hs)
    assert new[0].method == "audio+track" and new[0].t_audio is not None and new[0].t_track - 1.0 > 0.08
    # 弱い音（隣のコート・足音くらい）は前のまま
    weak = near(find_hits(det, fps, [c if abs(c[0] - 1.03) > 1e-9 else (1.03, 20.0) for c in clicks]))
    assert len(weak) == 1 and weak[0].method == "track"


def test_racket_points_move_the_hit_to_a_click_as_loud_as_the_other_hits():
    """動画の打球音が全体に弱い（雑音比 20〜30）ときも、ほかの打球音くらいの強さ（組になった音の強さの中央値の
    ``wide_min_ratio`` 倍以上）なら、ラケットの点でずれた音のない向きの変化を音の時刻にする（S76。雑音を足した合成の
    後ろの高いカメラ・乱数 2 の 26.515 秒のドロップ：向きの変化は 0.14 秒早く、音（28.4）は強い音の 30 に届かず捨てていた）。
    それより弱い音（隣のコート・足音くらい）と、``wide_min_ratio=0`` は前のまま。"""
    fps = 30.0
    t = np.arange(0, 2.5, 1 / fps)
    hits_true = [0.5, 1.0, 1.5, 2.0]
    uv = np.full((len(t), 2), np.nan)
    for i, (a, b) in enumerate(zip([0.0, *hits_true], [*hits_true, 2.5])):
        m = (t >= a) & (t < b)
        s = t[m] - a
        uv[m] = np.c_[(500 + 900 * s) if i % 2 == 0 else (950 - 900 * s), 400 - 200 * s + 500 * s ** 2]
    m = (t >= 0.95) & (t < 1.14)
    uv[m] = uv[np.flatnonzero(m)[0] - 1] + np.c_[60 * (t[m] - 0.95), 120 * (t[m] - 0.95)]
    det = _det(t, uv + np.random.default_rng(0).normal(0, 1.0, uv.shape))
    near = lambda hs: [h for h in hs if abs(h.t - 1.0) < 0.25]   # noqa: E731

    def clicks(s_racket):
        return [(h + 0.03, s_racket if h == 1.0 else 26.0) for h in hits_true]

    old = near(find_hits(det, fps, clicks(25.0), wide_min_ratio=0.0))
    assert len(old) == 1 and old[0].method == "track" and old[0].t - 1.0 > 0.08
    hs = find_hits(det, fps, clicks(25.0))
    m = match_hits(hs, hits_true, tol_s=0.02)
    assert m["fp"] == 0 and m["fn"] == 0
    new = near(hs)
    assert new[0].method == "audio+track" and new[0].t_track - 1.0 > 0.08
    weak = near(find_hits(det, fps, clicks(15.0)))
    assert len(weak) == 1 and weak[0].method == "track"


def test_a_slow_return_that_turns_a_lot_is_a_hit_even_if_a_curve_fits():
    """画面の上の動きが小さい打ち返し（後ろの高いカメラで、遅く来た球をカメラの向きに打ち返した所）は、前後の点が 1 本の 2 次式に
    乗っても、強い打球音があり、速さの向きが ``smooth_turn_deg`` 以上変わっていれば打球にする（S77。雑音を足した合成の後ろの高いカメラ・
    乱数 0 の 3.305 秒のドライブ：音 44 が「なめらかな飛行の途中」で捨てられていた）。上がって下りる頂点の形は前のまま打球にしない。"""
    fps = 30.0
    t = np.arange(0, 2.0, 1 / fps)
    d = (t - 1.0)[:, None]

    def det_of(vb, va, seed):
        uv = np.where(d < 0, 600 + np.array(vb, float) * d, 600 + np.array(va, float) * d)
        return _det(t, uv + np.random.default_rng(seed).normal(0, 2.4, uv.shape))

    near = lambda hs: [h for h in hs if abs(h.t - 1.0) < 0.15]   # noqa: E731
    clicks = [(1.03, 40.0)]
    turn = det_of((180, 60), (300, -150), 1)   # 向きが 70 度変わる
    assert near(find_hits(turn, fps, clicks, noise_px=3.0, smooth_turn_deg=0.0)) == []
    hs = near(find_hits(turn, fps, clicks, noise_px=3.0))
    assert len(hs) == 1 and hs[0].method == "audio+track"
    apex = det_of((180, -60), (300, 150), 0)   # 上がって下りる（頂点の形）
    assert near(find_hits(apex, fps, clicks, noise_px=3.0)) == []
    assert len(near(find_hits(apex, fps, clicks, noise_px=3.0, smooth_noise=0.0))) == 1
    # 遠くへ飛んだ球が落ちていく所（横の向きは同じで横は遅くなり、下向きが増える。S79。check_hits の 30 fps 音ありの 1.588 秒は 47 度）
    fall = det_of((-240, 80), (-170, 300), 0)   # 向きが 60 度ほど変わる
    assert near(find_hits(fall, fps, clicks, noise_px=3.0)) == []
    assert len(near(find_hits(fall, fps, clicks, noise_px=3.0, smooth_noise=0.0))) == 1


def test_a_quiet_serve_at_a_rally_start_is_a_hit_when_a_return_follows():
    """打球音の拾えなかったショートサーブ：ラリーの始まりで上へ飛び出したシャトルが最初に見え、``quiet_serve_min_s``〜
    ``quiet_serve_max_s`` 秒後に次の打球があれば、最初に見えた時刻の ``quiet_serve_lead_s`` 前を打球にする（S78。雑音を足した合成の
    角の低いカメラ・乱数 0 の 7.362 秒など）。下へ落ちてくるシャトル・次の打球が続かない始まりは、前のまま打球にしない。"""
    fps = 30.0

    def det_of(v0, t_turn, seed=0):
        t = np.arange(1.0, t_turn + 0.8, 1 / fps)
        d = (t - t_turn)[:, None]
        p_turn = np.array([300.0, 400.0]) + np.array(v0, float) * (t_turn - 1.0)
        uv = np.where(d < 0, p_turn + np.array(v0, float) * d, p_turn + np.array([-500.0, -300.0]) * d)
        det = _det(t, uv + np.random.default_rng(seed).normal(0, 1.0, uv.shape))
        before = _det(np.arange(0.0, 0.99, 1 / fps), np.zeros((30, 2))).assign(visible=0)   # シャトルの見えないコマ
        return pd.concat([before, det], ignore_index=True)

    first = lambda hs: [h for h in hs if h.t < 1.2]   # noqa: E731
    serve = det_of((500, -250), 1.7)
    clicks = [(1.72, 45.0), (0.3, 12.0)]
    hs = first(find_hits(serve, fps, clicks, noise_px=1.0))
    assert len(hs) == 1 and hs[0].method == "track_start" and abs(hs[0].t - 0.95) < 1e-6
    assert first(find_hits(serve, fps, clicks, noise_px=1.0, quiet_serve_max_s=0.0)) == []
    # 下へ落ちてくる（拾って落とした・上から入ってきた）
    assert first(find_hits(det_of((500, 250), 1.7), fps, clicks, noise_px=1.0)) == []
    # 次の打球が 1.5 秒後（続かない）
    assert first(find_hits(det_of((500, -250), 2.5), fps, [(2.52, 45.0), (0.3, 12.0)], noise_px=1.0)) == []


def test_unused_onsets_are_strong_clicks_with_the_shuttle_seen_around():
    """打球にしなかった強い打球音のうち、前後にシャトルが見えていたものだけを、打球音の遅れを引いた時刻で返す（S33）。"""
    t = np.r_[np.arange(0.0, 1.0, 1 / 60), np.arange(1.5, 2.0, 1 / 60)]
    det = _det(t, np.c_[100 + 50 * t, 200 + 10 * t])
    hits = [Hit(0.2, "h", "audio+track", t_audio=0.24), Hit(0.7, "o", "audio+track", t_audio=0.74),
            Hit(1.6, "h", "track")]
    onsets = [(0.24, 50.0), (0.74, 50.0), (0.54, 40.0), (0.44, 10.0), (1.24, 60.0)]
    out = unused_onsets(hits, onsets, det)
    # 0.54 s（遅れ 0.04 s を引いて 0.50 s）だけ。打球と組の音・弱い音・シャトルの見えない間（1.0〜1.5 s）の音は返さない
    assert [round(h.t, 3) for h in out] == [0.5]
    assert out[0].method == "audio" and out[0].t_audio == 0.54 and out[0].side == ""
    assert unused_onsets(hits, None, det) == []


def test_sides_alternate_but_follow_strong_votes():
    # 票が 1 つ弱く間違っていても、交互の並びを選ぶ
    assert _most_likely_sides([0.8, -0.7, -0.1, -0.8, 0.9], 0.9) == ["h", "o", "h", "o", "h"]
    # 打球を 1 つ見落として同じ側が続く所は、強い票に従う
    assert _most_likely_sides([0.9, -0.9, -0.9, 0.9], 0.9) == ["h", "o", "o", "h"]
    assert _most_likely_sides([0.0, 0.0], 0.9) == ["", ""]


def test_match_hits_counts_one_to_one():
    pred = [Hit(1.00, "h"), Hit(1.02, "h"), Hit(2.0, "o"), Hit(5.0, "h")]
    m = match_hits(pred, [1.01, 2.03, 3.0], ["h", "h", "o"], tol_s=0.05)
    assert (m["tp"], m["fp"], m["fn"]) == (2, 2, 1)
    assert m["side_correct"] == 1
    assert m["recall"] == pytest.approx(2 / 3) and m["precision"] == pytest.approx(0.5)


def test_hits_to_shots_groups_rallies(tmp_path):
    from smash_speed.shots import read_shots, write_shots
    hits = [Hit(1.0, "h", "audio+track", confidence=0.95), Hit(1.8, "o", "track", confidence=0.7),
            Hit(9.0, "o", "audio", confidence=0.4)]
    shots = read_shots(write_shots(tmp_path / "shots.csv", hits_to_shots(hits)))
    assert [(s.rally_id, s.index_in_rally) for s in shots] == [(1, 1), (1, 2), (2, 1)]
    assert [s.side for s in shots] == ["h", "o", "o"]
    assert shots[0].shot_type == "unknown" and shots[0].note == "audio+track" and shots[0].source == "hits"


def test_synthetic_benchmark_reports_recall_and_precision():
    r = synthetic_benchmark(n_rallies=3, fps=60.0, seed=2, use_audio=True)
    assert r["n_hits"] == r["tp"] + r["fn"]
    assert r["recall"] >= 0.9 and r["precision"] >= 0.9 and r["side_accuracy"] >= 0.9


def _rally_players(rally, cam, fps):
    """合成ラリーの ``players.csv`` の形の表。各側の選手は、その側の時刻のいちばん近い打点の真下に立つ
    （枠は足元から頭か上げた手（打点の 0.6 m 下）の高い方まで、幅は高さの 0.4 倍。人の検出の枠も上げた腕を含む）。"""
    rows = []
    t = np.arange(rally.t_start, rally.t_end, 1 / fps)
    for side in "ho":
        segs = [sg for sg in rally.segments if sg.side == side]
        for i, ti in enumerate(t):
            sg = min(segs, key=lambda sg: abs(sg.t_hit - ti))
            top = max(1.7, sg.p0[2] - 0.6)
            foot, head = cam.project(np.array([[sg.p0[0], sg.p0[1], 0.0], [sg.p0[0], sg.p0[1], top]]))
            hh = abs(foot[1] - head[1])
            rows.append({"frame": i, "t": ti, "side": side, "player": 0, "x0": foot[0] - 0.2 * hh,
                         "y0": min(foot[1], head[1]), "x1": foot[0] + 0.2 * hh, "y1": max(foot[1], head[1])})
    return pd.DataFrame(rows)


def test_player_reach_in_box_heights():
    det = _det([1.0, 1.05], [[150.0, 50.0], [160.0, 50.0]])
    players = pd.DataFrame({"t": [1.0, 1.0], "side": ["h", "o"], "player": [0, 0],
                            "x0": [100.0, 600.0], "y0": [100.0, 100.0], "x1": [140.0, 640.0], "y1": [300.0, 200.0]})
    (r,) = player_reach([Hit(1.0)], det, players)
    # h：枠の右上の角から (10, 50) px、枠の高さ 200 px。o：枠の左上の角から (440, 50) px、高さ 100 px
    assert r["h"] == pytest.approx(np.hypot(10, 50) / 200)
    assert r["o"] == pytest.approx(np.hypot(440, 50) / 100)
    assert player_reach([Hit(3.0)], det, players) == [{}]       # シャトルが見えていない


def test_player_reach_uses_the_track_time_before_the_shuttle_is_seen():
    """検出の始まりより前の打球音の時刻（サーブ）でも、軌道の時刻のシャトルの点と選手の枠で測る。"""
    det = _det([1.0, 1.033, 1.067, 1.1], [[150.0, 50.0], [170.0, 40.0], [190.0, 30.0], [210.0, 20.0]])
    # 選手は打った後に右へ離れていく（0.9 s では枠が遠い）
    players = pd.DataFrame({"t": [0.9, 1.0], "side": ["h", "h"], "player": [0, 0],
                            "x0": [0.0, 100.0], "y0": [100.0, 100.0], "x1": [40.0, 140.0], "y1": [300.0, 300.0]})
    (r,) = player_reach([Hit(0.9, method="audio+track", t_track=1.0)], det, players)
    assert r["h"] == pytest.approx(np.hypot(10, 50) / 200)


@pytest.mark.parametrize("fps", [30.0, 120.0])
def test_players_keep_every_synthetic_hit(cam, fps):
    """選手が打点の近くにいれば、選手の位置を使っても合成ラリーの打球と打った側は変わらない。"""
    rng = np.random.default_rng(7)
    for _ in range(3):
        rally = make_rally(rng, PHYS, n_shots=8)
        det = observe_rally(rally, cam, fps, PHYS, rng)
        true_t, true_side = [s.t_hit for s in rally.segments], [s.side for s in rally.segments]
        base = match_hits(find_hits(det, fps, camera=cam), true_t, true_side)
        m = match_hits(find_hits(det, fps, camera=cam, players=_rally_players(rally, cam, fps)), true_t, true_side)
        assert m["tp"] >= base["tp"] and m["fp"] <= base["fp"] and m["side_correct"] >= base["side_correct"]


def test_players_drop_a_turn_out_of_reach(cam):
    """飛んでいる途中で向きが変わって見えた所（どちらの選手にも届かない所）は、選手の位置があれば打球にしない。"""
    fps = 60.0
    rally = make_rally(np.random.default_rng(5), PHYS, n_shots=4)
    det = observe_rally(rally, cam, fps, PHYS, np.random.default_rng(1), noise_px=0.5, dropout=0.0)
    # いちばん長いショットの真ん中から後ろの点を、横へずらし続ける（向きの変化に見える）
    k = int(np.argmax([b.t_hit - a.t_hit for a, b in zip(rally.segments[:-1], rally.segments[1:])]))
    t_mid = 0.5 * (rally.segments[k].t_hit + rally.segments[k + 1].t_hit)
    after = (det.timestamp > t_mid) & (det.timestamp < rally.segments[k + 1].t_hit - 0.15)
    det.loc[after, "y_px"] += 1500.0 * (det.timestamp[after] - t_mid)
    true_t, true_side = [s.t_hit for s in rally.segments], [s.side for s in rally.segments]
    plain = find_hits(det, fps, camera=cam)
    assert any(abs(h.t - t_mid) < 0.1 for h in plain)
    hits = find_hits(det, fps, camera=cam, players=_rally_players(rally, cam, fps))
    assert not any(abs(h.t - t_mid) < 0.1 for h in hits)
    assert match_hits(hits, true_t, true_side)["tp"] >= match_hits(plain, true_t, true_side)["tp"]


def test_same_side_twice_in_a_short_time_keeps_one():
    """同じ側が続けて打ったと出た 2 本の間が短ければ、打球音のある方（なければ選手に近い方）だけを残す。"""
    hits = [Hit(1.0, "h", "track", score=3.0), Hit(1.3, "h", "audio", audio_strength=40.0), Hit(1.9, "o", "track")]
    kept, _ = _drop_same_side(hits, None, 0.6)
    assert [h.t for h in kept] == [1.3, 1.9]
    reach = [{"h": 0.5, "o": 2.0}, {"h": 0.1, "o": 2.0}]
    kept, r = _drop_same_side([Hit(1.0, "h"), Hit(1.2, "h")], reach, 0.6)
    assert [h.t for h in kept] == [1.2] and r == [reach[1]]
    # 間が長い（相手が打ち返す間がある）・側が違うなら両方残す
    assert len(_drop_same_side([Hit(1.0, "h"), Hit(1.7, "h")], None, 0.6)[0]) == 2
    assert len(_drop_same_side([Hit(1.0, "h"), Hit(1.2, "o")], None, 0.6)[0]) == 2


def test_players_keep_a_clear_hit_when_the_hitter_is_not_tracked(cam):
    """片側の選手しか枠がない（打つ所が画面の外など）・枠が別の人を指しているときも、打球音とそろったはっきりした打球は捨てない。"""
    fps = 60.0
    rally = make_rally(np.random.default_rng(5), PHYS, n_shots=6)
    det = observe_rally(rally, cam, fps, PHYS, np.random.default_rng(1), noise_px=0.5, dropout=0.0)
    onsets = [(s.t_hit, 50.0) for s in rally.segments]
    true_t, true_side = [s.t_hit for s in rally.segments], [s.side for s in rally.segments]
    players = _rally_players(rally, cam, fps)
    only_o = players[players.side == "o"]
    lost = players.copy()
    lost.loc[lost.side == "h", ["x0", "x1"]] += 5000.0        # h 側の追跡が遠くの別の人に移っている
    want = match_hits(find_hits(det, fps, onsets, camera=cam), true_t, true_side)["tp"]
    for p in (only_o, lost):
        got = find_hits(det, fps, onsets, camera=cam, players=p)
        assert match_hits(got, true_t, true_side)["tp"] >= want - 2
        # 前の決まり（必ず枠に届くこと）では、h 側の打球がなくなる
        old = find_hits(det, fps, onsets, camera=cam, players=p, unseen_score=np.inf, far_score=np.inf)
        assert match_hits(old, true_t, true_side)["tp"] < match_hits(got, true_t, true_side)["tp"]


def test_closed_form_fit_matches_polyfit():
    # ``_fit``・``_vel_sigma`` は閉じた式で解く。汎用の最小二乗（np.polyfit）と同じ答えになる
    from smash_speed.hits import _fit, _pos, _vel, _vel_sigma

    rng = np.random.default_rng(0)
    for n in (2, 3, 4, 5, 12, 30):
        for _ in range(20):
            t = 400.0 + np.cumsum(rng.uniform(0.004, 0.06, n))
            uv = rng.uniform(0, 3840, (n, 2))
            t_ref, dt = t[0] + rng.uniform(-0.05, 0.3), 0.02
            deg = 2 if n >= 4 else 1
            want = np.array([np.polyfit(t - t_ref, uv[:, j], deg) for j in range(2)])
            c = _fit(t, uv, t_ref)
            assert np.allclose(c, want, rtol=1e-6, atol=1e-4)
            assert np.allclose(_pos(c, t - t_ref), np.stack([np.polyval(w, t - t_ref) for w in want], axis=-1), atol=1e-4)
            assert np.allclose(_vel(c, dt), [np.polyval(np.polyder(w), dt) for w in want], rtol=1e-6, atol=1e-4)
            a = np.vander(t - t_ref, deg + 1, increasing=True)
            assert _vel_sigma(t, t_ref, 2.0) == pytest.approx(2.0 * np.sqrt(np.linalg.inv(a.T @ a)[1, 1]), rel=1e-6)
    # 時刻が 2 通りしかなく 2 次式が 1 つに決まらないときは、今までの解き方（いちばん小さい係数）と同じ
    t2, uv2 = np.array([0.0, 0.0, 0.03, 0.03, 0.03]), rng.uniform(0, 100, (5, 2))
    with pytest.warns(np.exceptions.RankWarning):
        c = _fit(t2, uv2, 0.0)
        assert np.allclose(c, [np.polyfit(t2, uv2[:, j], 2) for j in range(2)])


def test_hit_position_fixes_the_sides_from_a_corner_camera():
    """角のカメラで、コートを横切る球の動く向きだけでは打った側が途中から反対になるラリーが、打った時刻の位置も見ると合う
    （調整に使っていない乱数 118 を含む 3 ラリー）。シャトルが見えていない打球の票は 0。"""
    from smash_speed.config import load_config
    from smash_speed.hits import _most_likely_sides, assign_sides, position_votes, side_votes
    from smash_speed.physics import PhysicsParams
    from smash_speed.synth_rally import corner_rally_camera, make_rally, observe_rally

    phys, cam = PhysicsParams.from_config(load_config()), corner_rally_camera()
    old = new = n = 0
    for seed in (1, 17, 118):
        r = make_rally(np.random.default_rng([seed, 3]), phys, n_shots=10)
        det = observe_rally(r, cam, 30.0, phys, np.random.default_rng([seed, 4]), noise_px=1.0, dropout=0.05)
        onsets = [(g.t_hit + float(np.linalg.norm(cam.center - g.p0)) / 343.0, 40.0) for g in r.segments]
        hits = find_hits(det, 30.0, onsets)       # カメラを渡さないので、側はまだ決まらない
        sides = [_most_likely_sides(side_votes(hits, det, cam), 0.9)]
        assign_sides(hits, det, cam)
        sides.append([h.side for h in hits])
        for h, *ab in zip(hits, *sides):          # 余分な打球は、側を決めるときには入れ、数えるときは外す
            g = min(r.segments, key=lambda g: abs(g.t_hit - h.t))
            if abs(g.t_hit - h.t) < 0.05:
                old, new, n = old + (ab[0] == g.side), new + (ab[1] == g.side), n + 1
    assert new >= old + 5 and new >= 0.75 * n
    assert position_votes([Hit(-5.0)], det, cam) == [0.0]


def test_two_clear_hits_are_kept_even_when_the_sides_look_the_same():
    """同じ側が続いたと出ても、2 本とも打球音とはっきりした向きの変化がそろっていれば捨てない（側の方が違う）。片方が小さな変化なら捨てる。"""
    def pair(score):
        return [Hit(1.0, side="o", method="audio+track", score=3.9, audio_strength=40.0),
                Hit(1.5, side="o", method="audio+track", score=score, audio_strength=40.0)]

    assert len(_drop_same_side(pair(2.5), None, 0.6, strong_score=2.0)[0]) == 2
    assert len(_drop_same_side(pair(1.2), None, 0.6, strong_score=2.0)[0]) == 1
    assert len(_drop_same_side(pair(2.5), None, 0.6)[0]) == 1


def test_weak_wobble_pairs_only_with_a_click_as_loud_as_the_hits(monkeypatch):
    """軌道の変化と組にならなかった打球音の近くの小さな向きの変化は、音の強さが組になった打球音の中央値の 0.9 倍以上のときだけ
    打球にする（S54）。雑音を足した合成の角の低いカメラ（乱数 0 の 1 場面）で、隣のコートの音・足音と飛んでいる途中の揺れが
    組になった見つけすぎが減り、見つけた打球は減らない。0 にすると前と同じ。"""
    import smash_speed.hits as H
    from smash_speed.synth_clutter import hits_benchmark

    kw = dict(camera_name="corner_low", n_sessions=1, n_rallies=5, fps=30.0, seed=0, use_audio=True)
    new = hits_benchmark(**kw)
    f = H.find_hits
    monkeypatch.setattr(H, "find_hits", lambda *a, **k: f(*a, **dict(dict(weak_min_ratio=0.0), **k)))
    old = hits_benchmark(**kw)
    assert new["fp"] < old["fp"] and new["tp"] >= old["tp"]


def test_weak_click_counts_when_its_time_agrees_with_the_wobble(monkeypatch):
    """弱い打球音でも、音の遅れを引いた時刻と小さな向きの変化が合えば打球にする（50 fps 以上だけ）。雑音を足した合成の横 60 fps
    （乱数 53 の 1 場面）で、落ちていたネット前などの柔らかい打球が戻り、見つけすぎは増えない。30 fps では何も変わらない。"""
    import smash_speed.hits as H
    from smash_speed.synth_clutter import hits_benchmark

    f = H.find_hits
    for fps in (60.0, 30.0):
        kw = dict(camera_name="side", n_sessions=1, n_rallies=5, fps=fps, seed=53, use_audio=True)
        monkeypatch.setattr(H, "find_hits", f)
        new = hits_benchmark(**kw)
        monkeypatch.setattr(H, "find_hits", lambda *a, **k: f(*a, **dict(dict(weak_time_tol_s=0.0), **k)))
        old = hits_benchmark(**kw)
        if fps >= 50:
            assert new["tp"] > old["tp"] and new["fp"] <= old["fp"]
        else:
            assert (new["tp"], new["fp"]) == (old["tp"], old["fp"])


def test_click_at_a_smooth_apex_is_not_a_hit(monkeypatch):
    """打球音があるから打球にする小さな向きの変化（しきい値の 1.2 倍未満）でも、前後の点が 1 本の 2 次式に乗る（なめらかに飛んでいる
    途中の頂点）なら打球にしない（S57。IMG_5109_1 の 14.59 秒）。前後で向きが本当に変わる所は、同じ大きさの変化・音でも打球のまま。
    ``smooth_noise=0`` なら前と同じ。"""
    import smash_speed.hits as H

    fps = 30.0
    rng = np.random.default_rng(3)
    t = np.arange(60) / fps
    # 0〜1 秒：頂点（0.5 秒）を通る放物線。1〜2 秒：1.5 秒で向きが折れる（打球）
    u = np.where(t < 1.0, 300 + 600 * t, 900 + 600 * (t - 1.0))
    v = np.where(t < 1.0, 700 - 800 * t + 800 * t ** 2, 500 + 300 * np.abs(t - 1.5))
    det = _det(t, np.stack([u, v], axis=1) + rng.normal(0, 1.0, (60, 2)))
    fake = [H.TrackBreak(0.5, 1.05, "track"), H.TrackBreak(1.5, 1.05, "track")]
    monkeypatch.setattr(H, "track_breaks", lambda *a, **k: [b for b in fake if k.get("threshold_scale", 1.0) == 1.0])
    onsets = [(0.51, 40.0), (1.51, 40.0)]
    got = [round(h.t, 1) for h in find_hits(det, fps, onsets)]
    assert got == [1.5]
    assert [round(h.t, 1) for h in find_hits(det, fps, onsets, smooth_noise=0.0)] == [0.5, 1.5]


def test_quiet_turn_at_a_smooth_apex_is_not_a_hit(monkeypatch):
    """音のない小さな向きの変化（しきい値の 2 倍未満）も、前後の点が 1 本の 2 次式に乗る（高く上げた球の頂点）なら打球にしない
    （S65。IMG_5109_1 の 17.53 秒）。前後で向きが本当に折れる所は打球のまま。``quiet_smooth_score=0`` なら前と同じ。"""
    import smash_speed.hits as H

    fps = 30.0
    rng = np.random.default_rng(3)
    t = np.arange(60) / fps
    u = np.where(t < 1.0, 300 + 600 * t, 900 + 600 * (t - 1.0))
    v = np.where(t < 1.0, 700 - 800 * t + 800 * t ** 2, 500 + 300 * np.abs(t - 1.5))
    det = _det(t, np.stack([u, v], axis=1) + rng.normal(0, 1.0, (60, 2)))
    up, down = np.array([600.0, -400.0]), np.array([600.0, 400.0])
    fake = [H.TrackBreak(0.5, 1.6, "track", up, down), H.TrackBreak(1.5, 1.6, "track", up, down)]
    monkeypatch.setattr(H, "track_breaks", lambda *a, **k: list(fake))
    assert [round(h.t, 1) for h in find_hits(det, fps)] == [1.5]
    assert [round(h.t, 1) for h in find_hits(det, fps, quiet_smooth_score=0.0)] == [0.5, 1.5]
    # はっきりした変化（2 倍以上）と、頂点の形でない変化（上がって下がる・横の向きが同じ、でない）は前と同じに打球
    fake[0] = H.TrackBreak(0.5, 2.5, "track", up, down)
    assert [round(h.t, 1) for h in find_hits(det, fps)] == [0.5, 1.5]
    fake[0] = H.TrackBreak(0.5, 1.6, "track", down, up)
    assert [round(h.t, 1) for h in find_hits(det, fps)] == [0.5, 1.5]


def test_quiet_falling_turn_is_not_a_hit_in_a_video_with_sound(monkeypatch):
    """音のある動画で、音のない小さな向きの変化（しきい値の 2 倍未満）が、落ちていくだけの曲がり方（横の向きは同じで横が遅くなり、
    下向きが増える）で、画面の上の速さが 2.8 倍以下なら打球にしない（S80。雑音を足した合成の後ろの高いカメラの上げた球）。
    音のない動画・はっきりした変化・速さが大きく増える変化（打ち返した球）・``quiet_fall_score=0`` は前と同じに打球。"""
    import smash_speed.hits as H

    fps = 30.0
    t = np.arange(60) / fps
    det = _det(t, np.stack([300 + 300 * t, 500 + 100 * t], axis=1))
    before, after, up = np.array([300.0, 100.0]), np.array([200.0, 300.0]), np.array([300.0, -400.0])
    fake = [H.TrackBreak(0.5, 1.5, "track", before, after), H.TrackBreak(1.5, 1.5, "track", before, up)]
    monkeypatch.setattr(H, "track_breaks", lambda *a, **k: list(fake))
    far = [(5.0, 10.0)]   # 打球とは関係のない所の弱い音（音のある動画）
    assert [round(h.t, 1) for h in find_hits(det, fps, far)] == [1.5]
    assert [round(h.t, 1) for h in find_hits(det, fps)] == [0.5, 1.5]
    assert [round(h.t, 1) for h in find_hits(det, fps, far, quiet_fall_score=0.0)] == [0.5, 1.5]
    fake[0] = H.TrackBreak(0.5, 2.5, "track", before, after)
    assert [round(h.t, 1) for h in find_hits(det, fps, far)] == [0.5, 1.5]
    fake[0] = H.TrackBreak(0.5, 1.5, "track", before, np.array([200.0, 1200.0]))
    assert [round(h.t, 1) for h in find_hits(det, fps, far)] == [0.5, 1.5]


def test_strong_click_a_little_before_a_serve_track_starts(monkeypatch):
    """サーブで打った直後のシャトルが体に隠れ、検出の始まりが打球音より ``match_s`` 以上遅れても、強い打球音なら
    ``start_match_s``（0.15 秒）まで前の音と組にして、音の時刻の打球にする（S65。IMG_5109_1 の 1.28 秒）。
    弱い音は前と同じに組にしない（画面の上から落ちてきた球の始まりと、その前の別の音。IMG_5109 6.77 秒）。"""
    import smash_speed.hits as H

    fps = 30.0
    t = np.arange(30, 60) / fps
    det = _det(t, np.stack([1300 - 900 * (t - 1.0), 450 - 1200 * (t - 1.0) + 600 * (t - 1.0) ** 2], axis=1))
    monkeypatch.setattr(H, "track_breaks", lambda *a, **k: [H.TrackBreak(1.0, 1.0, "track_start")]
                        if k.get("threshold_scale", 1.0) == 1.0 else [])
    got = find_hits(det, fps, [(0.9, 55.0)])
    assert len(got) == 1 and abs(got[0].t - 0.9) < 1e-6 and got[0].method == "audio+track"
    assert find_hits(det, fps, [(0.9, 55.0)], start_match_s=0.08) == []
    assert find_hits(det, fps, [(0.9, 12.0)]) == []


def test_smooth_apex_rule_drops_clutter_false_hits(monkeypatch):
    """雑音を足した合成の角の低いカメラ（乱数 2 の 3 場面）で、頂点の近くで鳴った別の音と組になった見つけすぎが減り、見つけた打球は減らない（S57）。"""
    import smash_speed.hits as H
    from smash_speed.synth_clutter import hits_benchmark

    kw = dict(camera_name="corner_low", n_sessions=3, n_rallies=5, fps=30.0, seed=2, use_audio=True)
    new = hits_benchmark(**kw)
    f = H.find_hits
    monkeypatch.setattr(H, "find_hits", lambda *a, **k: f(*a, **dict(dict(smooth_noise=0.0), **k)))
    old = hits_benchmark(**kw)
    assert new["fp"] < old["fp"] and new["tp"] >= old["tp"]


def test_click_after_the_shuttle_fell_out_of_sight_is_not_a_hit(monkeypatch):
    """軌道の変化のない打球音で、直前に落ちながら写っていたシャトルが音の 0.3 秒より前に消え、直後 0.5 秒も写らないものは、
    床に落ちた後の音（拾う・球を渡す）として打球にしない（S61。IMG_5109_1 の 9.53 秒）。最後に上がっていた球・画面の端から
    出た球・強い音は打球のまま。``landed_gap_s=0`` なら前と同じ。"""
    import smash_speed.hits as H

    fps = 30.0

    def det_for(rise: bool = False, edge: bool = False):
        t1 = np.arange(0, 1.5, 1 / fps)        # 0〜1.5 秒：写っていて、最後は落ちて（画像の下へ）消える
        t2 = np.arange(2.6, 3.2, 1 / fps)      # 2.6 秒から次の球
        v1 = 400 + (-300 if rise else 300) * t1
        u1 = (2500 + 0 * t1) if edge else 300 + 400 * t1
        uv = np.concatenate([np.stack([u1, v1], 1), np.stack([1200 - 300 * (t2 - 2.6), 300 + 0 * t2], 1)])
        return _det(np.concatenate([t1, t2]), uv)

    fake = [H.TrackBreak(x, 2.0, "track") for x in (0.3, 0.7, 1.1)]
    monkeypatch.setattr(H, "track_breaks", lambda *a, **k: fake if k.get("threshold_scale", 1.0) == 1.0 else [])
    onsets = [(0.3, 40.0), (0.7, 40.0), (1.1, 40.0)]
    kw = dict(frame_size=(2530, 1422))

    def times(det, s=40.0, **k):
        return [round(h.t, 1) for h in find_hits(det, fps, onsets + [(1.9, s)], **kw, **k)]

    assert times(det_for()) == [0.3, 0.7, 1.1]
    assert times(det_for(), landed_gap_s=0.0) == [0.3, 0.7, 1.1, 1.9]
    assert times(det_for(rise=True)) == [0.3, 0.7, 1.1, 1.9]
    assert times(det_for(edge=True)) == [0.3, 0.7, 1.1, 1.9]
    assert times(det_for(), s=70.0) == [0.3, 0.7, 1.1, 1.9]


def test_hit_out_of_sight_takes_the_weak_click_where_the_shuttle_vanished(monkeypatch):
    """シャトルが見えない間の音だけの打球は、その前にシャトルが消えたコマと重なる弱い音があり、画面の端から入り直せば、その音の時刻にする
    （打ってすぐ画面の外へ出た球。S62。IMG_5109_2 の 0.34 秒）。消えた所が画像の端・画面の中ほどでまた写る・基礎打ち・重なる音がない・``end_audio_s=0`` なら前のまま。"""
    import smash_speed.hits as H

    fps = 30.0

    def det_for(edge: bool = False, inside: bool = False):
        t1 = np.arange(0, 1.5, 1 / fps)        # 0〜1.47 秒：写っていて、画面の中ほどで消える
        t2 = np.arange(2.2, 2.8, 1 / fps)      # 2.2 秒に上から入る（inside なら画面の中ほどでまた写る）
        u1 = (2500 + 0 * t1) if edge else 300 + 400 * t1
        v2 = (400 if inside else 20) + 300 * (t2 - 2.2)
        uv = np.concatenate([np.stack([u1, 300 + 200 * t1], 1), np.stack([1200 - 300 * (t2 - 2.2), v2], 1)])
        return _det(np.concatenate([t1, t2]), uv)

    fake = [H.TrackBreak(x, 2.0, "track") for x in (0.3, 0.7, 1.1)]
    monkeypatch.setattr(H, "track_breaks", lambda *a, **k: fake if k.get("threshold_scale", 1.0) == 1.0 else [])
    onsets = [(0.3, 40.0), (0.7, 40.0), (1.1, 40.0), (1.9, 40.0)]
    kw = dict(frame_size=(2530, 1422))

    def times(det, extra=((1.48, 20.0),), **k):
        return [round(h.t, 2) for h in find_hits(det, fps, sorted(onsets + list(extra)), **kw, **k)]

    assert times(det_for()) == [0.3, 0.7, 1.1, 1.48]
    assert times(det_for(), end_audio_s=0.0) == [0.3, 0.7, 1.1, 1.9]
    assert times(det_for(edge=True)) == [0.3, 0.7, 1.1, 1.9]
    assert times(det_for(inside=True)) == [0.3, 0.7, 1.1, 1.9]
    assert times(det_for(), rally_both_sides=False) == [0.3, 0.7, 1.1, 1.9]
    assert times(det_for(), extra=()) == [0.3, 0.7, 1.1, 1.9]
    assert times(det_for(), extra=((1.25, 20.0),)) == [0.3, 0.7, 1.1, 1.9]   # まだ見えている間の音



@pytest.mark.parametrize("seed", range(6))
def test_racket_points_off_the_shuttle_path_are_dropped_before_finding_the_turn(seed):
    """打つ瞬間にシャトルが隠れ、離れた所のラケットの点が軌道の続きになると、向きの変化が打球から 0.07 秒ほどずれる
    （S63。雑音を足した合成の角の低いカメラで、見つけすぎ 21 本のうち 12 本が正解から 0.05〜0.23 秒ずれた打球）。前後どちらの式からも
    離れ、回り道をする数点は除いてから向きの変化を探す（``find_hits`` の既定。``track_breaks`` の既定は除かない）。
    打球の前後の点（V の字）・打った直後に急に遅くなるシャトルの点・ほぼまっすぐ並ぶ点は残す。"""
    from smash_speed.hits import _intruder_mask

    fps = 30.0
    t = np.arange(0, 2.0, 1 / fps)
    t_hit = 1.0
    s = t - t_hit
    # 左下へ飛んできた球を打ち返し、右へ飛ぶ
    uv = np.where((s < 0)[:, None], np.c_[650 - 450 * s, 380 - 270 * s],
                  np.c_[650 + 800 * s, 380 - 100 * s + 300 * s * s])
    # 0.97〜1.03 秒はシャトルが隠れ、120 px 下のラケットの点が写る
    m = (s > -0.03) & (s < 0.07)
    uv[m] = np.c_[620 + 0 * s[m], 500 + 300 * s[m]]
    rng = np.random.default_rng(seed)
    det = _det(t, uv + rng.normal(0, 1.0, uv.shape))
    old = [b for b in track_breaks(det, fps) if b.kind == "track"]
    new = [b for b in track_breaks(det, fps, intruder_px=20.0) if b.kind == "track"]
    assert len(old) == 1 and abs(old[0].t - t_hit) > 0.05
    assert len(new) == 1 and abs(new[0].t - t_hit) <= 0.02
    hs = find_hits(det, fps)
    assert [h.method for h in hs] == ["track_start", "track"] and abs(hs[1].t - t_hit) <= 0.02
    assert abs(find_hits(det, fps, intruder_px=0.0)[1].t - t_hit) > 0.05
    assert abs(find_hits(det, fps, rally_both_sides=False)[1].t - t_hit) > 0.05   # 基礎打ちでは使わない
    # 打球の前後の点（V の字）と、打った直後に急に遅くなる点は除かない
    uv2 = np.c_[650 - 450 * s, 380 - 270 * s]
    a = s >= 0
    uv2[a] = np.c_[650 + 1500 * (1 - np.exp(-6 * s[a])) / 6, 380 - 200 * s[a]]
    uv2 += rng.normal(0, 1.0, uv2.shape)
    assert _intruder_mask(t, uv2, fps, 0.25, 4, 20.0, 4).all()


def test_click_where_the_moving_shuttle_vanishes_is_a_hit(monkeypatch):
    """動いていたシャトルが画面の中ほどで消えたコマと重なる打球音（軌道の終わりと重なる音）は、強い音なら後にシャトルが写らなくても、
    弱い音なら 1 秒以内にまた写るとき（ラリーが続く）だけ打球にする（S69。IMG_4397 の 87.58 秒・IMG_5109 の 6.43 秒）。
    弱くてその後しばらく写らない音（床に落ちた音。IMG_5109_1 の 8.81 秒）・画像の端で消えた球・弱い音で次に画像の端から入ってきた球
    （S62 の決まりで見る）・``end_gap_s=0`` は前のまま。"""
    import smash_speed.hits as H

    fps = 30.0

    def det_for(back: float, edge: bool = False, top: bool = False):
        t1 = np.arange(0, 1.5, 1 / fps)        # 0〜1.47 秒：写っていて、落ちながら消える
        t2 = np.arange(back, back + 0.6, 1 / fps)
        u1 = (2500 + 0 * t1) if edge else 300 + 400 * t1
        v2 = (20 if top else 300) + 300 * (t2 - back)
        uv = np.concatenate([np.stack([u1, 400 + 300 * t1], 1), np.stack([1200 - 300 * (t2 - back), v2], 1)])
        return _det(np.concatenate([t1, t2]), uv)

    fake = [H.TrackBreak(x, 2.0, "track") for x in (0.3, 0.7, 1.1)]
    monkeypatch.setattr(H, "track_breaks", lambda *a, **k: fake if k.get("threshold_scale", 1.0) == 1.0 else [])
    onsets = [(0.3, 40.0), (0.7, 40.0), (1.1, 40.0)]

    def times(det, s, **k):
        return [round(h.t, 2) for h in find_hits(det, fps, onsets + [(1.48, s)], frame_size=(2530, 1422), **k)]

    assert times(det_for(2.2), 20.0) == [0.3, 0.7, 1.1, 1.48]      # 弱い音で、ラリーが続く
    assert times(det_for(3.6), 20.0) == [0.3, 0.7, 1.1]            # 弱い音で、その後 2 秒写らない（床に落ちた音）
    assert times(det_for(3.6), 50.0) == [0.3, 0.7, 1.1, 1.48]      # 強い音
    assert times(det_for(2.2, edge=True), 20.0) == [0.3, 0.7, 1.1]
    assert times(det_for(2.2, top=True), 20.0) == [0.3, 0.7, 1.1]
    assert times(det_for(3.6, edge=True), 50.0) == [0.3, 0.7, 1.1]
    assert times(det_for(2.2), 20.0, end_gap_s=0.0) == [0.3, 0.7, 1.1]
    assert times(det_for(3.6), 50.0, end_gap_s=0.0) == [0.3, 0.7, 1.1]
    assert times(det_for(3.6), 50.0, rally_both_sides=False) == [0.3, 0.7, 1.1, 1.48]   # 基礎打ちは前から片側で足りる


def _pts(rows, t0=8.0):
    a = np.array(rows, float)
    return _det(a[:, 0] + t0, a[:, 1:])


def test_turn_just_before_a_bigger_turn_is_found_near_its_click():
    """組にならなかった打球音の近くで小さな向きの変化を探し直すときは、0.1 秒まで近い候補を残す（S70）。
    雑音を足した合成の角の低いカメラのスマッシュ（乱数 0・3 本目の 8.0 秒）：落ちてくる球を打ち返した 0.19 秒後に、ラケットの点で
    もっと大きな向きの変化があり、0.25 秒の間引きで打球の所の変化が消え、強い打球音（44.3）も捨てられていた。基礎打ち・``weak_interval_s=0`` は前のまま。"""
    det = _pts([(-0.346, 1164, 378), (-0.279, 1172, 398), (-0.246, 1175, 410), (-0.212, 1181, 420), (-0.146, 1185, 448),
                (-0.112, 1190, 453), (-0.046, 1195, 481), (0.021, 1166, 511), (0.054, 1118, 534), (0.088, 1080, 551),
                (0.121, 1045, 568), (0.154, 1011, 586), (0.188, 864, 746), (0.221, 944, 621), (0.254, 889, 651),
                (0.354, 941, 736), (0.388, 940, 745)])
    onsets = [(8.044, 44.3), (8.291, 38.3)]

    def times(**k):
        return [round(h.t - 8.0, 3) for h in find_hits(det, 30.0, onsets, frame_size=(1920, 1080), noise_px=2.79, **k)]

    assert times() == [0.044, 0.291]
    assert times(weak_interval_s=0.0) == [0.291]
    assert times(rally_both_sides=False) == times(rally_both_sides=False, weak_interval_s=0.0)


def test_footstep_while_the_shuttle_flies_smoothly_does_not_move_the_hit():
    """音のない向きの変化を、0.2 秒以内の組にならなかった強い音の時刻へ動かす決まり（``wide_match_s``）は、音の時刻の前後で
    シャトルがなめらかに飛んでいれば使わない（S70）。雑音を足した合成の角の低いカメラのネット前の球（乱数 0・3 本目の 24.28 秒）：
    打球の 0.18 秒前の足音（34.2）の時刻へ打球がずれ、正解から外れていた。``wide_smooth=0`` は前のまま。"""
    det = _pts([(-0.397, 905, 523), (-0.364, 904, 529), (-0.331, 912, 542), (-0.297, 915, 551), (-0.264, 922, 558),
                (-0.197, 923, 578), (-0.164, 923, 589), (-0.131, 930, 595), (-0.097, 931, 605), (-0.064, 927, 614),
                (-0.031, 932, 628), (0.069, 939, 603), (0.103, 939, 588), (0.136, 945, 576), (0.203, 947, 558),
                (0.236, 950, 551), (0.269, 951, 544), (0.303, 952, 534)])
    onsets = [(8.0 - 0.176, 34.2)]

    def hits(**k):
        return [(round(h.t - 8.0, 2), h.method)
                for h in find_hits(det, 30.0, onsets, frame_size=(1920, 1080), noise_px=2.79, **k)]

    assert hits() == [(-0.01, "track")]
    assert hits(wide_smooth=0.0) == [(-0.18, "audio+track")]


def test_gap_hit_time_uses_the_fit_where_the_two_sides_meet():
    """打った直後のシャトルは空気で急に遅くなるので、見えない間の後の 3 点の 1 次式を前へ延ばすと打った所まで届かず、
    交わる時刻が見えない間の始めに寄って正解より 0.08 秒早かった（S75。雑音を足した合成の角の低いカメラ）。
    点を増やした式でも当て、前後の式がいちばん近づくものの交わる時刻にする（``gap_windows_s``）。"""
    fps, th, tau = 30.0, 1.0, 0.2
    p, vb, va = np.array([780.0, 460.0]), np.array([-380.0, 380.0]), np.array([900.0, -150.0])
    t = np.arange(0.3, 1.7, 1 / fps)
    s = t - th
    fall = np.c_[np.zeros_like(s), 150.0 * s ** 2]
    uv = np.where((s < 0)[:, None], p + vb * s[:, None], p + va * (tau * (1 - np.exp(-s / tau)))[:, None]) + fall
    det = _det(t, uv)
    det.loc[(s > -0.08) & (s < 0.17), "visible"] = 0   # 打つ前後が見えない
    gap = lambda **k: [b.t for b in track_breaks(det, fps, **k) if b.kind == "track_gap"]   # noqa: E731
    old, new = gap(), gap(gap_windows_s=(0.133, 0.167, 0.2, 0.267))
    assert len(old) == 1 and old[0] - th < -0.06
    assert len(new) == 1 and new[0] == pytest.approx(th, abs=0.03)
    hs = [h for h in find_hits(det, fps) if h.method == "track_gap"]
    assert len(hs) == 1 and hs[0].t == pytest.approx(th, abs=0.03)
    # 基礎打ち（rally_both_sides が偽）は前のまま
    hs = [h for h in find_hits(det, fps, rally_both_sides=False) if h.method == "track_gap"]
    assert len(hs) == 1 and hs[0].t == pytest.approx(old[0], abs=1e-9)
