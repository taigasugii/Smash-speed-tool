"""基礎打ちの打球の、手がかりの弱い打球を外す後始末（G2d、``drill.drop_weak_hits``）のテスト。"""

import numpy as np
import pandas as pd

from smash_speed.drill import drop_weak_hits
from smash_speed.hits import Hit

W, H, FPS = 1920, 1080, 30.0
SIZE = (W, H)


def _det(t_end: float, segments: list[tuple[float, float, tuple[float, float], tuple[float, float]]]) -> pd.DataFrame:
    """``segments`` の（始まり, 終わり, 始まりの点, 終わりの点）の間だけ、点が一定の速さで動く検出。"""
    t = np.arange(int(t_end * FPS)) / FPS
    x, y = np.full(len(t), np.nan), np.full(len(t), np.nan)
    for a, b, p0, p1 in segments:
        m = (t >= a) & (t <= b)
        r = (t[m] - a) / max(b - a, 1e-9)
        x[m] = p0[0] + r * (p1[0] - p0[0])
        y[m] = p0[1] + r * (p1[1] - p0[1])
    vis = ~np.isnan(x)
    return pd.DataFrame({"frame": np.arange(len(t)), "timestamp": t, "x_px": x, "y_px": y, "visible": vis.astype(int),
                         "confidence": 1.0, "track_id": 0})


def _rally(t0: float, n: int, gap: float = 0.6) -> list[Hit]:
    """音と軌道のそろった、はっきりした打球（中央値の強さ 50）。"""
    return [Hit(t0 + gap * k, method="audio+track", score=3.0, audio_strength=50.0, t_track=t0 + gap * k)
            for k in range(n)]


def _flight(t0: float, n: int, gap: float = 0.6) -> list[tuple[float, float, tuple[float, float], tuple[float, float]]]:
    """打球の間を左右に飛ぶシャトル（画像の幅の約 1.2 倍 / 秒）。"""
    return [(t0 + gap * k, t0 + gap * (k + 1) - 0.01, (400.0 + 1100 * (k % 2), 500.0), (1500.0 - 1100 * (k % 2), 500.0))
            for k in range(n)]


def test_sounds_without_shuttle_motion_are_dropped_unless_loud():
    # シャトルが 1 秒以上写っていない所の打球音は外す。強い音（画面の外の人の打球）は残す
    det = _det(20.0, _flight(1.0, 12))
    hits = _rally(1.0, 12) + [Hit(14.0, method="audio", audio_strength=40.0),
                              Hit(16.0, method="audio", audio_strength=200.0)]
    out = drop_weak_hits(hits, det, SIZE)
    assert [h.t for h in out] == [h.t for h in hits if h.t != 14.0]
    # 決まりを使わなければ残る
    assert len(drop_weak_hits(hits, det, SIZE, still_span=0)) == len(hits)


def test_sound_with_a_flying_shuttle_or_at_the_edge_is_kept():
    # 音の直前に速く飛んできた球（直後は写らない）・画像の端から出ていった球（高いクリア）は、ほかの点が少なくても残す
    det = _det(20.0, _flight(1.0, 12) + [(13.8, 14.0, (900.0, 400.0), (1100.0, 500.0)),
                                         (15.6, 16.0, (900.0, 400.0), (950.0, 10.0))])
    hits = _rally(1.0, 12) + [Hit(14.0, method="audio", audio_strength=40.0),
                              Hit(16.3, method="audio", audio_strength=40.0)]
    assert len(drop_weak_hits(hits, det, SIZE)) == len(hits)
    # 端の決まりを使わなければ、端から出ていった球の音は外れる（シャトルが音の 0.3 秒前に消えた）
    assert [h.t for h in drop_weak_hits(hits, det, SIZE, edge_margin=0)][-1] == 14.0


def test_slow_shuttle_after_the_sound_and_landing_sounds_are_dropped():
    # 音の直後にゆっくり上がる球（拾い上げる）と、音の 0.4 秒前に画面の中で消えた球（床に落ちた）の音は外す
    det = _det(20.0, _flight(1.0, 12) + [(14.0, 14.5, (900.0, 900.0), (950.0, 800.0)),
                                         (15.2, 15.6, (900.0, 500.0), (920.0, 900.0))])
    hits = _rally(1.0, 12) + [Hit(13.98, method="audio", audio_strength=40.0),
                              Hit(16.0, method="audio", audio_strength=40.0)]
    assert [h.t for h in drop_weak_hits(hits, det, SIZE)] == [h.t for h in hits[:12]]
    assert len(drop_weak_hits(hits, det, SIZE, after_speed=0, landed_gap_s=0, still_span=0)) == len(hits)


def test_weak_turn_with_a_quiet_sound_is_dropped():
    # しきい値を下げて見つけた弱い向きの変化（score < 1）に弱い音が重なったものは外す。強い音なら残す
    det = _det(20.0, _flight(1.0, 12))
    weak = [Hit(3.3, method="audio+track", score=0.85, audio_strength=15.0, t_track=3.3),
            Hit(5.1, method="audio+track", score=0.85, audio_strength=80.0, t_track=5.1)]
    out = drop_weak_hits(_rally(1.0, 12) + weak, det, SIZE)
    assert 3.3 not in [h.t for h in out] and 5.1 in [h.t for h in out]


def test_shuttle_entering_after_a_loud_offscreen_hit_is_the_same_hit():
    # 画面の外で打った強い音の 0.3 秒後に、画面に入ってきたシャトルの始まりと弱い音が組になった打球は、同じ打球なので外す
    det = _det(20.0, _flight(1.0, 12) + [(14.3, 14.9, (900.0, 1070.0), (1200.0, 400.0))])
    hits = _rally(1.0, 12) + [Hit(14.0, method="audio", audio_strength=150.0),
                              Hit(14.3, method="audio+track", score=1.0, audio_strength=15.0, t_track=14.3)]
    assert [h.t for h in drop_weak_hits(hits, det, SIZE)][-1] == 14.0
    # 前の打球から離れていれば（相手の打球）残す
    later = hits[:-1] + [Hit(14.6, method="audio+track", score=1.0, audio_strength=15.0, t_track=14.6)]
    det2 = _det(20.0, _flight(1.0, 12) + [(14.6, 15.2, (900.0, 1070.0), (1200.0, 400.0))])
    assert [h.t for h in drop_weak_hits(later, det2, SIZE)][-1] == 14.6


def test_weak_turn_that_splits_one_interval_is_dropped():
    # 打ち合いの間（0.6 秒）の途中の弱い向きの変化と弱い音は、前後の打球の間がふだんの間とほぼ同じなので外す
    det = _det(20.0, _flight(1.0, 12))
    mid = Hit(4.3, method="audio+track", score=1.4, audio_strength=15.0, t_track=4.3)
    out = drop_weak_hits(_rally(1.0, 12) + [mid], det, SIZE)
    assert 4.3 not in [h.t for h in out] and len(out) == 12
    # 音が強ければ残す。決まりを使わなければ残す
    loud = Hit(4.3, method="audio+track", score=1.4, audio_strength=60.0, t_track=4.3)
    assert 4.3 in [h.t for h in drop_weak_hits(_rally(1.0, 12) + [loud], det, SIZE)]
    assert 4.3 in [h.t for h in drop_weak_hits(_rally(1.0, 12) + [mid], det, SIZE, split_ratio=0)]


def test_turn_across_a_gap_needs_a_sound():
    # シャトルが途切れた所の向きの変化は、打球音がなければ外す（音のある動画だけ）
    det = _det(20.0, _flight(1.0, 12))
    gap = Hit(9.0, method="track_gap", score=1.9, t_track=9.0)
    assert 9.0 not in [h.t for h in drop_weak_hits(_rally(1.0, 12) + [gap], det, SIZE)]
    assert 9.0 in [h.t for h in drop_weak_hits(_rally(1.0, 12) + [gap], det, SIZE, gap_needs_audio=False)]


def test_nothing_is_dropped_without_enough_sounds():
    det = _det(10.0, [])
    hits = [Hit(1.0 + k, method="audio", audio_strength=30.0) for k in range(5)]
    assert drop_weak_hits(hits, det, SIZE) == hits
