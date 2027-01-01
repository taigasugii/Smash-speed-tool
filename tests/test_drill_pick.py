"""基礎打ちの打球を並びごと選ぶ（G2f）。"""

import numpy as np
import pandas as pd

from smash_speed.drill import drill_hits, drill_rule_hits, drop_weak_tracks
from smash_speed.drill_pick import (MODEL_FILE, PickModel, PickOptions, candidates, features, flight_axis,
                                    load_pick_model, pick_drill_hits, pick_sequence)

FPS, SIZE = 30.0, (1920, 1080)


def _rally(n: int = 30, gap: float = 0.8, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """画面の左右を往復するシャトルの検出と、折り返す（打つ）時刻。"""
    rng = np.random.default_rng(seed)
    hits = 1.0 + gap * np.arange(n)
    t = np.arange(0.0, hits[-1] + 1.0, 1 / FPS)
    k = np.clip(np.searchsorted(hits, t, side="right") - 1, 0, n - 1)
    u = np.clip((t - hits[k]) / gap, 0, 1)
    x = np.where(k % 2 == 0, 400 + 1100 * u, 1500 - 1100 * u)
    y = 500 - 500 * u * (1 - u)
    ok = (t >= hits[0]) & (t <= hits[-1] + gap)
    det = pd.DataFrame({"frame": np.arange(len(t)), "timestamp": t, "x_px": x + rng.normal(0, 1.5, len(t)),
                        "y_px": y + rng.normal(0, 1.5, len(t)), "visible": ok.astype(int), "confidence": 0.6})
    return det, hits


def test_pick_sequence_keeps_the_alternating_tempo():
    # 1 秒ごとの交互の打球の間に、点の高い余分な候補（1.45）と、点の低い本当の打球（4.0）
    t = np.array([0.0, 1.0, 1.45, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    z = np.array([3.0, 3.0, 1.0, 3.0, 3.0, -1.0, 3.0, 3.0, 3.0])
    e = np.array([2.0, -2.0, 0.0, 2.0, -2.0, 1.0, -2.0, 2.0, -2.0])
    path, mu = pick_sequence(t, z, e)
    assert [i for i, _ in path] == [0, 1, 3, 4, 5, 6, 7, 8]
    assert [s for _, s in path] == [0, 1] * 4
    np.testing.assert_allclose(mu, 1.0, atol=0.05)
    assert pick_sequence(np.array([]), np.array([]), np.array([]))[0] == []


def test_a_clear_hit_beats_a_weak_one_with_a_better_tempo():
    # 本当の打球（4.25）は間が少しずれ、近くの弱い候補（4.0）は間がぴったり。点の上限が低いと、2 つの点が同じになって弱い方を選ぶ
    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 4.25, 5.0, 6.0, 7.0])
    z = np.array([8.0, 8.0, 8.0, 8.0, 4.0, 8.0, 8.0, 8.0, 8.0])
    e = np.zeros(len(t))
    assert 5 in [i for i, _ in pick_sequence(t, z, e)[0]]
    assert 5 not in [i for i, _ in pick_sequence(t, z, e, PickOptions(z_cap=4.0))[0]]


def test_pick_sequence_crosses_long_pauses():
    t = np.r_[np.arange(5) * 1.0, 30 + np.arange(5) * 1.0]
    path, _ = pick_sequence(t, np.full(10, 3.0), np.zeros(10))
    assert [i for i, _ in path] == list(range(10))


def test_flight_axis_finds_the_court_direction():
    det, hits = _rally()
    axis = flight_axis(hits, det.timestamp.to_numpy(), det[["x_px", "y_px"]].to_numpy())
    assert abs(axis[0]) > 0.95     # 横に往復する（縦は毎回同じ向き）


def test_picked_hits_drop_extra_sounds_and_keep_the_true_ones():
    det, hits = _rally()
    extra = np.array([5.35, 11.0, 17.3])
    onsets = sorted([(float(t) + 0.02, 30.0) for t in hits] + [(float(t), 15.0) for t in extra])
    found = np.array([h.t for h in drill_hits(det, FPS, onsets, SIZE)])
    near = np.abs(found[:, None] - hits[None]).min(1)
    assert (near < 0.05).mean() > 0.95
    assert (np.abs(found[:, None] - hits[None]).min(0) < 0.05).mean() > 0.9
    # 音がなければ、今までの決まりのまま
    a, b = drill_hits(det, FPS, None, SIZE), drill_rule_hits(det, FPS, None, SIZE)
    assert [h.t for h in a] == [h.t for h in b]


def test_the_sound_time_is_kept_before_removing_the_delay():
    """``t`` は音の遅れを引いた時刻、``t_audio`` は聞こえた時刻のまま（当てはめが打点の距離から遅れを引くので、先に引くと 2 回引く）。"""
    det, hits = _rally()
    heard = hits + 0.03
    found = pick_drill_hits(det, FPS, [(float(t), 30.0) for t in heard], SIZE, drill_rule_hits(det, FPS, [(float(t), 30.0) for t in heard], SIZE))
    with_sound = [h for h in found if h.t_audio is not None]
    assert len(with_sound) > 0.9 * len(hits)
    for h in with_sound:
        assert np.abs(heard - h.t_audio).min() < 1e-9
    assert 0.005 < np.median([h.t_audio - h.t for h in with_sound]) < 0.06


def test_long_pauses_need_a_clear_hit():
    # 前半と後半の間が 4 秒空き、その間に小さい音だけがある（拾う・つく音）。点の下限を外すと残り、既定では残らない
    det, hits = _rally(40)
    pause = (det.timestamp > hits[19] + 0.4) & (det.timestamp < hits[25] - 0.4)
    det.loc[pause, ["x_px", "y_px"]] = np.nan
    det.loc[pause, "visible"] = 0
    keep = np.r_[hits[:20], hits[25:]]
    noise = hits[20:25]
    onsets = sorted([(float(t), 30.0) for t in keep] + [(float(t), 12.0) for t in noise])
    rule = [h for h in drill_rule_hits(det, FPS, onsets, SIZE) if np.abs(noise - h.t).min() > 0.1]

    def in_pause(score: float) -> int:
        picked = pick_drill_hits(det, FPS, onsets, SIZE, rule, o=PickOptions(pause_score=score))
        return sum(hits[19] + 0.1 < h.t < hits[25] - 0.1 for h in picked)

    assert in_pause(-100.0) > 0
    assert in_pause(PickOptions().pause_score) == 0


def test_weak_tracks_of_the_normal_detector_are_dropped_before_finding_hits():
    """ふつうの見つけ方の検出で、とぎれの間に手で持って上下させた球（確からしさの低い短く遅い軌道）と音は、打球にしない（S64）。"""
    det, hits = _rally(40)
    det["confidence"] = 0.95
    det["length_px"] = 40.0
    pause = (det.timestamp > hits[19] + 0.4) & (det.timestamp < hits[25] - 0.4)
    tp = det.timestamp[pause].to_numpy()
    det.loc[pause, "x_px"] = 900 + 30 * np.sin(2 * np.pi * 0.2 * tp)
    det.loc[pause, "y_px"] = 900 - 120 * np.abs(np.sin(2 * np.pi * 0.8 * (tp - tp[0])))    # 0.625 秒ごとに下で折り返す
    det.loc[pause, "visible"] = 1
    det.loc[pause, "confidence"] = 0.6
    keep = np.r_[hits[:20], hits[25:]]
    bounce = tp[0] + 0.625 * np.arange(1, 5)
    onsets = sorted([(float(t) + 0.02, 30.0) for t in keep] + [(float(t), 25.0) for t in bounce])

    def in_pause(d: pd.DataFrame) -> int:
        return sum(hits[19] + 0.2 < h.t < hits[25] - 0.2 for h in drill_hits(d, FPS, onsets, SIZE))

    assert in_pause(det) == 0
    strong = det.assign(confidence=0.95)
    assert in_pause(strong) > 0                              # 確からしさが高ければ、今までどおり打球の候補になる
    assert in_pause(strong.drop(columns="length_px").assign(confidence=0.6)) > 0    # 学習したモデルの検出（length_px なし）は外さない
    assert drop_weak_tracks(strong) is strong
    weak = drop_weak_tracks(det)
    assert weak.visible[pause].sum() == 0 and weak.x_px[pause].isna().all()
    assert weak.visible[~pause].equals(det.visible[~pause])


def test_saved_model_matches_the_features(tmp_path):
    model = load_pick_model()
    det, hits = _rally(12)
    onsets = [(float(t), 30.0) for t in hits]
    cands, _ = candidates(det, FPS, onsets, SIZE)
    f = features(cands, det, FPS, SIZE, drill_rule_hits(det, FPS, onsets, SIZE))
    assert set(model.columns) | set(model.side_columns) <= set(f.columns)
    again = PickModel.from_json(model.to_json())
    np.testing.assert_allclose(again.score(f), model.score(f), atol=1e-2)
    assert MODEL_FILE.stat().st_size < 200_000
    assert load_pick_model(tmp_path / "none.json") is None
    assert PickOptions().min_gap_s > 0
