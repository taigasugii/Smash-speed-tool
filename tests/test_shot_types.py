"""ショットの種類の判定（shot_types.py）のテスト。"""

import numpy as np
import pytest

from smash_speed.physics import PhysicsParams
from smash_speed.shot_types import (
    ShotFeatures, classify_features, classify_shots, confusion_matrix, features_from_trajectory, mistakes, scores,
    shot_features, synthetic_benchmark, truth_benchmark,
)
from smash_speed.shots import Shot, read_shots, write_shots
from smash_speed.synth_rally import SHOT_PROFILES, make_rally, make_typed_shot

PHYS = PhysicsParams()


def test_features_of_a_clear():
    """奥から打った山なりのショット：ネットの上を高く越え、相手側の奥に落ちる。"""
    p0 = np.array([-5.5, 0.0, 2.5])
    v0 = 30.0 * np.array([np.cos(np.radians(40)), 0.0, np.sin(np.radians(40))])
    f = features_from_trajectory(p0, v0, PHYS)
    assert f.speed_mps == pytest.approx(30.0)
    assert f.elevation_deg == pytest.approx(40.0)
    assert f.hit_z_m == 2.5 and f.hit_depth_m == 5.5
    assert f.apex_z_m > f.net_z_m > 3.0
    assert 3.0 < f.land_depth_m < 7.0
    assert classify_features(f) == "clear"


def test_features_do_not_depend_on_side():
    """反対側（x > 0）から打っても、深さ・高さは同じ。"""
    p0 = np.array([-3.0, 0.5, 1.0])
    v0 = np.array([12.0, -1.0, 6.0])
    a = features_from_trajectory(p0, v0, PHYS)
    b = features_from_trajectory(p0 * [-1, 1, 1], v0 * [-1, 1, 1], PHYS)
    for k in ("land_depth_m", "net_z_m", "apex_z_m", "hit_depth_m"):
        assert getattr(a, k) == pytest.approx(getattr(b, k), abs=1e-6)


def test_short_shot_lands_on_own_side():
    """ネットを越えないショットは、ネットの上の高さが nan、着地点の深さが負。"""
    f = features_from_trajectory(np.array([-2.0, 0.0, 0.5]), np.array([2.0, 0.0, 1.0]), PHYS)
    assert np.isnan(f.net_z_m)
    assert f.land_depth_m < 0
    assert classify_features(f) == "net"


@pytest.mark.parametrize("profile", [p for p in SHOT_PROFILES if not p.startswith("serve")])
def test_each_synthetic_type(profile):
    """合成の 1 本のショットは、どの種類も（ほとんど）正しく判定される。"""
    rng = np.random.default_rng(3)
    want = SHOT_PROFILES[profile].shot_type
    got = []
    for _ in range(8):
        s = make_typed_shot(profile, rng, PHYS, side="h" if rng.uniform() < 0.5 else "o")
        got.append(classify_features(features_from_trajectory(s.p0, s.v0, PHYS)))
    assert got.count(want) >= 7, got


def test_first_shot_is_serve():
    f = ShotFeatures(30.0, 45.0, 1.0, 2.5, 6.0, 3.0, 6.0, first_in_rally=True)
    assert classify_features(f) == "serve"
    f.first_in_rally = False
    assert classify_features(f) == "lob"


def test_first_shot_from_high_or_downward_is_not_a_serve():
    """ラリーの最初でも、頭より上から打ったショット・下向きのショットはサーブではない（見落としの後・球出し）。"""
    smash = ShotFeatures(60.0, -8.0, 2.6, 5.0, 2.6, 1.8, 4.0, first_in_rally=True)
    assert classify_features(smash) == "smash"
    push = ShotFeatures(18.0, -2.0, 1.7, 1.5, 1.7, 1.6, 4.0, first_in_rally=True)
    assert classify_features(push) == "push"


def test_flat_shots_are_drive_or_push():
    """平らな球：コートの中ほどからなら遅くてもドライブ、高い打点から深く飛んでもクリアにしない、ネットの近くならプッシュ。"""
    assert classify_features(ShotFeatures(17.0, 15.0, 0.9, 3.5, 2.0, 1.8, 3.5)) == "drive"
    assert classify_features(ShotFeatures(27.0, 1.0, 2.2, 4.0, 2.2, 1.9, 4.5)) == "drive"
    assert classify_features(ShotFeatures(25.0, 0.0, 2.1, 1.7, 2.1, 1.9, 5.6)) == "push"
    assert classify_features(ShotFeatures(26.3, 6.1, 1.8, 1.85, 1.93, 1.84, 6.5)) == "drive"   # エンドラインの近くまで伸びる
    assert classify_features(ShotFeatures(28.0, 20.0, 2.1, 5.5, 5.0, 4.5, 5.6)) == "clear"


def test_low_lobs_and_nets_before_the_short_service_line():
    """26° から上げて深く飛ぶ低いロブはロブ、ショートサービスライン（1.98 m）の手前に落ちる球はネット（S49）。"""
    assert classify_features(ShotFeatures(18.1, 27.0, 1.23, 1.17, 2.64, 1.64, 6.14)) == "lob"
    assert classify_features(ShotFeatures(29.6, 26.3, 0.69, 2.72, 2.81, 1.9, 6.86)) == "lob"
    # 実動画の仮のラベルのドライブ（22.7° で上げて、4 m あまりに落ちる）はドライブのまま
    assert classify_features(ShotFeatures(26.7, 22.7, 0.56, 4.74, 2.15, 1.8, 4.21)) == "drive"
    # 仮のラベルでドライブの 25.1° の球（IMG_5287 56.5 秒）は、S55 で 23° からロブにしたのでロブになる
    # （同じ範囲の仮のラベルのロブ 3 本が直るのと引きかえ）
    assert classify_features(ShotFeatures(21.5, 25.1, 0.91, 3.73, 2.42, 1.9, 4.14)) == "lob"
    assert classify_features(ShotFeatures(7.5, 26.4, 1.35, 1.99, 1.78, 1.66, 1.88)) == "net"
    assert classify_features(ShotFeatures(9.9, 51.2, 0.78, 2.17, 2.44, 2.31, 1.79)) == "net"
    # ショートサービスラインを越えて落ちる平らな球はプッシュのまま
    assert classify_features(ShotFeatures(12.0, 5.0, 1.6, 1.5, 1.7, 1.6, 2.1)) == "push"


def test_high_lifts_from_just_below_the_head_are_clears():
    """頭のすぐ下（1.7〜1.95 m）から高く深く上げる球はクリア、それより低い打点ならロブのまま（S50）。"""
    # あいまいな範囲の合成でロブになっていたクリア（打点 1.80〜1.94 m）
    assert classify_features(ShotFeatures(37.1, 34.1, 1.87, 4.99, 5.37, 4.33, 5.74)) == "clear"
    assert classify_features(ShotFeatures(36.9, 16.1, 1.82, 4.70, 3.11, 2.72, 6.06)) == "clear"
    # 実動画の仮のラベルのロブ（打点 1.55 m）・合成のロブ（打点 1.5 m 以下）はロブのまま
    assert classify_features(ShotFeatures(33.9, 39.8, 1.55, 4.0, 5.50, 4.5, 7.31)) == "lob"
    assert classify_features(ShotFeatures(18.1, 27.0, 1.23, 1.17, 2.64, 1.64, 6.14)) == "lob"
    # 同じ打点でも、浅く落ちる・上がらない球はクリアにしない
    assert classify_features(ShotFeatures(26.7, 22.7, 1.85, 4.74, 2.65, 1.8, 3.2)) != "clear"


def test_low_lobs_from_23_deg_and_drops_from_just_below_the_head():
    """23° 以上で上げて深く落ちる低い打点の球はロブ、頭のすぐ下から浅く落とす球はドロップ（S55）。"""
    # あいまいな範囲の合成でドライブになっていたロブ（23.8°・25.2°）
    assert classify_features(ShotFeatures(15.42, 23.76, 1.37, 1.72, 2.35, 1.85, 4.86)) == "lob"
    assert classify_features(ShotFeatures(15.70, 25.18, 1.42, 0.95, 2.51, 1.71, 5.83)) == "lob"
    # 合成のドライブ（22° 未満）はドライブのまま
    assert classify_features(ShotFeatures(20.25, 20.87, 0.89, 2.58, 1.98, 1.56, 5.08)) == "drive"
    # あいまいな範囲の合成でドライブ・ネットになっていたドロップ（打点 1.82〜1.94 m、ネットから 3.6〜6.3 m）
    assert classify_features(ShotFeatures(34.84, 6.70, 1.82, 6.32, 2.11, 1.96, 3.47)) == "drop"
    assert classify_features(ShotFeatures(14.71, 14.21, 1.82, 3.62, 2.19, 1.95, 2.29)) == "drop"
    assert classify_features(ShotFeatures(10.0, 5.0, 1.90, 4.0, 1.95, 1.7, 1.2)) == "drop"
    # ネットの近く（3.1 m 以内）から打つ高い打点の球（プッシュ）・深く飛ぶ球・低い打点の短い球はドロップにしない
    assert classify_features(ShotFeatures(15.0, 0.0, 1.9, 1.5, 1.9, 1.7, 3.0)) == "push"
    assert classify_features(ShotFeatures(15.0, 0.0, 1.9, 2.9, 1.9, 1.7, 3.0)) == "push"
    assert classify_features(ShotFeatures(30.0, 5.0, 1.85, 4.0, 2.1, 1.9, 5.0)) == "drive"
    assert classify_features(ShotFeatures(8.0, 30.0, 1.2, 3.5, 2.0, 1.8, 1.0)) == "net"


def test_slow_smashes_from_32_or_deep_from_30_mps():
    """頭より上から下向きに 32 m/s 以上はスマッシュ、3.8 m より深く飛ぶ球は 30 m/s からスマッシュ（S53）。"""
    # あいまいな範囲の合成でドロップになっていた遅いスマッシュ（33 m/s・着地 2.9 m）
    assert classify_features(ShotFeatures(33.33, -5.87, 2.84, 5.76, 2.84, 1.75, 2.91)) == "smash"
    # 実動画の仮のラベルのスマッシュ（ほぼ水平・34 m/s で深く飛ぶ）で、前はドライブになっていたもの
    assert classify_features(ShotFeatures(33.76, 1.9, 2.20, 4.37, 2.25, 2.0, 4.97)) == "smash"
    # 深く飛ぶ 31 m/s はスマッシュ、浅く落ちる 31 m/s はドロップのまま
    assert classify_features(ShotFeatures(31.0, -4.0, 2.6, 5.0, 2.6, 1.8, 4.2)) == "smash"
    assert classify_features(ShotFeatures(31.0, -4.0, 2.6, 5.0, 2.6, 1.8, 2.4)) == "drop"
    # 深く飛ぶ球でも 28 m/s はスマッシュにしない
    assert classify_features(ShotFeatures(28.0, -1.0, 2.4, 5.0, 2.4, 1.9, 4.5)) != "smash"


def test_drill_feeds_are_not_serves_and_impossible_flights_stay_unknown():
    """前の打球からすぐ始まったラリーの最初はサーブにしない。相手が打ち返したのにネットを越えない軌道は unknown。"""
    v = np.array([15.0, 0.0, 15.0]) * 1.4
    lob = dict(hit_x_m=-2.5, hit_y_m=0.0, hit_z_m=1.0, v0_x_mps=v[0], v0_y_mps=v[1], v0_z_mps=v[2], side="h")
    short = dict(hit_x_m=2.0, hit_y_m=0.0, hit_z_m=1.0, v0_x_mps=-3.0, v0_y_mps=0.0, v0_z_mps=2.0, side="o")
    shots = [Shot(t_hit_s=0.0, rally_id=1, index_in_rally=1, **lob),
             Shot(t_hit_s=1.5, rally_id=1, index_in_rally=2, **short),
             Shot(t_hit_s=2.3, rally_id=1, index_in_rally=3, **lob),
             Shot(t_hit_s=4.8, rally_id=2, index_in_rally=1, **lob),
             Shot(t_hit_s=6.0, rally_id=2, index_in_rally=2, **short)]
    got = [s.shot_type for s in classify_shots(shots, PHYS)]
    assert got == ["serve", "unknown", "lob", "lob", "net"]


def test_classify_shots_keeps_given_types(tmp_path):
    """種類の決まったショットはそのまま、打点・速度のないショットは unknown のまま。CSV に書いて読める。"""
    rally = make_rally(np.random.default_rng(5), PHYS, n_shots=6)
    truth = rally.to_shots(phys=PHYS)
    blank = [Shot(**{**s.__dict__, "shot_type": "unknown"}) for s in truth]
    blank.append(Shot(t_hit_s=99.0))
    got = classify_shots(blank, PHYS)
    assert [s.shot_type for s in got[:-1]] == [s.shot_type for s in truth]
    assert got[-1].shot_type == "unknown"
    assert blank[0].shot_type == "unknown"  # 元の列は変えない
    kept = classify_shots([Shot(**{**truth[1].__dict__, "shot_type": "drop"})], PHYS)
    assert kept[0].shot_type == "drop"
    assert classify_shots(kept, PHYS, overwrite=True)[0].shot_type == truth[1].shot_type
    path = write_shots(tmp_path / "shots.csv", got)
    assert [s.shot_type for s in read_shots(path)] == [s.shot_type for s in got]


def test_shot_features_uses_index_in_rally():
    s = make_rally(np.random.default_rng(1), PHYS, n_shots=3).to_shots(phys=PHYS)
    assert shot_features(s[0], PHYS).first_in_rally
    assert not shot_features(s[1], PHYS).first_in_rally
    assert shot_features(Shot(t_hit_s=0.0)) is None


def test_confusion_matrix_and_scores():
    m = confusion_matrix(["smash", "smash", "drop", "net"], ["smash", "drop", "drop", "unknown"])
    assert m.loc["smash", "smash"] == 1 and m.loc["smash", "drop"] == 1 and m.loc["net", "unknown"] == 1
    sc = scores(m)
    assert sc["n"] == 4 and sc["accuracy"] == pytest.approx(0.5)
    assert sc["by_type"]["drop"]["precision"] == pytest.approx(0.5)
    assert sc["by_type"]["smash"]["recall"] == pytest.approx(0.5)
    assert sc["by_type"]["clear"]["recall"] is None
    assert mistakes(m)[0][2] == 1


def test_truth_benchmark():
    """正解の軌道からは、ほぼすべて正しく判定される。"""
    r = truth_benchmark(15, seed=4, phys=PHYS)
    assert r["scores"]["n"] > 50
    assert r["scores"]["accuracy"] > 0.97


def test_fitted_benchmark():
    """観測して当てはめた軌道からも、大半は正しく判定される（30 fps・打球音あり・2 ラリー）。"""
    r = synthetic_benchmark(2, 30.0, seed=1, hits="audio", phys=PHYS)
    assert r["scores"]["n"] >= 6
    assert r["scores"]["accuracy"] > 0.75
