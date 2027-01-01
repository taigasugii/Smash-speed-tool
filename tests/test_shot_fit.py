"""ショットごとの軌道と初速（shot_fit.py）のテスト。"""

import numpy as np
import pandas as pd
import pytest

from smash_speed.config import load_config
from smash_speed.physics import MPS_TO_KMH, FitOptions, PhysicsParams
from smash_speed.shot_fit import (audio_hit_times, fit_shots, joint_hit_points, refine_hit_times, shot_fits_to_shots,
                                  split_observations)
from smash_speed.shots import read_shots, write_shots
from smash_speed.synth_rally import make_rally, observe_rally, rally_camera

PHYS = PhysicsParams()


@pytest.fixture(scope="module")
def cam():
    return rally_camera(load_config())


@pytest.fixture(scope="module")
def rally_fit(cam):
    """60 fps の合成ラリー（6 本まで）を、正解から 6 ms ずらした打球の時刻で当てはめた結果。"""
    rally = make_rally(np.random.default_rng(11), PHYS, n_shots=6)
    det = observe_rally(rally, cam, 60.0, PHYS, np.random.default_rng(2))
    t_hits = [s.t_hit + 0.006 for s in rally.segments]
    fits = fit_shots(det, t_hits, cam, PHYS, [s.side for s in rally.segments], FitOptions(refine_plane=True))
    return rally, det, fits


def test_speed_of_every_shot_type(rally_fit):
    """山なり・遅いショットも、初速が正解に近い（打球の時刻のずれは前後の軌道が交わる時刻で直す）。"""
    rally, _, fits = rally_fit
    assert len(fits) == len(rally.segments)
    errs = []
    for s, sf in zip(rally.segments, fits):
        assert sf.fit is not None, sf.message
        errs.append(abs(sf.speed_kmh / (s.speed0 * MPS_TO_KMH) - 1))
    assert np.mean(errs) < 0.05
    assert max(errs) < 0.12
    # 2 本目からは、時刻を直して 2 ms 以内に戻る（1 本目のサーブは前の軌道がないので直せない）。
    # 遅いショット（36 km/h 未満）は交わる時刻がはっきりしないが、時刻のずれが初速にほとんど効かない
    for s, sf in zip(rally.segments[1:], fits[1:]):
        assert abs(sf.t_hit - s.t_hit) < (0.002 if s.speed0 > 10 else 0.006)


def test_hit_points_and_confidence_interval(rally_fit):
    """つないだ打点が正解の近くにあり、初速の信頼区間が出る。"""
    rally, _, fits = rally_fit
    for s, sf in zip(rally.segments, fits):
        assert np.linalg.norm(sf.fit.p0 - s.p0) < 0.8
        assert sf.fit.speed0_ci is not None
        lo, hi = sf.fit.speed0_ci
        assert lo < sf.fit.speed0 < hi


def test_shots_csv_from_fits(rally_fit, tmp_path):
    """当てはめの結果を shots.csv の形で書いて読める。最後のショットの着地点は正解の近く。"""
    rally, _, fits = rally_fit
    shots = shot_fits_to_shots(fits, PHYS)
    path = write_shots(tmp_path / "shots.csv", shots)
    back = read_shots(path)
    assert len(back) == len(rally.segments)
    for s, b in zip(rally.segments, back):
        assert b.side == s.side
        assert b.speed_ci_low_kmh < b.speed_kmh < b.speed_ci_high_kmh
        assert 0.0 <= b.confidence <= 1.0
    last = back[-1]
    assert np.hypot(last.land_x_m - rally.segments[-1].landing_xy[0],
                    last.land_y_m - rally.segments[-1].landing_xy[1]) < 0.5


def test_refine_hit_times_moves_toward_crossing(rally_fit, cam):
    """当てはめた前後の軌道から、ずらした時刻をもとに戻す（遅いショットは交わる時刻がはっきりしないので除く）。"""
    rally, _, fits = rally_fit
    for sf in fits:
        sf.t_hit += 0.01
        sf.t_end += 0.01
    try:
        t_new = refine_hit_times(fits, cam, PHYS)
    finally:
        for sf in fits:
            sf.t_hit -= 0.01
            sf.t_end -= 0.01
    fast = [(s, t) for s, t in zip(rally.segments[1:], t_new[1:]) if s.speed0 > 10]
    assert len(fast) >= 2
    for s, t in fast:
        assert abs(t - s.t_hit) < 0.003


def test_refine_hit_times_skips_discarded_fits(rally_fit, cam):
    """ずれが捨てる境目（``max_rms_px``）を超える当てはめは、となりの打った時刻の手がかりにしない（ROADMAP v2 の I2）。"""
    import dataclasses

    rally, _, fits = rally_fit
    shifted = [dataclasses.replace(sf, t_hit=sf.t_hit + 0.01, t_end=sf.t_end + 0.01) for sf in fits]
    moved = refine_hit_times(shifted, cam, PHYS, max_rms_px=50.0)
    assert moved == refine_hit_times(shifted, cam, PHYS)
    k = next(i for i, s in enumerate(rally.segments[1:], 1) if s.speed0 > 10 and abs(moved[i] - shifted[i].t_hit) > 1e-4)
    bad = dataclasses.replace(shifted[k], fit=dataclasses.replace(shifted[k].fit, rms_px=60.0))
    out = refine_hit_times(shifted[:k] + [bad] + shifted[k + 1:], cam, PHYS, max_rms_px=50.0)
    assert out[k] == shifted[k].t_hit                 # 捨てるショットの打った時刻は、前の軌道から直さない
    if k + 1 < len(fits):
        assert out[k + 1] == shifted[k + 1].t_hit     # 次のショットの打った時刻も、捨てるショットの軌道から直さない
    assert all(out[i] == moved[i] for i in range(len(fits)) if i not in (k, k + 1))


def test_refine_hit_times_reaches_across_an_unseen_gap(rally_fit, cam):
    """シャトルの見えない切れ目の中の打球は、±0.03 秒より遠い交わる時刻まで直す。見えている所の打球は ±0.03 秒まで（S30）。"""
    import dataclasses

    from smash_speed.shot_fit import cut_observations

    rally, _, fits = rally_fit
    k = next(i for i, s in enumerate(rally.segments[1:], 1) if s.speed0 > 20)
    t_true = rally.segments[k].t_hit
    # 軌道から出した時刻が 45 ms 早い（切れ目の打球 ``track_gap`` は前後の 2 次式が近づく所なので、数十 ms ずれる）
    early = [dataclasses.replace(sf, t_hit=sf.t_hit - 0.045) if i == k else sf for i, sf in enumerate(fits)]
    seen = refine_hit_times(early, cam, PHYS)
    assert abs(seen[k] - early[k].t_hit) <= 0.03 + 1e-6          # 見えている所では大きく動かさない
    # 打った前 0.15 秒・後 0.1 秒にシャトルが見えない
    prev, cur = early[k - 1], early[k]
    gap = list(early)
    gap[k - 1] = dataclasses.replace(prev, obs=cut_observations(prev.obs, -np.inf, t_true - 0.15))
    gap[k] = dataclasses.replace(cur, obs=cut_observations(cur.obs, t_true + 0.1, np.inf))
    # 短い切れ目（30 fps で 1〜2 コマ）では広げない
    short = list(early)
    short[k - 1] = dataclasses.replace(prev, obs=cut_observations(prev.obs, -np.inf, t_true - 0.06))
    short[k] = dataclasses.replace(cur, obs=cut_observations(cur.obs, t_true + 0.03, np.inf))
    assert abs(refine_hit_times(short, cam, PHYS)[k] - early[k].t_hit) <= 0.03 + 1e-6
    assert abs(refine_hit_times(gap, cam, PHYS)[k] - t_true) < 0.003
    old = refine_hit_times(gap, cam, PHYS, gap_shift_s=0.0)[k]   # 前の形：±0.03 秒まで
    assert abs(old - early[k].t_hit) <= 0.03 + 1e-6 and abs(old - t_true) > 0.01


def test_refine_hit_times_does_not_jump_to_a_near_miss_in_a_gap(rally_fit, cam):
    """切れ目の中でも、軌道が離れたまま近づいただけの所へは、当てはめのずれが大きくても ±0.03 秒より遠く動かさない。"""
    import dataclasses

    from smash_speed.shot_fit import crossing_time, cut_observations

    rally, _, fits = rally_fit
    k = next(i for i, s in enumerate(rally.segments[1:], 1) if s.speed0 > 20)
    t_true = rally.segments[k].t_hit
    prev, cur = fits[k - 1], fits[k]

    def case(off_m: float, rms_px: float) -> tuple[list, float, float]:
        """次のショットの軌道をコートの長い向きに ``off_m`` ずらし（交わらなくする）、当てはめのずれを ``rms_px`` にした、45 ms 早い打球。"""
        f = [dataclasses.replace(prev.fit, rms_px=rms_px),
             dataclasses.replace(cur.fit, rms_px=rms_px, p0=cur.fit.p0 + np.array([off_m, 0.0, 0.0]))]
        out = list(fits)
        out[k - 1] = dataclasses.replace(prev, fit=f[0], obs=cut_observations(prev.obs, -np.inf, t_true - 0.15))
        out[k] = dataclasses.replace(cur, fit=f[1], t_hit=t_true - 0.045,
                                     obs=cut_observations(cur.obs, t_true + 0.1, np.inf))
        t, d = crossing_time(*f, cam, PHYS, t_true - 0.145, t_true + 0.055)
        return out, t, d

    apart, t, d = case(-0.4, 6.0)
    assert 6.0 < d < 3 * (6.0 + 6.0) and abs(t - apart[k].t_hit) > 0.03    # 前の決まりなら動かしていた
    assert abs(refine_hit_times(apart, cam, PHYS)[k] - apart[k].t_hit) <= 0.03 + 1e-6
    meet, t, d = case(0.0, 6.0)                                            # 本当に交わっていれば、ずれが大きくても動かす
    assert d <= 6.0
    assert abs(refine_hit_times(meet, cam, PHYS)[k] - t_true) < 0.003


def test_audio_hit_times_subtract_the_sound_delay(rally_fit, cam):
    """打球音の時刻から、打点からカメラまでの音の遅れを引いた時刻にする。交わる時刻と近ければそのまま。"""
    rally, _, fits = rally_fit
    segs = rally.segments
    t_audio = [s.t_hit + float(np.linalg.norm(cam.center - s.p0)) / 343.0 for s in segs]
    # 交わる時刻が 10 ms ずれていたら、打球音の時刻に直す（打点の位置の誤差 0.8 m は 2.3 ms）
    out = audio_hit_times(fits, t_audio, cam, PHYS, [s.t_hit + 0.01 for s in segs])
    for s, t in zip(segs, out):
        assert abs(t - s.t_hit) < 0.003
    # 交わる時刻と 4 ms 以内で合っていれば、交わる時刻のまま。打球音のないショットもそのまま
    near = [s.t_hit + 0.001 for s in segs]
    assert audio_hit_times(fits, t_audio, cam, PHYS, near) == near
    far = [s.t_hit + 0.01 for s in segs]
    assert audio_hit_times(fits, [None] * len(segs), cam, PHYS, far) == far


def test_fit_shots_with_audio_times_recover_a_late_hit_time(cam):
    """打球の時刻が 1 コマ遅れていても（実動画で打点の前後の検出が抜けた所）、打球音があれば初速が合う。"""
    rally = make_rally(np.random.default_rng(5), PHYS, n_shots=3)
    det = observe_rally(rally, cam, 30.0, PHYS, np.random.default_rng(3))
    segs = rally.segments
    t_late = [s.t_hit + 0.02 for s in segs]
    t_audio = [s.t_hit + float(np.linalg.norm(cam.center - s.p0)) / 343.0 for s in segs]
    opts = FitOptions(refine_plane=True, ci_method="none")
    fits = fit_shots(det, t_late, cam, PHYS, [s.side for s in segs], opts, refine_times=False, t_audio=t_audio)
    for s, sf in zip(segs, fits):
        assert abs(sf.t_hit - s.t_hit) < 0.003
        assert abs(sf.speed_kmh / (s.speed0 * MPS_TO_KMH) - 1) < 0.1


def test_split_observations_and_too_few_frames(cam):
    """打球の時刻で観測を分け、打球の前後 margin は使わない。コマが足りない飛行は当てはめない。"""
    t = np.arange(0.0, 1.0, 0.01)
    det = pd.DataFrame({"timestamp": t, "x_px": 100 + 50 * t, "y_px": 500 - 10 * t, "visible": 1})
    det.loc[5, "visible"] = 0
    obs = split_observations(det, cam, [0.0, 0.5], margin_s=0.02)
    assert obs[0].t.min() > 0.02 and obs[0].t.max() <= 0.48 + 1e-9
    assert obs[1].t.min() > 0.52 and len(obs[1].t) == 47
    assert len(obs[0].t) == 45  # 0.03〜0.48 の 46 コマから見えない 1 コマを除く
    fits = fit_shots(det, [0.0, 0.95], cam, PHYS, min_obs=5, n_rounds=0, opts=FitOptions(ci_method="none"))
    assert fits[1].fit is None and "コマ" in fits[1].message
    assert shot_fits_to_shots(fits[1:], PHYS)[0].speed_kmh is None


def test_parallel_fits_give_the_same_result(cam):
    """ショットごとの当てはめを別々のプロセスで並べても、1 つずつ計算したときと同じ結果になる。"""
    rally = make_rally(np.random.default_rng(4), PHYS, n_shots=3)
    det = observe_rally(rally, cam, 30.0, PHYS, np.random.default_rng(0))
    t_hits = [s.t_hit for s in rally.segments]
    sides = [s.side for s in rally.segments]
    opts = FitOptions(refine_plane=True)
    one = fit_shots(det, t_hits, cam, PHYS, sides, opts)
    two = fit_shots(det, t_hits, cam, PHYS, sides, opts, workers=2)
    assert [f.speed_kmh for f in two] == [f.speed_kmh for f in one]
    assert all(f.fit is not None and f.fit.speed0_ci is not None for f in two)
    # 打点をつないだ後もずれが大きいショットは、信頼区間つきの当てはめ直しをしない
    loose = fit_shots(det, t_hits, cam, PHYS, sides, opts, max_rms_px=0.0)
    assert all(f.fit is not None and f.fit.speed0_ci is None for f in loose)


def test_joint_hit_points_use_hitter_feet(rally_fit):
    """足元から離れた打点は捨て、どちらも捨てたら足元の真上にする。足元に近い打点はそのまま（ROADMAP D3c）。"""
    rally, _, fits = rally_fit
    plain = joint_hit_points(fits, PHYS)
    near = joint_hit_points(fits, PHYS, feet=[None if p is None else p[:2] + 0.3 for p in plain[:-1]])
    for a, b in zip(plain[:-1], near[:-1]):
        assert a is not None and np.allclose(a, b)
    far = [s.p0[:2] + np.array([0.0, 6.0]) for s in rally.segments]
    moved = joint_hit_points(fits, PHYS, feet=far)
    for p, f in zip(moved[:-1], far):
        assert np.allclose(p[:2], f) and 0.3 <= p[2] <= 3.5


def test_hitter_feet_keep_speeds_and_pull_hit_points(cam):
    """打つ人の足元を渡しても初速は正解に近いまま。打点は足元の近くに出る。"""
    rally = make_rally(np.random.default_rng(4), PHYS, n_shots=5)
    det = observe_rally(rally, cam, 30.0, PHYS, np.random.default_rng(0))
    segs = rally.segments
    feet = [s.p0[:2] + np.random.default_rng(k).normal(0.0, 0.3, 2) for k, s in enumerate(segs)]
    fits = fit_shots(det, [s.t_hit for s in segs], cam, PHYS, [s.side for s in segs],
                     FitOptions(refine_plane=True, ci_method="none"), hitter_xy=feet)
    errs = [abs(sf.speed_kmh / (s.speed0 * MPS_TO_KMH) - 1) for s, sf in zip(segs, fits) if sf.fit is not None]
    assert len(errs) >= len(segs) - 1 and np.mean(errs) < 0.05
    gaps = [np.hypot(*(sf.fit.p0[:2] - f)) for sf, f in zip(fits, feet) if sf.fit is not None]
    assert np.median(gaps) < 1.0


def test_worker_pool_is_reused_with_single_thread_blas(monkeypatch):
    """``worker_pool`` の中では同じプロセスの組を使い回し、子のプロセスの行列計算は 1 スレッドにする（ROADMAP F3）。"""
    import os

    from smash_speed import shot_fit

    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    args = [("OPENBLAS_NUM_THREADS",)] * 3
    with shot_fit.worker_pool(2):
        ex = shot_fit._shared_pool[0]
        assert shot_fit._parallel_map(os.getenv, args, 2) == ["1"] * 3
        assert shot_fit._parallel_map(os.getenv, args, 2) == ["1"] * 3
        assert shot_fit._shared_pool[0] is ex
    assert not shot_fit._shared_pool
    # 親のプロセスの設定は元に戻す
    assert os.getenv("OPENBLAS_NUM_THREADS") is None
    # 1 つずつの計算は親のプロセスで行う
    assert shot_fit._parallel_map(os.getenv, args, 1) == [None] * 3


def test_broken_pool_falls_back_one_by_one(monkeypatch):
    """``worker_pool`` の組が壊れたら、新しい組を作らず 1 つずつ計算する（ラリーを並べて動かしているときのため。F3b）。"""
    import os
    from concurrent.futures.process import BrokenProcessPool

    from smash_speed import shot_fit

    class Broken:
        def map(self, *a):
            raise BrokenProcessPool("test")

        def submit(self, *a):
            raise BrokenProcessPool("test")

    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.setattr(shot_fit, "_shared_pool", [Broken(), 2])
    assert shot_fit.pool_active()
    args = [("OPENBLAS_NUM_THREADS",)] * 3
    assert shot_fit._parallel_map(os.getenv, args, 2) == [None] * 3   # 親のプロセスで計算した
    assert not shot_fit.pool_active() and shot_fit._shared_pool[0] is None
    assert shot_fit._parallel_map(os.getenv, args, 2) == [None] * 3


def test_parallel_grid_fits_match_initial_fit(cam):
    """格子の平面ごとに並べた当てはめ（``fit_shots`` の 1 段目）は、``initial_fit`` を 1 本ずつ動かしたときと同じ（F3b）。"""
    from smash_speed.shot_fit import initial_fit

    rally = make_rally(np.random.default_rng(4), PHYS, n_shots=3)
    det = observe_rally(rally, cam, 30.0, PHYS, np.random.default_rng(0))
    segs = rally.segments
    t_hits = [s.t_hit for s in segs]
    feet = [None, segs[1].p0[:2] + 0.2, None]
    opts = FitOptions(refine_plane=True, ci_method="none")
    fits = fit_shots(det, t_hits, cam, PHYS, [s.side for s in segs], opts, n_rounds=0, refine_times=False,
                     hitter_xy=feet, workers=2)
    for k, s in enumerate(segs):
        # ``fit_shots`` は打点の位置の目安を 2 乗のまま効かせる（``quadratic_priors``）ので、同じ設定で比べる
        one = initial_fit(fits[k].obs, fits[k].t_hit, s.side, PHYS,
                          FitOptions(refine_plane=True, ci_method="none", quadratic_priors=True), feet[k])
        assert np.array_equal(fits[k].fit.theta, one.theta)
        assert np.array_equal(fits[k].fit.plane.direction, one.plane.direction)


def test_foot_hit_times_move_a_late_hit_back_to_the_hitter(rally_fit):
    """打球音のないショットの遅れた打球の時刻を、軌道が打つ人の足元にいちばん近づく時刻へ戻す。"""
    from smash_speed.shot_fit import foot_hit_times

    rally, _, fits = rally_fit
    fast = [i for i, s in enumerate(rally.segments) if s.speed0 > 25 and fits[i].fit is not None]
    assert fast
    feet = [s.p0[:2] for s in rally.segments]
    late = [sf.t_hit + (0.09 if i in fast else 0.0) for i, sf in enumerate(fits)]     # 25 m/s でも 2 m 先
    none = [None] * len(fits)
    new = foot_hit_times(fits, feet, none, PHYS, late)
    for i, s in enumerate(rally.segments):
        if i in fast:
            assert abs(new[i] - s.t_hit) < 0.02
            assert abs(late[i] - s.t_hit) > 0.08
        else:
            assert new[i] == late[i]
    # 打球音のあるショット・足元のないショット・打点が足元に近いショットは動かさない
    assert foot_hit_times(fits, feet, [0.0] * len(fits), PHYS, late) == late
    assert foot_hit_times(fits, none, none, PHYS, late) == late
    on_time = [sf.t_hit for sf in fits]
    assert foot_hit_times(fits, feet, none, PHYS, on_time) == on_time



def test_cap_height_moves_along_the_camera_ray(cam):
    """最初のショットの打点の候補の高さを直すときは、カメラからの線に沿って動かし、画像の上の位置を変えない（S60）。"""
    from smash_speed.shot_fit import cap_height

    a = np.array([-2.0, 0.4, 1.35])
    up = cap_height(a, 1.15, cam, 3.0, 0.8)
    assert up[2] == pytest.approx(1.15)
    assert up[1] > a[1] + 0.3                        # 横のカメラ（y < 0 の側・高い所）から遠ざかる
    np.testing.assert_allclose(cam.project(up[None])[0], cam.project(a[None])[0], atol=1e-6)
    b = np.array([2.9, 2.6, 0.66])
    low = cap_height(b, 1.15, cam, 3.0, 0.8)
    assert low[2] == pytest.approx(0.8) and low[1] < b[1] - 0.2
    np.testing.assert_allclose(cam.project(low[None])[0], cam.project(b[None])[0], atol=1e-6)
    ok = np.array([2.0, 0.0, 1.0])
    assert np.array_equal(cap_height(ok, 1.15, cam, 3.0, 0.8), ok)
    # カメラがないとき・水平に動かしすぎるときは、上限は高さだけ、下限は使わない
    np.testing.assert_allclose(cap_height(a, 1.15), [-2.0, 0.4, 1.15])
    np.testing.assert_allclose(cap_height(a, 1.15, cam, 0.1, 0.8), [-2.0, 0.4, 1.15])
    assert np.array_equal(cap_height(b, 1.15, cam, 0.1, 0.8), b)
    assert np.array_equal(cap_height(b, 1.15), b)


def test_first_shot_hit_height_ceiling(cam):
    """ラリーの最初のショットの打点の目安は、高さの上限（``first_max_height_m``）より高くならない（ROADMAP v2 の J1）。

    サーブの打点（本当は 0.9〜1.1 m）より低い上限 0.5 m を与えると、つないだ打点（目安）の高さが 0.5 m になる。
    横のカメラは打点の高さがよく決まるので、当てはめの打点はほとんど動かない（観測が目安に勝つ）。2 本目からの打点は同じ。
    """
    rally = make_rally(np.random.default_rng(5), PHYS, n_shots=3)
    det = observe_rally(rally, cam, 60.0, PHYS, np.random.default_rng(4))
    t_hits, sides = [s.t_hit for s in rally.segments], [s.side for s in rally.segments]
    opts = FitOptions(refine_plane=True, ci_method="none")
    free = fit_shots(det, t_hits, cam, PHYS, sides, opts)
    low = fit_shots(det, t_hits, cam, PHYS, sides, opts, first_max_height_m=0.5)
    assert abs(free[0].hit_point[2] - rally.segments[0].p0[2]) < 0.4
    assert low[0].hit_point[2] == pytest.approx(0.5)
    assert low[0].fit.p0[2] <= free[0].fit.p0[2] + 1e-3
    assert abs(low[0].fit.p0[2] - rally.segments[0].p0[2]) < 0.2
    for a, b in zip(free[1:], low[1:]):
        np.testing.assert_allclose(b.hit_point, a.hit_point, atol=0.05)
