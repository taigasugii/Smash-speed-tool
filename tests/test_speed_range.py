"""初速の 95% の範囲と確かさ（speed_range.py）。"""

import math

import numpy as np
import pytest

from smash_speed.config import load_config
from smash_speed.physics import PhysicsParams
from smash_speed.shot_fit import synthetic_benchmark
from smash_speed.speed_range import MAX_RMS_PX, Z_TABLE, confidence_of, fit_range, range_of, relative_sigma

K = PhysicsParams.from_config(load_config()).k


def test_each_cause_widens_the_range():
    base = relative_sigma(40.0, 0.4, 3.0, 1.5, K)
    assert relative_sigma(40.0, 4.0, 3.0, 1.5, K) > base          # 当てはめの誤差
    assert relative_sigma(80.0, 0.8, 3.0, 1.5, K) > base          # 速い球（打った時刻の誤差）
    assert relative_sigma(40.0, 0.4, 7.0, 1.5, K) > base          # 遠くまで見えていた球（落ちる速さ）
    assert relative_sigma(40.0, 0.4, 3.0, 6.0, K) > base          # 画像の上のずれ
    assert relative_sigma(40.0, 0.4, 3.0, 3.0, K, 3840) == pytest.approx(base)     # 4K の 3 px は、横 1920 の 1.5 px と同じ


def test_missing_or_broken_numbers_give_a_wide_range():
    base = relative_sigma(40.0, 0.4, 3.0, 1.5, K)
    for s in (relative_sigma(40.0, None, 3.0, 1.5, K), relative_sigma(40.0, math.nan, 3.0, 1.5, K),
              relative_sigma(40.0, 0.4, 3.0, math.inf, K)):
        assert math.isfinite(s) and s > 5 * base and confidence_of(s) < 0.2
    assert relative_sigma(40.0, 0.4, 3.0, 1e9, K) == relative_sigma(40.0, 0.4, 3.0, MAX_RMS_PX, K)


def test_range_and_confidence_follow_sigma():
    lo, hi = range_of(200.0, 0.05)
    assert lo < 200 < hi and lo * hi == pytest.approx(200.0**2)
    assert range_of(200.0, 0.2) is not None and range_of(200.0, 0.3) is None        # 広すぎる範囲は出さない
    c = [confidence_of(s) for s in (0.03, 0.06, 0.12, 0.3)]
    assert c == sorted(c, reverse=True) and 0 < c[-1] < 0.3 and 0.7 < c[0] <= 0.95
    assert list(Z_TABLE) == sorted(Z_TABLE)


def test_fit_range_needs_a_fit_and_observations():
    assert fit_range(None, None, None) is None


def test_shots_carry_the_wider_range():
    """ショットの一覧の範囲は、条件の正しい合成ラリーの初速をほぼ全部含む（前の当てはめだけの幅では 3 割ほど）。"""
    cfg = load_config()
    r = synthetic_benchmark(2, 60.0, 3, hits="audio", backend="batch", keep_shots=True, cfg=cfg)["rows"]
    assert r["shot"].map(lambda s: s.speed_ci_low_kmh is None).all()       # 範囲を頼まない当てはめには付けない
    from smash_speed import shot_fit
    from smash_speed.physics import FitOptions
    from smash_speed.synth_rally import make_rally, observe_rally, rally_camera

    phys, cam = PhysicsParams.from_config(cfg), rally_camera(cfg)
    rally = make_rally(np.random.default_rng(5), phys, n_shots=6)
    det = observe_rally(rally, cam, 60.0, phys, np.random.default_rng(6))
    s = rally.segments
    fits = shot_fit.fit_shots(det, [x.t_hit for x in s], cam, phys, [x.side for x in s], FitOptions.from_config(cfg), backend="batch")
    shots = shot_fit.shot_fits_to_shots(fits, phys)
    got = [(a.speed_ci_low_kmh <= b.speed0 * 3.6 <= a.speed_ci_high_kmh, 0 < a.confidence < 1) for a, b in zip(shots, s)]
    assert len(got) == 6 and sum(x for x, _ in got) >= 5 and all(y for _, y in got)
