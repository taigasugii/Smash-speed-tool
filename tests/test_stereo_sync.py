"""2 台の時刻合わせの部品（smash_speed.stereo_sync の ``robust_line``・``despike``・``fit_audio_sync``）のテスト（ROADMAP M6）。

``test_stereo_truth.py`` は合成の 2 台の撮影全体で確かめている。ここでは、外れ値・点の少なさで黙って時刻がずれる部品を確かめる。
"""

import numpy as np
import pytest

from smash_speed.stereo_sync import despike, fit_audio_sync, robust_line


def test_robust_line_ignores_outliers():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 600, 40)
    y = 0.25 + 2e-5 * t + rng.normal(0, 0.001, len(t))
    y[[3, 17, 30]] += [0.5, -0.4, 0.3]          # 取り違えた音の組
    a, b, sd = robust_line(t, y)
    assert a == pytest.approx(0.25, abs=0.002)
    assert b == pytest.approx(2e-5, abs=3e-6)
    assert sd == pytest.approx(0.001, rel=0.5)  # 外れ値はばらつきに入らない


def test_robust_line_short_span_or_few_points_uses_the_median():
    # 時間の幅が min_span_s より短い・点が min_n より少ないと、傾きは 0 で中央値
    t = np.linspace(0, 30, 10)
    y = 0.1 + 1e-3 * t
    a, b, _ = robust_line(t, y)
    assert b == 0.0 and a == pytest.approx(np.median(y))
    a, b, _ = robust_line(np.array([0.0, 100, 200]), np.array([0.1, 0.2, 0.3]))
    assert b == 0.0 and a == pytest.approx(0.2)


def test_robust_line_empty_and_single():
    a, b, sd = robust_line(np.array([]), np.array([]))
    assert (a, b) == (0.0, 0.0) and np.isnan(sd)
    a, b, sd = robust_line(np.array([5.0]), np.array([0.3]))
    assert (a, b) == (0.3, 0.0) and np.isnan(sd)


def test_fit_audio_sync_skips_pairs_without_delay():
    # 届くまでの時間の差が分からない組（NaN）は使わない
    t = np.linspace(0, 300, 12)
    pairs = [(float(x), 0.5 + 0.01, 1.0) for x in t]
    dd = np.full(len(t), 0.01)
    dd[[2, 5]] = np.nan
    model, sd, n = fit_audio_sync(pairs, dd)
    assert n == 10
    assert model.offset_s == pytest.approx(0.5) and model.drift == pytest.approx(0.0)
    model, sd, n = fit_audio_sync([])
    assert n == 0 and np.isnan(sd)


def test_despike_removes_a_single_jump_and_keeps_fast_smooth_motion():
    t = np.arange(20) / 30.0
    uv = np.column_stack([np.linspace(0, 950, 20), np.full(20, 300.0)])   # 1 コマ 50 px の速い動き
    keep = despike(t, uv)
    assert keep.all()
    spiked = uv.copy()
    spiked[8] = [100.0, 900.0]                  # 別の物の検出
    keep = despike(t, spiked)
    assert np.flatnonzero(~keep).tolist() == [8]


def test_despike_does_not_judge_across_a_gap_or_the_ends():
    t = np.r_[np.arange(10), np.arange(15, 25)] / 30.0
    uv = np.column_stack([np.r_[np.full(10, 100.0), np.full(10, 600.0)], np.full(20, 300.0)])
    uv[9] = [400.0, 300.0]                      # 途切れの直前の点は、後ろが離れていても比べない
    uv[0] = [900.0, 900.0]                      # 端の点は比べない
    keep = despike(t, uv)
    assert keep.all()
    assert despike(t[:2], uv[:2]).all()
