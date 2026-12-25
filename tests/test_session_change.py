"""1 回の練習の中の変化とばらつき（session_change.py）のテスト。"""

import numpy as np
import pandas as pd
import pytest

from smash_speed.rally_report import build_report
from smash_speed.session_change import (change_words, compare_ends, consistency_section, drill_change_words, drill_changes,
                                        launch_angle_deg, shot_consistency, spread)
from smash_speed.shots import Shot


def _shots(speeds, kind="smash", side="h", angle=-8.0, sd_angle=2.0, seed=0, ci=5.0, conf=0.7):
    rng = np.random.default_rng(seed)
    out = []
    for i, v in enumerate(speeds):
        a = np.radians(angle + rng.normal(0, sd_angle))
        ms = v / 3.6
        out.append(Shot(t_hit_s=10.0 * i, side=side, shot_type=kind, speed_kmh=float(v),
                        speed_ci_low_kmh=v - ci, speed_ci_high_kmh=v + ci, confidence=conf,
                        v0_x_mps=ms * np.cos(a), v0_y_mps=0.0, v0_z_mps=ms * np.sin(a)))
    return out


def test_no_change_is_rarely_called_a_change():
    rng = np.random.default_rng(1)
    hits = [compare_ends(range(45), rng.normal(200, 20, 45))["changed"] for _ in range(400)]
    assert np.mean(hits) < 0.08
    # いくつも比べるときは、全部を合わせて 5% ほど
    any_of_10 = [any(compare_ends(range(45), rng.normal(200, 20, 45), n_compare=10)["changed"] for _ in range(10))
                 for _ in range(100)]
    assert np.mean(any_of_10) < 0.12


def test_clear_drop_is_found_and_interval_covers_it():
    rng = np.random.default_rng(2)
    x = np.linspace(240, 180, 60) + rng.normal(0, 15, 60)
    c = compare_ends(range(60), x)
    assert c["changed"] and c["diff"] < 0 and c["lo"] <= -40 <= c["hi"]     # 3 分の 1 ずつの平均の差は 60 × 2/3 = 40
    assert "下がった" in change_words("初速", c, "上がった", "下がった", " km/h")


def test_order_of_rows_does_not_matter_and_outlier_is_tolerated():
    rng = np.random.default_rng(3)
    t, x = np.arange(60.0), np.linspace(240, 180, 60) + rng.normal(0, 10, 60)
    k = rng.permutation(60)
    assert compare_ends(t[k], x[k]) == pytest.approx(compare_ends(t, x))
    x[58] = 900.0
    assert compare_ends(t, x)["last"] < 200


def test_too_few_values_are_not_compared():
    assert compare_ends(range(14), range(14)) is None
    assert spread([1.0] * 7) is None
    assert consistency_section(_shots([200] * 5), {}) == ""


def test_constant_values_do_not_break():
    c = compare_ends(range(20), [0.6] * 20)
    assert not c["changed"] and c["detectable"] == 0
    assert "あまり変わらない" in change_words("打つ間隔", c, "", "", " 秒", 2)


def test_mostly_equal_integers_are_not_called_a_change():
    # 両端を除くと全部同じ値になる並び（揺れが 0 に見える）
    x = [4, 4, 4, 4, 9] + [4, 5, 4, 5, 4] + [5, 5, 5, 5, 2]
    assert not compare_ends(range(15), x)["changed"]
    rng = np.random.default_rng(6)
    hits = [compare_ends(range(30), rng.integers(3, 6, 30))["changed"] for _ in range(400)]
    assert np.mean(hits) < 0.08


def test_words_say_what_could_not_be_seen():
    rng = np.random.default_rng(4)
    w = change_words("初速", compare_ends(range(18), rng.normal(200, 30, 18)), "上", "下", " km/h")
    assert "変わったとは言えない" in w and "より大きい差だけ" in w


def test_shot_consistency_skips_bad_fits_and_noisy_types():
    good = _shots([200 + i % 7 for i in range(20)])
    bad = _shots([600.0] * 3) + _shots([200.0] * 3, ci=150.0, conf=0.2)
    net = _shots([20.0] * 20, kind="net")
    r = shot_consistency(good + bad + net)
    assert [(x["type"], x["n"]) for x in r] == [("smash", 20)]
    assert r[0]["angle"]["median"] == pytest.approx(-8, abs=1.5)
    assert launch_angle_deg(Shot(t_hit_s=0.0, side="h")) is None


def test_scattered_angle_is_not_shown():
    r = shot_consistency(_shots([60 + i % 5 for i in range(20)], kind="drop", sd_angle=60.0))
    assert r[0]["angle"] is None and r[0]["angle_change"] is None and r[0]["speed_change"] is not None


def test_report_has_the_section():
    html = build_report(_shots(list(np.linspace(250, 170, 30) + np.tile([-4, 4], 15))), [])
    assert "ばらつきと、始めから終わりへの変化" in html and "初速が、始めの" in html and "下がった" in html


def _drill(first, last, hits_first=10, hits_last=10, n=30, seed=5):
    rng = np.random.default_rng(seed)
    rows, ts, ns, t = [], [], [], 0.0
    for k in range(n):
        f = k / (n - 1)
        m = max(3, int(rng.poisson(hits_first + f * (hits_last - hits_first))))
        dt = np.maximum(rng.normal(first + f * (last - first), 0.05, m), 0.2)
        ts.append(t)
        ns.append(m + 1)
        for d in dt:
            rows.append((t, d))
            t += d
        t += 6.0
    return pd.DataFrame(rows, columns=["t", "dt"]), ts, ns


def test_drill_tempo_and_length_changes():
    words = " ".join(drill_change_words(drill_changes(*_drill(0.6, 0.75, 20, 6))))
    assert "長くなった（テンポが落ちた）" in words and "減った" in words
    words = " ".join(drill_change_words(drill_changes(*_drill(0.6, 0.6))))
    assert "た（テンポ" not in words and "増えた" not in words and "減った" not in words


def test_few_streaks_are_not_compared():
    words = drill_change_words(drill_changes(*_drill(0.6, 0.9, n=6)))
    assert len(words) == 1 and "少ない" in words[0]
    assert drill_changes(pd.DataFrame(columns=["t", "dt"]), [], []) == {"tempo": None, "streak_hits": None}
