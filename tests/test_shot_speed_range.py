"""ショットの一覧の初速の範囲（``shot_speed_range``、I8b）。"""

from dataclasses import replace

import numpy as np
import pytest

from smash_speed.config import load_config
from smash_speed.physics import MPS_TO_KMH, FitOptions, PhysicsParams
from smash_speed.shot_fit import ShotPriors, fit_shots, shot_fits_to_shots
from smash_speed.shot_speed_range import HALF_RANGE, log_half_range, speed_clues, speed_ranges
from smash_speed.synth_rally import make_rally, named_rally_camera, observe_rally

CFG = load_config()
PHYS = PhysicsParams.from_config(CFG)


@pytest.fixture(scope="module")
def rally_fits():
    rng = np.random.default_rng(12)
    cam = named_rally_camera("corner", CFG)
    rally = make_rally(rng, PHYS, n_shots=4)
    det = observe_rally(rally, cam, 30.0, PHYS, rng, noise_px=1.5, dropout=0.1)
    seg = rally.segments
    feet = [s.p0[:2] + rng.normal(0, 0.3, 2) for s in seg]
    fits = fit_shots(det, [s.t_hit for s in seg], cam, PHYS, [s.side for s in seg], FitOptions.from_config(CFG),
                     hitter_xy=feet, **ShotPriors().fit_kwargs())
    return seg, fits


def test_range_grows_with_each_clue():
    base = {"join_m": 0.2, "hit_m": 0.1, "free": 0.05}
    h = log_half_range(base)
    assert HALF_RANGE[0] <= h <= HALF_RANGE[1]
    for k in base:
        assert log_half_range({**base, k: base[k] * 3}) > h
    # 測れない手がかりは、良いとも悪いともみない
    assert log_half_range({**base, "join_m": 0.05}) < log_half_range({**base, "join_m": np.nan}) \
        < log_half_range({**base, "join_m": 2.0})


def test_shots_carry_a_range_that_holds_the_true_speed(rally_fits):
    seg, fits = rally_fits
    shots = shot_fits_to_shots(fits, PHYS)
    for g, s, sf in zip(seg, shots, fits):
        assert s.speed_ci_low_kmh < s.speed_kmh < s.speed_ci_high_kmh
        assert s.speed_ci_low_kmh <= g.speed0 * MPS_TO_KMH <= s.speed_ci_high_kmh
        # 当てはめだけの範囲（平面と打点を決めたまま）より狭くはならない
        assert s.speed_ci_high_kmh - s.speed_ci_low_kmh >= (sf.fit.speed0_ci[1] - sf.fit.speed0_ci[0]) * MPS_TO_KMH
        assert 0.0 <= s.confidence <= 1.0


def test_a_shot_that_does_not_join_gets_a_wider_range(rally_fits):
    _, fits = rally_fits
    good = speed_ranges(fits, PHYS)[2]
    # 1 つ前のショットの当てはめが 1.5 m ずれていたら（つなぎ目が合わない）
    moved = replace(fits[1], fit=replace(fits[1].fit, p0=fits[1].fit.p0 + np.array([0.0, 1.5, 0.0])))
    bad = speed_ranges([fits[0], moved, *fits[2:]], PHYS)[2]
    assert bad[1] - bad[0] > 1.3 * (good[1] - good[0])


def test_no_previous_shot_and_no_ci(rally_fits):
    _, fits = rally_fits
    assert np.isnan(speed_clues(None, fits[0], PHYS)["join_m"])
    none = replace(fits[1], fit=replace(fits[1].fit, speed0_ci=None))
    assert speed_ranges([none], PHYS) == [None]
    assert speed_ranges([replace(fits[1], fit=None)], PHYS) == [None]
