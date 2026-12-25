"""ネットに当たって落ちた・別の物の検出が混ざった飛行の当てはめ（ROADMAP N6）。"""

import numpy as np
import pandas as pd
import pytest

from smash_speed.config import load_config
from smash_speed.physics import MPS_TO_KMH, FitOptions, Observations, PhysicsParams, simulate, simulate_until_ground
from smash_speed.shot_fit import clean_span, fit_shots, net_contact, net_time
from smash_speed.synth_rally import named_rally_camera

CFG = load_config()
PHYS = PhysicsParams.from_config(CFG)
FPS = 30.0


@pytest.fixture(scope="module")
def cam():
    return named_rally_camera("oblique", CFG)


def flight(cam, p0, v0, t0, t1, net=False):
    """打点 ``p0`` から ``t1`` までの、画像の上の点。``net`` なら x = 0 で止まって落ちる。"""
    tt = np.arange(0.0, t1 - t0, 0.001)
    pos = simulate(np.array(p0, float), np.array(v0, float), 0.0, tt, PHYS)[0]
    if net:
        k = int(np.argmax(pos[:, 0] * np.sign(v0[0]) > 0))
        tr = simulate_until_ground(pos[k], np.array([-0.3 * np.sign(v0[0]), 0.0, 0.0]), 0.0, PHYS, n_dense=100)
        tt, pos = np.r_[tt[:k], tt[k] + tr["t"]], np.vstack([pos[:k], tr["pos"]])
    f = np.arange(np.ceil((t0 + 0.02) * FPS), np.floor(min(t1, t0 + tt[-1]) * FPS) + 1) / FPS
    f = f[f < t1]
    xyz = np.column_stack([np.interp(f - t0, tt, pos[:, j]) for j in range(3)])
    uv = np.asarray(cam.project(xyz)).reshape(-1, 2)
    return pd.DataFrame({"timestamp": f, "x_px": uv[:, 0], "y_px": uv[:, 1], "visible": 1})


HITS = [("h", [-4.0, 0.3, 1.4], [28.0, 0.5, 4.0]), ("o", [4.0, 0.2, 1.3], [-28.0, 0.5, 4.5])]


def fit(cam, det, hits=HITS, t=(1.0, 1.6)):
    return fit_shots(det, list(t), cam, PHYS, [h[0] for h in hits], FitOptions.from_config(CFG, ci_method="none"),
                     max_rms_px=0.01 * cam.width, max_kmh=600.0, hitter_xy=[np.array(h[1][:2]) for h in hits],
                     first_max_height_m=None)


def speed(h):
    return float(np.linalg.norm(h[2])) * MPS_TO_KMH


def test_flight_into_the_net_is_fitted_up_to_the_contact(cam):
    first = ("h", [-4.0, 0.3, 1.4], [28.0, 0.5, 0.5])
    det = pd.concat([flight(cam, *first[1:], 1.0, 2.5, net=True), flight(cam, *HITS[1][1:], 2.5, 3.1)])
    a, b = fit(cam, det, [first, HITS[1]], (1.0, 2.5))
    assert a.t_cut is not None and 1.1 < a.t_cut < 1.3 and a.t_end == a.t_cut
    assert a.speed_kmh == pytest.approx(speed(first), rel=0.2)
    assert b.t_cut is None and b.speed_kmh == pytest.approx(speed(HITS[1]), rel=0.15)


def test_strange_points_at_the_edge_are_left_out(cam):
    det = pd.concat([flight(cam, *HITS[0][1:], 1.0, 1.6), flight(cam, *HITS[1][1:], 1.6, 2.2)], ignore_index=True)
    last = det.index[det.timestamp < 1.6][-2:]
    det.loc[last, "x_px"] += 0.15 * cam.width
    a, b = fit(cam, det)
    assert a.t_cut is None and a.fit.rms_px < 0.005 * cam.width
    assert a.speed_kmh == pytest.approx(speed(HITS[0]), rel=0.15)
    assert b.speed_kmh == pytest.approx(speed(HITS[1]), rel=0.15)


def test_another_flight_after_a_hole_is_left_out(cam):
    det = pd.concat([flight(cam, *HITS[0][1:], 1.0, 1.6), flight(cam, *HITS[1][1:], 1.6, 2.2),
                     flight(cam, [2.0, 2.0, 0.5], [3.0, 0.0, 6.0], 3.0, 3.8)], ignore_index=True)
    _, b = fit(cam, det)
    assert b.t_cut == pytest.approx(2.2, abs=0.05)
    assert b.speed_kmh == pytest.approx(speed(HITS[1]), rel=0.15)


def test_clean_flights_are_not_touched(cam):
    det = pd.concat([flight(cam, *HITS[0][1:], 1.0, 1.6), flight(cam, *HITS[1][1:], 1.6, 2.2)])
    for f in fit(cam, det):
        assert f.t_cut is None and f.fit.rms_px < 2.0
    one = det[det.timestamp < 1.6]
    obs = Observations(cam, one.timestamp.to_numpy(), one[["x_px", "y_px"]].to_numpy())
    assert net_time(obs) is None and clean_span(obs, 0.0025 * cam.width) is None


@pytest.mark.parametrize("name", ["side", "oblique", "corner"])
def test_net_contact_point(name):
    c = named_rally_camera(name, CFG)
    p = np.array([0.0, 0.6, 1.2])
    got = net_contact(c, np.asarray(c.project(p[None])).ravel(), foot_y_m=0.6)
    assert got == pytest.approx(p, abs=0.05)
    assert net_contact(c, np.asarray(c.project(np.array([[4.0, 0.6, 1.2]]))).ravel(), foot_y_m=0.6) is None or name != "side"


def test_speed_range_after_a_net_shot(cam):
    """ネットで終わったショットの軌道を次の打点まで延ばして、範囲を広げない。コマの少ないショットにも広い範囲を出す。"""
    from smash_speed.shot_speed_range import HALF_RANGE, speed_ranges

    first = ("h", [-4.0, 0.3, 1.4], [28.0, 0.5, 0.5])
    det = pd.concat([flight(cam, *first[1:], 1.0, 2.5, net=True), flight(cam, *HITS[1][1:], 2.5, 3.1)])
    hits = [first, HITS[1]]
    fits = fit_shots(det, [1.0, 2.5], cam, PHYS, [h[0] for h in hits], FitOptions.from_config(CFG),
                     max_rms_px=0.01 * cam.width, max_kmh=600.0, hitter_xy=[np.array(h[1][:2]) for h in hits],
                     first_max_height_m=None)
    assert fits[0].t_cut is not None
    net, after = speed_ranges(fits, PHYS)
    alone = speed_ranges(fits[1:], PHYS)[0]
    assert after == pytest.approx(alone)
    assert net[0] < speed(first) < net[1]
    fits[0].fit.speed0_ci, fits[0].fit.ci_method = None, "jacobian(unreliable)"
    wide = speed_ranges(fits, PHYS)[0]
    assert np.log(wide[1] / fits[0].speed_kmh) == pytest.approx(HALF_RANGE[1])
