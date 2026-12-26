"""打つ人の足元の自動推定（D3）のテスト。"""

import numpy as np
import pandas as pd
import pytest

from smash_speed.hitter import HitterOptions, attach_hitters, hitter_at, synthetic_benchmark
from smash_speed.shots import SHOTS_FILE, Shot, read_shots, write_shots


def _track(side: str, player: int, xy, t, airborne=False) -> pd.DataFrame:
    xy = np.broadcast_to(np.asarray(xy, float), (len(t), 2))
    return pd.DataFrame({"frame": np.arange(len(t)), "t": t, "side": side, "player": player,
                         "x": xy[:, 0], "y": xy[:, 1], "airborne": airborne})


T = np.arange(0, 3, 1 / 30)


def test_hitter_at_uses_the_hitting_side_and_drops_wild_frames():
    near = _track("h", 0, (-5.0, 1.0), T)
    # 足が隠れて枠の下の辺が上がり、2 m 奥へ飛んだコマ（打つ直前の 2 コマ）
    near.loc[(near.t > 1.4) & (near.t < 1.5), "x"] = -3.0
    far = _track("o", 0, (4.0, -1.0), T)
    players = pd.concat([near, far], ignore_index=True)
    e = hitter_at(players, 1.5, "h")
    assert (e.x, e.y, e.side, e.player) == (-5.0, 1.0, "h", 0)
    win = near[(near.t - 1.5).abs() <= 0.2]
    assert e.n_frames == int((win.x == -5.0).sum()) < len(win)   # 外れのコマは使わない
    assert not e.airborne and not e.ambiguous
    # 側が分からなくても、打点に近い選手を選ぶ
    assert hitter_at(players, 1.5, "", hit_xy=(3.6, -0.7, 2.5)).side == "o"
    # 側も打点も分からないと、どちらが打ったか決められない
    assert hitter_at(players, 1.5) is None
    # 打った時刻の前後に位置がない
    assert hitter_at(players, 10.0, "h") is None
    assert hitter_at(pd.DataFrame(), 1.0, "h") is None


def test_hitter_at_follows_a_moving_player_and_reports_jumps():
    xy = np.column_stack([-6.0 + T, np.zeros_like(T)])          # 1 m/s で前へ
    players = _track("h", 0, xy, T, airborne=(T > 1.9) & (T < 2.3))
    e = hitter_at(players, 1.0, "h")
    assert e.x == pytest.approx(-5.0, abs=0.02) and e.spread_m < 0.15
    assert not e.airborne
    assert hitter_at(players, 2.0, "h").airborne


def test_hitter_at_doubles_picks_the_player_near_the_hit():
    players = pd.concat([_track("h", 0, (-5.5, -1.5), T), _track("h", 1, (-2.5, 1.5), T)], ignore_index=True)
    e = hitter_at(players, 1.0, "h", hit_xy=(-2.2, 1.2))
    assert (e.player, e.x, e.ambiguous) == (1, -2.5, False)
    # 2 人の真ん中の打点では決められない
    assert hitter_at(players, 1.0, "h", hit_xy=(-4.0, 0.0)).ambiguous
    assert hitter_at(players, 1.0, "h") is None


def test_attach_hitters_fills_the_shot_list(tmp_path):
    players = pd.concat([_track("h", 0, (-5.0, 1.0), T), _track("o", 0, (4.0, -1.0), T)], ignore_index=True)
    shots = [Shot(t_hit_s=0.5, side="h", hit_x_m=-4.6, hit_y_m=1.2, hit_z_m=2.6),
             Shot(t_hit_s=1.2, side="o"),
             Shot(t_hit_s=2.0, side=""),       # 側も打点も分からない
             Shot(t_hit_s=9.0, side="h")]      # 選手の位置がない時刻
    assert attach_hitters(shots, players, HitterOptions()) == 2
    assert [(s.hitter_x_m, s.hitter_y_m) for s in shots] == [(-5.0, 1.0), (4.0, -1.0), (None, None), (None, None)]
    write_shots(tmp_path / SHOTS_FILE, shots)
    back = read_shots(tmp_path / SHOTS_FILE)
    assert [(s.hitter_x_m, s.hitter_y_m) for s in back] == [(s.hitter_x_m, s.hitter_y_m) for s in shots]


def test_synthetic_benchmark_is_within_a_foot_length():
    r = synthetic_benchmark(n_seeds=1, duration_s=12.0)
    for side in ("h", "o"):
        assert r[side]["n"] >= 10 and r[side]["missed"] == 0
        assert r[side]["median_m"] < 0.3 and r[side]["p90_m"] < 0.4


def _boxed(camera, xy, t, widen, shift):
    """止まった選手の枠：打った時刻 1.5 s の前後 0.35 秒に、幅を ``widen``、中央を ``shift``（どちらも枠の高さに対する割合の山）だけ変える。"""
    from smash_speed.geometry import floor_point

    foot = camera.project(np.array([[xy[0], xy[1], 0.0]]))[0]
    head = camera.project(np.array([[xy[0], xy[1], 1.75]]))[0]
    h = foot[1] - head[1]
    w = (t - 1.5) / 0.35
    bump = np.where(np.abs(w) < 1, 0.5 * (1 + np.cos(np.pi * w)), 0.0)
    rng = np.random.default_rng(0)
    u = foot[0] + shift * bump * h + rng.normal(0, 0.005 * h, len(t))
    width = 0.4 * h + widen * bump * h
    X = floor_point(camera, np.column_stack([u, np.full(len(t), foot[1])]))
    df = _track("h", 0, xy, t)
    df["x"], df["y"], df["u"], df["v"] = X[:, 0], X[:, 1], u, foot[1]
    df["x0"], df["x1"], df["y0"], df["y1"] = u - width / 2, u + width / 2, foot[1] - h, foot[1]
    return df


def test_hitter_at_undoes_the_box_widened_by_the_swing():
    from smash_speed.camera import look_at

    cam = look_at(np.array([0.0, -8.0, 1.3]), np.array([0.0, 0.0, 0.5]), 1100.0, 1920, 1080)
    # まわりに人がいて、u, v から床への写し方が当てはめられる
    grid = []
    for k, (gx, gy) in enumerate([(-6.5, -2.0), (-6.5, 2.0), (-3.5, -2.0), (-3.5, 2.0), (-5.0, 0.0)]):
        g = _boxed(cam, (gx, gy), T[:12], 0.0, 0.0)
        g["side"], g["player"] = "o", k + 1
        grid.append(g)
    others = pd.concat(grid, ignore_index=True)
    # 腕の側の辺だけが出た（中央が広がった分の半分ずれた）：前のとおりでは 0.2 m ほど横にずれ、戻すと 5 cm 以内
    one = pd.concat([_boxed(cam, (-5.0, 0.5), T, 0.24, 0.12), others], ignore_index=True)
    before = hitter_at(one, 1.5, "h", o=HitterOptions(swing_fix=False))
    after = hitter_at(one, 1.5, "h")
    assert np.hypot(before.x + 5.0, before.y - 0.5) > 0.12
    assert np.hypot(after.x + 5.0, after.y - 0.5) < 0.05
    # 両側へ広がった（中央はずれない）：戻しても 3 cm 以上は動かさない
    both = pd.concat([_boxed(cam, (-5.0, 0.5), T, 0.24, 0.0), others], ignore_index=True)
    a, b = hitter_at(both, 1.5, "h", o=HitterOptions(swing_fix=False)), hitter_at(both, 1.5, "h")
    assert np.hypot(a.x - b.x, a.y - b.y) < 0.03
    # 枠のない players.csv では前のとおり
    plain = one.drop(columns=["x0", "y0", "x1", "y1"])
    assert hitter_at(plain, 1.5, "h").x == hitter_at(plain, 1.5, "h", o=HitterOptions(swing_fix=False)).x


def test_synthetic_benchmark_with_widening_boxes():
    off = synthetic_benchmark(n_seeds=1, duration_s=12.0, o=HitterOptions(swing_fix=False), swing_widen=True)
    on = synthetic_benchmark(n_seeds=1, duration_s=12.0, swing_widen=True)
    plain = synthetic_benchmark(n_seeds=1, duration_s=12.0)
    for side in ("h", "o"):
        assert on[side]["n"] == off[side]["n"] and on[side]["missed"] == 0
        assert on[side]["median_m"] < 0.7 * off[side]["median_m"]
        assert on[side]["p90_m"] < off[side]["p90_m"]
        # 幅の変わらない枠（前の合成）では、戻しは何もしない
        assert plain[side] == off[side]
