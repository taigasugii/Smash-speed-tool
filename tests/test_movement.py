"""選手の動き（movement）のテスト。合成の足の動き（synth_players）で、移動距離・速さ・いた場所を確かめる。"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from smash_speed.camera import look_at
from smash_speed.config import load_config
from smash_speed.movement import (MOVEMENT_CSV, MOVEMENT_FILE, MOVEMENT_SVG, movement_summary, movement_svg,
                                  heat_grid, synthetic_benchmark, write_movement)
from smash_speed.rally_report import write_report
from smash_speed.shots import Rally, write_rallies, write_shots
from smash_speed.synth_players import footwork_path, observe_players, path_length

FPS = 30.0
CAMERA = look_at(np.array([-9.0, -5.5, 3.0]), np.array([0.0, 0.0, 0.5]), 1500.0, 1920, 1080)


def _standing(points: list[tuple[float, float, float]], fps: float = FPS) -> pd.DataFrame:
    """（始まり [s]、x、y）の所に、次の始まりまで立っている 1 人（最後は 1 秒）。"""
    rows = []
    for k, (t0, x, y) in enumerate(points):
        t1 = points[k + 1][0] if k + 1 < len(points) else t0 + 1.0
        for t in np.arange(t0, t1 - 1e-9, 1 / fps):
            rows.append({"frame": int(round(t * fps)), "t": t, "side": "h", "player": 0, "x": x, "y": y})
    return pd.DataFrame(rows)


def test_synthetic_footwork_distance_and_peak_speed():
    res = synthetic_benchmark(n_seeds=1, fps=FPS)
    for side in ("h", "o"):
        assert res[f"{side}_distance"]["max_abs"] < 0.08, res
        assert res[f"{side}_max_speed"]["max_abs"] < 0.2, res


def test_box_noise_inflates_distance_and_peak_speed():
    """M4：揺れなしでは少し短く・遅く、3 倍の揺れでは長く・速く出る（docs/footwork.md の表）。
    S2：揺れの見積もりでならしを強くすると、3 倍の揺れでも出すぎが小さくなり、揺れなしは変わらない。"""
    from smash_speed.movement import MovementOptions

    before = MovementOptions(jitter_ref_m=0, dist_jitter_ref_m=0)
    calm = synthetic_benchmark(n_seeds=1, fps=FPS, noise_scale=0.0)
    calm_before = synthetic_benchmark(n_seeds=1, fps=FPS, noise_scale=0.0, o=before)
    rough_before = synthetic_benchmark(n_seeds=1, fps=FPS, noise_scale=3.0, o=before)
    rough = synthetic_benchmark(n_seeds=1, fps=FPS, noise_scale=3.0)
    assert calm == calm_before
    # S9 の戻しのない形では、揺れなしの最高の速さは少し遅い（戻した形は test_calm_global_peak_is_restored）
    calm_plain = synthetic_benchmark(n_seeds=1, fps=FPS, noise_scale=0.0, o=MovementOptions(restore_peak=False))
    for side in ("h", "o"):
        assert -0.1 < calm[f"{side}_distance"]["bias"] < 0 and -0.15 < calm_plain[f"{side}_max_speed"]["bias"] < 0, calm
        assert rough_before[f"{side}_distance"]["bias"] > 0.1 and rough_before[f"{side}_max_speed"]["bias"] > 0.1
        # 前は最大 64%・30%、後は 19%・12%（手前・奥）
        assert rough[f"{side}_max_speed"]["max_abs"] < 0.25, rough
        assert rough[f"{side}_max_speed"]["max_abs"] < rough_before[f"{side}_max_speed"]["max_abs"]
        assert abs(rough[f"{side}_distance"]["bias"]) < rough_before[f"{side}_distance"]["bias"] - 0.05, rough


def test_calm_global_peak_is_restored():
    """S9：揺れの小さい選手の全体の最高の速さは、ならしで削れた分を戻して低めが半分以下になり、
    揺れの大きい選手（3 倍）は戻さない形とほとんど同じ。"""
    from smash_speed.movement import MovementOptions

    off = MovementOptions(restore_peak=False)
    for ns in (0.0, 0.5):
        before = synthetic_benchmark(n_seeds=1, fps=FPS, noise_scale=ns, o=off)
        after = synthetic_benchmark(n_seeds=1, fps=FPS, noise_scale=ns)
        for side in ("h", "o"):
            b, a = before[f"{side}_max_speed"], after[f"{side}_max_speed"]
            assert b["bias"] < -0.03, before   # 前は 5〜9% 低い
            assert abs(a["bias"]) < abs(b["bias"]) / 2, (ns, side, before, after)
            assert a["max_abs"] <= b["max_abs"] + 0.01, (ns, side, before, after)
            assert after[f"{side}_distance"] == before[f"{side}_distance"]
    rough_before = synthetic_benchmark(n_seeds=1, fps=FPS, noise_scale=3.0, o=off)
    rough = synthetic_benchmark(n_seeds=1, fps=FPS, noise_scale=3.0)
    for side in ("h", "o"):
        assert abs(rough[f"{side}_max_speed"]["bias"] - rough_before[f"{side}_max_speed"]["bias"]) < 0.02


def test_global_peak_restore_of_one_lunge_and_not_of_a_jump():
    """S9：1 回の踏み込み（最小躍度、0.7 秒で 3 m）の山は本当の山に近く戻り、
    1 コマで 4 m 飛ぶ位置（選手の取り違え）の山は戻さない（動きの長さが ``restore_min_dur_s`` より短い）。"""
    from smash_speed.movement import MovementOptions, smooth_track, track_peak

    t = np.arange(0, 4, 1 / FPS)
    tau = np.clip((t - 1.5) / 0.7, 0, 1)
    x = 3.0 * (10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5)
    v_true = 1.875 * 3.0 / 0.7
    lunge = smooth_track(pd.DataFrame({"t": t, "x": x, "y": 0.0, "side": "h", "player": 0}))
    plain = track_peak(lunge, MovementOptions(restore_peak=False))[0]
    fixed, t_peak = track_peak(lunge)
    assert plain < 0.9 * v_true
    assert abs(fixed / v_true - 1) < 0.05 and abs(t_peak - 1.85) < 0.1
    swap = smooth_track(pd.DataFrame({"t": t, "x": np.where(t < 2.0, 0.0, 4.0), "y": 0.0, "side": "h", "player": 0}))
    assert track_peak(swap)[0] == track_peak(swap, MovementOptions(restore_peak=False))[0]
    assert track_peak(swap, MovementOptions(restore_min_dur_s=0.0))[0] > track_peak(swap)[0]


def test_position_jitter_reads_the_frame_to_frame_noise():
    """S2：2 階差分から見積もる揺れは、足したコマごとの揺れに近く、なめらかな動きには引っぱられない。"""
    from smash_speed.movement import position_jitter

    rng = np.random.default_rng(5)
    t = np.arange(0, 10, 1 / FPS)
    xy = np.column_stack([2.0 * np.sin(1.5 * t), 1.5 * np.cos(0.8 * t)])   # 最大 3 m/s ほどで動き続ける
    assert position_jitter(xy[:, 0], xy[:, 1], FPS) < 0.005
    for sigma in (0.03, 0.1, 0.2):
        noisy = xy + rng.normal(0, sigma, xy.shape)
        est = position_jitter(noisy[:, 0], noisy[:, 1], FPS)
        assert abs(est / (sigma * np.sqrt(2)) - 1) < 0.15, (sigma, est)
    assert np.isnan(position_jitter(xy[:20, 0], xy[:20, 1], FPS))   # 1 秒より短い区間は見積もらない


def test_jittery_track_is_smoothed_more_but_calm_track_is_not():
    """S2：揺れの小さい選手は前と同じ、大きい選手は移動距離・最高の速さのならしが強くなる。"""
    from smash_speed.movement import MovementOptions, smooth_track

    off = MovementOptions(jitter_ref_m=0, dist_jitter_ref_m=0)
    rng = np.random.default_rng(1)
    t = np.arange(0, 8, 1 / FPS)
    x = np.clip((t - 3) / 0.8, 0, 1) * 3.0
    calm = pd.DataFrame({"t": t, "x": x + rng.normal(0, 0.03, len(t)), "y": rng.normal(0, 0.03, len(t)),
                         "side": "h", "player": 0})
    pd.testing.assert_frame_equal(smooth_track(calm), smooth_track(calm, off))
    rough = calm.assign(x=x + rng.normal(0, 0.25, len(t)), y=rng.normal(0, 0.25, len(t)))
    a, b = smooth_track(rough, off), smooth_track(rough)
    assert b["peak_sigma_s"].iloc[0] > a["peak_sigma_s"].iloc[0]
    assert b["peak_speed"].max() < a["peak_speed"].max()
    assert path_length(b[["x", "y"]].to_numpy()) < path_length(a[["x", "y"]].to_numpy())


def test_smoothing_removes_jitter_that_inflates_the_raw_path():
    rng = np.random.default_rng(3)
    t, feet = footwork_path(15.0, FPS, "o", rng)
    players = observe_players(t, {"o": feet}, CAMERA, rng)
    raw = path_length(players[["x", "y"]].to_numpy())
    summary, tracks = movement_summary(players)
    true = path_length(feet)
    assert raw > 1.5 * true   # 点をそのままつなぐと揺れの分だけ長く出る
    assert abs(summary["players"]["o0"]["distance_m"] / true - 1) < 0.08
    assert len(tracks) == len(players)


def test_occluded_feet_jump_is_dropped():
    """足が隠れて 0.4 秒だけ 3 m 遠くへ飛んだコマは、外れとして補い、距離・最高の速さに入れない。"""
    rng = np.random.default_rng(5)
    t, feet = footwork_path(12.0, FPS, "o", rng)
    players = observe_players(t, {"o": feet}, CAMERA, rng)
    clean, _ = movement_summary(players)
    bad = (t > 6.0) & (t < 6.4)
    players.loc[bad, "x"] += 3.0
    summary, tracks = movement_summary(players)
    p, c = summary["players"]["o0"], clean["players"]["o0"]
    assert tracks["outlier"].sum() >= bad.sum() - 2
    assert abs(p["distance_m"] / c["distance_m"] - 1) < 0.05
    assert p["max_speed_mps"] < 7.0


def test_long_gaps_split_the_path():
    # 0〜2 秒は (−3, 0)、位置が出ない 2 秒の後、4〜6 秒は (−5, 2)：抜けをまたぐ 2.8 m は数えない
    a = _standing([(0.0, -3.0, 0.0), (1.0, -3.0, 0.0)])
    b = _standing([(4.0, -5.0, 2.0), (5.0, -5.0, 2.0)])
    summary, tracks = movement_summary(pd.concat([a, b], ignore_index=True))
    p = summary["players"]["h0"]
    assert tracks["segment"].nunique() == 2
    assert p["distance_m"] < 0.05
    assert abs(p["seconds"] - 4.0) < 0.1


def test_zones_heat_grid_and_rallies():
    court = load_config()["court"]
    # 後ろ・中央（−5.5, 0）に 3 秒、前・y− の区画（−1.0, −2.0）に 1 秒、その間を 1 回だけ動く
    players = _standing([(0.0, -5.5, 0.0), (3.0, -1.0, -2.0)])
    summary, tracks = movement_summary(players, court, [Rally(1, t_start_s=2.0, t_end_s=3.9), Rally(2, 10.0)])
    p = summary["players"]["h0"]
    grid = np.array(p["zones"]["grid"])
    assert grid[2, 1] > 0.7 and grid[0, 0] > 0.15            # 深さ（前・中・後）× 幅（y−・中央・y+）
    assert abs(grid.sum() + p["zones"]["outside"] + p["zones"]["other_half"] - 1) < 1e-3
    true = float(np.hypot(4.5, 2.0))
    assert abs(p["distance_m"] / true - 1) < 0.1
    heat, (xa, xb, ya, yb) = heat_grid(tracks, court)
    assert abs(heat.sum() - p["seconds"]) < 1e-6
    assert xa < -court["half_length_m"] and yb > court["half_width_doubles_m"]
    # ラリー 1 の間（1.5〜3.9 秒）に、動いた所が入る。終わりの分からないラリー 2 は数えない
    assert [r["rally_id"] for r in p["rallies"]] == [1]
    assert abs(p["rallies"][0]["distance_m"] / true - 1) < 0.15


def test_write_movement_and_report_section(tmp_path):
    rng = np.random.default_rng(1)
    t, h = footwork_path(8.0, FPS, "h", rng)
    _, o = footwork_path(8.0, FPS, "o", rng)
    observe_players(t, {"h": h, "o": o}, CAMERA, rng).to_csv(tmp_path / "players.csv", index=False)
    write_rallies(tmp_path / "rallies.csv", [Rally(1, t_start_s=1.0, t_end_s=7.0, n_shots=5)])
    write_shots(tmp_path / "shots.csv", [])
    summary = write_movement(tmp_path, court=load_config()["court"])
    assert set(summary["players"]) == {"h0", "o0"}
    assert summary["players"]["h0"]["rally_mean_distance_m"] is not None
    saved = json.loads((tmp_path / MOVEMENT_FILE).read_text(encoding="utf-8"))
    assert saved["players"]["o0"]["distance_m"] == summary["players"]["o0"]["distance_m"]
    assert len(pd.read_csv(tmp_path / MOVEMENT_CSV)) == 2 * len(t)
    ET.fromstring((tmp_path / MOVEMENT_SVG).read_text(encoding="utf-8"))   # SVG として読める

    # レポート：この解析で選手の位置を出したとき（shot_list.json の players.movement）だけ節が入る
    (tmp_path / "shot_list.json").write_text(json.dumps({"players": {}}), encoding="utf-8")
    assert "選手の動き" not in write_report(tmp_path).read_text(encoding="utf-8")
    (tmp_path / "shot_list.json").write_text(json.dumps({"players": {"movement": {"h0": {}}}}), encoding="utf-8")
    html = write_report(tmp_path).read_text(encoding="utf-8")
    assert "選手の動き" in html and "<svg" in html


def test_empty_players():
    summary, tracks = movement_summary(pd.DataFrame(columns=["frame", "t", "side", "player", "x", "y"]))
    assert summary["players"] == {} and tracks.empty
    assert movement_svg(tracks) == ""


def test_noisy_far_feet_are_smoothed_more_for_the_peak_speed():
    """足元の揺れが床の上で大きい選手（``foot_noise_m``）ほど、最高の速さを強くならす（I5）。"""
    import numpy as np
    import pandas as pd

    from smash_speed.movement import MovementOptions, smooth_track

    rng = np.random.default_rng(0)
    t = np.arange(0, 6, 1 / 30)
    x = np.where(t < 3, 0.0, 1.0) + rng.normal(0, 0.15, len(t))
    track = pd.DataFrame({"t": t, "x": x, "y": 0.0, "side": "o", "player": 0})
    plain = smooth_track(track, MovementOptions())["peak_speed"].max()
    noisy = smooth_track(track.assign(foot_noise_m=0.2), MovementOptions())["peak_speed"].max()
    near = smooth_track(track.assign(foot_noise_m=0.08), MovementOptions())["peak_speed"].max()
    assert noisy < plain and near == plain
