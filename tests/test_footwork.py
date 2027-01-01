"""ショットごとのフットワークと出来の目安（smash_speed.footwork）のテスト。"""

import json
import pytest

import numpy as np
import pandas as pd

from smash_speed.config import load_config
from smash_speed.footwork import (FOOTWORK_COLUMNS, FOOTWORK_CSV, FOOTWORK_FILE, FootworkOptions, footwork_table,
                                  player_tracks, quality_score, quality_terms, shot_footwork, synthetic_benchmark,
                                  truth_track, write_footwork, _window_medians)
from smash_speed.shots import Shot
from smash_speed.synth_players import observe_players
from smash_speed.synth_rally import corner_rally_camera, rally_camera

CFG = load_config()
COURT = CFG["court"]
FPS = 30.0
T = np.arange(0, 6, 1 / FPS)


def _quiet(feet, lift=None, camera=None):
    """揺れのない ``players.csv`` の形。"""
    return observe_players(T, feet, camera or rally_camera(CFG), np.random.default_rng(0), jitter=0, outlier_rate=0,
                           drift=0, swing=0, lift=lift)


def _bump(t0, h, dur):
    w = (T - t0) / (dur / 2)
    return np.where(np.abs(w) < 1, h * (1 - w * w), 0.0)


def _walk(a, b, t0, t1):
    k = np.clip((T - t0) / (t1 - t0), 0, 1)[:, None]
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * k


def test_split_step_found_with_timing():
    # o の側の選手が、h の打った 2.0 秒の 0.05 秒前にいちばん高く 8 cm 跳ぶ。h は止まっている
    feet = {"h": np.tile([-3.0, 0.0], (len(T), 1)), "o": np.tile([3.0, 0.5], (len(T), 1))}
    lift = {"o": _bump(1.95, 0.08, 0.24)}
    for cam in (rally_camera(CFG), corner_rally_camera()):
        tracks = player_tracks(_quiet(feet, lift, cam), cam)
        r = shot_footwork(tracks[("o", 0)], 2.8, 2.0, None, np.array([3.0, 0.5]))
        assert r["split_step"] is True
        assert abs(r["split_dt_s"] + 0.05) <= 0.04
        assert abs(r["split_height_m"] - 0.08) < 0.02
        # 跳ばなかった h はスプリットステップなし
        r = shot_footwork(tracks[("h", 0)], 2.0, 1.2, None, np.array([-3.0, 0.0]))
        assert r["split_step"] is False


def test_reaction_move_prep_recovery_on_truth():
    # 相手が 1.0 秒に打ち、0.25 秒後に動き出して 1.0 秒かけて 3 m 先へ、2.6 秒に打って、0.4 秒でもとへ戻る
    xy = _walk([3.0, 0.0], [5.0, 2.236], 1.25, 2.25)
    back = _walk([0.0, 0.0], [-2.0, -2.236], 2.7, 3.1)
    xy = np.where((T >= 2.7)[:, None], xy + back, xy)
    tr = truth_track(T, xy)
    r = shot_footwork(tr, 2.6, 1.0, 4.0, np.array([3.0, 0.0]))
    assert abs(r["reaction_s"] - 0.25) < 0.05
    assert abs(r["move_distance_m"] - 3.0) < 0.05
    assert abs(r["prep_s"] - 0.48) < 0.05      # 打つ所の 0.4 m 手前を 2.12 秒に過ぎ、2.6 秒に打つ
    assert abs(r["recovery_m"] - 3.0) < 0.05
    assert 0.3 < r["recovery_s"] < 0.5


def test_table_rows_and_uncertain_at_edge():
    feet = {"h": np.tile([-3.0, 0.0], (len(T), 1)), "o": np.tile([3.0, 0.5], (len(T), 1))}
    players = _quiet(feet)
    shots = [Shot(t_hit_s=1.0, side="h", shot_type="serve", rally_id=1, index_in_rally=1),
             Shot(t_hit_s=2.0, side="o", shot_type="clear", rally_id=1, index_in_rally=2, hit_z_m=2.5,
                  land_x_m=-5.5, land_y_m=0.0),
             Shot(t_hit_s=3.2, side="h", shot_type="smash", rally_id=1, index_in_rally=3, hit_z_m=2.6, speed_kmh=250)]
    tab = footwork_table(shots, player_tracks(players, rally_camera(CFG)), COURT)
    assert list(tab.columns) == FOOTWORK_COLUMNS
    assert tab["prev_t_hit_s"].tolist()[0] is None or np.isnan(tab["prev_t_hit_s"].iloc[0])
    assert tab["prev_t_hit_s"].iloc[1] == 1.0 and tab["prev_t_hit_s"].iloc[2] == 2.0
    assert not tab["uncertain"].any()
    # o の選手の枠が画面の上の端に付いていたら、確かでない
    cut = players.copy()
    cut.loc[cut["side"] == "o", "y0"] = 0.0
    tab = footwork_table(shots, player_tracks(cut, rally_camera(CFG)), COURT)
    assert tab["uncertain"].tolist() == [False, True, False]
    assert "画面の端" in tab["uncertain_reason"].iloc[1]


def test_quality_terms():
    s = Shot(t_hit_s=1.0, side="h", shot_type="clear", hit_z_m=2.3, land_x_m=5.1, land_y_m=0.0)
    q = quality_terms(s, {"prep_s": 0.2, "uncertain": False})
    assert abs(q["height"] - 0.5) < 1e-9 and q["speed"] is None
    assert abs(q["depth"] - 0.5) < 1e-9 and q["prep"] == 0.5
    assert quality_score(q) == 50.0
    # 自分の側に落ちた（相手に届いていない）なら深さは出さない。項目が 1 つなら点も出さない
    s = Shot(t_hit_s=1.0, side="h", shot_type="drop", hit_z_m=None, land_x_m=-1.0)
    q = quality_terms(s, {"prep_s": None})
    assert q["depth"] is None and quality_score(q) is None
    # ネット前に浅く落としたドロップは満点
    s = Shot(t_hit_s=1.0, side="o", shot_type="drop", hit_z_m=2.7, land_x_m=-1.2)
    q = quality_terms(s, {"prep_s": 0.5, "uncertain": False})
    assert q["depth"] == 1.0 and quality_score(q) == 100.0


def test_write_footwork(tmp_path):
    feet = {"h": np.tile([-3.0, 0.0], (len(T), 1)), "o": np.tile([3.0, 0.5], (len(T), 1))}
    shots = [Shot(t_hit_s=1.0, side="h", shot_type="serve", rally_id=1, index_in_rally=1),
             Shot(t_hit_s=2.0, side="o", shot_type="clear", rally_id=1, index_in_rally=2)]
    summary = write_footwork(tmp_path, shots, _quiet(feet, {"o": _bump(0.95, 0.08, 0.24)}), rally_camera(CFG), COURT)
    tab = pd.read_csv(tmp_path / FOOTWORK_CSV)
    assert len(tab) == 2 and bool(tab["split_step"].iloc[1]) is True
    data = json.loads((tmp_path / FOOTWORK_FILE).read_text(encoding="utf-8"))
    assert data["players"]["o0"]["split_rate"] == 1.0
    assert data["rallies"][0]["rally_id"] == 1
    assert summary["players"]["h0"]["n_shots"] == 1


def test_synthetic_benchmark_small():
    r = synthetic_benchmark(n_sessions=1, n_rallies=4)
    assert r["split"]["recall"] >= 0.8 and r["split"]["precision"] >= 0.8
    assert r["prep_s"]["median_abs"] <= 0.07
    assert r["reaction_s"]["median_abs"] <= 0.1
    assert r["uncertain_share"] < 0.2


def test_errors_against_truth_by_box_noise():
    """M4：揺れなし・3 倍の揺れで、正解の足元との差を測る（表は docs/footwork.md）。"""
    calm = synthetic_benchmark(n_sessions=1, n_rallies=4, noise_scale=0.0)
    rough = synthetic_benchmark(n_sessions=1, n_rallies=4, noise_scale=3.0)
    # ならすと 1 本の短い動きの山が削れて低く出る（前は −0.87 m/s）が、S1 で削れた分を戻すので、かたよりは小さい
    assert -0.6 < calm["move_peak_mps"]["bias"] < 0.3, calm
    assert calm["move_distance_m"]["median_abs"] <= 0.35
    assert calm["recovery_s"]["median_abs"] <= 0.07 and calm["prep_s"]["median_abs"] <= 0.07
    # 揺れが大きいと、外れ（90% 点）が大きくなる。動き出しは早めに出る
    for c in ("move_distance_m", "move_peak_mps", "reaction_s"):
        assert rough[c]["p90_abs"] > calm[c]["p90_abs"], (c, calm[c], rough[c])
    assert rough["reaction_s"]["bias"] < 0
    # 倍率 1 は今までの既定の揺れと同じ
    assert synthetic_benchmark(n_sessions=1, n_rallies=2) == synthetic_benchmark(n_sessions=1, n_rallies=2,
                                                                                 noise_scale=1.0)


def test_foot_noise_and_uncertain_feet_are_used():
    """K3：``foot_noise_m`` の大きい選手は最高の速さを強くならし、「足元が不確か」の多い窓は確かでないとする。"""
    import numpy as np
    import pandas as pd

    from smash_speed.footwork import FootworkOptions, _uncertain, player_tracks

    rng = np.random.default_rng(1)
    t = np.arange(0, 4, 1 / 30)
    x = np.where(t < 2, 4.0, 5.0) + rng.normal(0, 0.15, len(t))
    pl = pd.DataFrame({"t": t, "frame": np.arange(len(t)), "side": "o", "player": 0, "x": x, "y": 0.0,
                       "foot_noise_m": 0.25, "foot_uncertain": t > 1.0})
    on = player_tracks(pl, o=FootworkOptions())[("o", 0)]
    off = player_tracks(pl, o=FootworkOptions(use_foot_noise=False))[("o", 0)]
    assert on["peak_speed"].max() < off["peak_speed"].max()
    why = _uncertain(on, 1.5, 3.0, True, FootworkOptions())
    assert any("足元が不確か" in w for w in why)
    assert not any("足元が不確か" in w for w in _uncertain(off, 1.5, 3.0, True, FootworkOptions()))


def _react_track(vx, fps=FPS):
    """x だけ速さ ``vx``（コマごと）で動く選手（打つ所は x = 3）。"""
    vx = np.asarray(vx, float)
    t = np.arange(len(vx)) / fps
    x = np.cumsum(vx) / fps
    tr = pd.DataFrame({"t": t, "x": x, "y": 0.0, "vx": vx, "vy": 0.0})
    tr.attrs["fps"] = fps
    return tr


def test_reaction_time_edges():
    """M6：動き出しの時刻（``reaction_time``）の、窓の端・向き・続く長さの扱い。"""
    import pytest

    from smash_speed.footwork import reaction_time

    o = FootworkOptions()
    target = np.array([3.0, 0.0])
    k = np.arange(90)
    # 相手が 1.0 秒に打ち、1.3 秒から打つ所へ 2 m/s で動き出す → 0.3 秒
    tr = _react_track(np.where(k >= 39, 2.0, 0.0))
    assert reaction_time(tr, 1.0, 2.5, target, o) == pytest.approx(0.3, abs=1 / FPS)
    # 相手が打つ前（react_lead_s の中）に動き出した（読んで動いた）なら負
    tr = _react_track(np.where(k >= 27, 2.0, 0.0))
    assert reaction_time(tr, 1.0, 2.5, target, o) == pytest.approx(-0.1, abs=1 / FPS)
    # 探す範囲の始めから動いていたら、前の動きの続きで分からない
    tr = _react_track(np.where(k >= 10, 2.0, 0.0))
    assert reaction_time(tr, 1.0, 2.5, target, o) is None
    # 打つ所と逆へ動いた・遅い動きは、動き出しにしない
    assert reaction_time(_react_track(np.where(k >= 39, -2.0, 0.0)), 1.0, 2.5, target, o) is None
    assert reaction_time(_react_track(np.where(k >= 39, 0.5, 0.0)), 1.0, 2.5, target, o) is None
    # react_hold_s（3 コマ）より短い動きは飛ばし、次の続いた動きをとる
    short = np.where((k >= 33) & (k < 35), 2.0, 0.0) + np.where(k >= 45, 2.0, 0.0)
    assert reaction_time(_react_track(short), 1.0, 2.5, target, o) == pytest.approx(0.5, abs=1 / FPS)
    # 打つ所に着いている（arrive_m 以内）なら、動いていても動き出しにしない
    assert reaction_time(_react_track(np.where(k >= 39, 2.0, 0.0)), 1.0, 2.5, np.array([0.1, 0.0]), o) is None
    # 窓の終わりにかかって続く長さが足りない動きも数えない
    assert reaction_time(_react_track(np.where(k >= 59, 2.0, 0.0)), 1.0, 2.0, target, o) is None


def test_reaction_time_on_jittery_player():
    """S3：揺れの大きい選手は、揺れの速さの山（1.5 m/s）を動き出しにせず、続く本当の動き出しの始めをとる。"""
    import pytest

    from smash_speed.footwork import react_factor, reaction_time

    o = FootworkOptions()
    target = np.array([3.0, 0.0])
    k = np.arange(90)
    # 1.1 秒に 4 コマの揺れの山、1.5 秒から 1.2 m/s → 1.6 秒から 3 m/s で動き出す
    vx = np.where((k >= 33) & (k < 37), 1.5, 0.0) + np.where((k >= 45) & (k < 48), 1.2, 0.0) + np.where(k >= 48, 3.0, 0.0)
    tr = _react_track(vx)
    # 揺れの見積もりがない・小さい選手は今までどおり（揺れの山を動き出しにする）
    assert reaction_time(tr, 1.0, 2.8, target, o) == pytest.approx(0.1, abs=1 / FPS)
    assert reaction_time(tr.assign(jitter_m=0.03), 1.0, 2.8, target, o) == pytest.approx(0.1, abs=1 / FPS)
    # 揺れが大きい（0.1 m → 2 倍の 2 m/s で確かめる）と、本当の動き出しの、1 m/s を超えた始めまで戻る
    assert react_factor(tr.assign(jitter_m=0.1), o) == pytest.approx(2.0)
    assert react_factor(tr.assign(jitter_m=0.06), o) == pytest.approx(1.5)
    assert reaction_time(tr.assign(jitter_m=0.1), 1.0, 2.8, target, o) == pytest.approx(0.5, abs=1 / FPS)
    # 使わない設定なら前のとおり
    assert reaction_time(tr.assign(jitter_m=0.1), 1.0, 2.8, target,
                         FootworkOptions(react_jitter_ref_m=0.0)) == pytest.approx(0.1, abs=1 / FPS)


def test_reaction_time_is_not_early_on_jittery_synthetic_players():
    """S3：合成の揺れ 3 倍で、動き出しの 90% 点・早めに出るかたよりが、揺れに合わせないときより小さい。揺れなしは同じ。"""
    before = FootworkOptions(react_jitter_ref_m=0.0)
    rough = synthetic_benchmark(n_sessions=2, n_rallies=4, noise_scale=3.0)
    rough_before = synthetic_benchmark(n_sessions=2, n_rallies=4, noise_scale=3.0, o=before)
    assert rough["reaction_s"]["p90_abs"] < rough_before["reaction_s"]["p90_abs"], (rough_before, rough)
    assert rough["reaction_s"]["bias"] > rough_before["reaction_s"]["bias"]
    assert rough["reaction_s"]["n"] >= 0.8 * rough_before["reaction_s"]["n"]
    calm = synthetic_benchmark(n_sessions=1, n_rallies=4, noise_scale=0.0)
    assert calm["reaction_s"] == synthetic_benchmark(n_sessions=1, n_rallies=4, noise_scale=0.0, o=before)["reaction_s"]


def test_reaction_time_refined_with_less_smoothed_speed():
    """S4：ならした速さが 2 コマ早く 1 m/s を超えても、弱くならした速さで本当に超えたコマまで詰める（``react_refine_max_s`` まで）。"""
    import pytest

    from smash_speed.footwork import reaction_time

    o = FootworkOptions()
    target = np.array([3.0, 0.0])
    k = np.arange(90)
    # ならした速さは 1.3 秒から、弱くならした速さは 1.366 秒から 1 m/s を超える
    tr = _react_track(np.where(k >= 39, 2.0, 0.0)).assign(vx_fine=np.where(k >= 41, 2.0, 0.0), vy_fine=0.0)
    assert reaction_time(tr, 1.0, 2.5, target, o) == pytest.approx(0.3 + 2 / FPS, abs=1e-6)
    # 詰めるのは react_refine_max_s（0.1 秒 = 3 コマ）まで。その中で超えなければ、見つけた時刻のまま
    late = tr.assign(vx_fine=np.where(k >= 45, 2.0, 0.0))
    assert reaction_time(late, 1.0, 2.5, target, o) == pytest.approx(0.3, abs=1e-6)
    # 打つ所と逆へ向かう弱くならした速さは数えない
    away = tr.assign(vx_fine=np.where(k >= 41, 2.0, np.where(k >= 39, -2.0, 0.0)))
    assert reaction_time(away, 1.0, 2.5, target, o) == pytest.approx(0.3 + 2 / FPS, abs=1e-6)
    # 使わない設定・弱くならした速さがない（古い形）なら前のとおり
    assert reaction_time(tr, 1.0, 2.5, target, FootworkOptions(react_refine_max_s=0.0)) == pytest.approx(0.3, abs=1e-6)
    assert reaction_time(tr.drop(columns=["vx_fine", "vy_fine"]), 1.0, 2.5, target, o) == pytest.approx(0.3, abs=1e-6)


def test_reaction_time_not_early_on_clean_lunge():
    """S4：揺れのない枠で、最小躍度の踏み込みの動き出しが、正解（ならさない足元）より 1 コマを超えて早く出ない。"""
    feet = {"h": np.tile([-3.0, 0.0], (len(T), 1)), "o": _lunge([2.0, -1.0], [4.5, 1.5], 1.25, 0.9)}
    cam = rally_camera(CFG)
    target = np.array([4.5, 1.5])
    truth = shot_footwork(truth_track(T, feet["o"]), 2.6, 1.0, None, target)["reaction_s"]
    after = shot_footwork(player_tracks(_quiet(feet, camera=cam), cam)[("o", 0)], 2.6, 1.0, None, target)["reaction_s"]
    o = FootworkOptions(react_refine_max_s=0.0)
    before = shot_footwork(player_tracks(_quiet(feet, camera=cam), cam, o=o)[("o", 0)], 2.6, 1.0, None, target, o)["reaction_s"]
    assert before < truth - 1.5 / FPS        # 詰めないと 2 コマほど早い
    assert abs(after - truth) <= 1.01 / FPS, (truth, before, after)


def _lunge(a, b, t0, dur):
    """``t0`` から ``dur`` 秒かけて ``a`` → ``b`` へ最小躍度で動く足元（本当の最高の速さは 1.875 × 距離 ÷ 長さ）。"""
    k = np.clip((T - t0) / dur, 0, 1)
    s = (10 * k ** 3 - 15 * k ** 4 + 6 * k ** 5)[:, None]
    return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * s


def test_move_distance_brings_back_the_shaved_window_ends():
    """S5：ならしで窓の両端（踏み込んで打つ所・戻って構えた所）が内側へ寄った分の道のりを戻す。"""
    off = FootworkOptions(dist_end_k=0.0)
    # 相手が 1.0 秒に打ち、構えた所から横へ 2.5 m 踏み込んで 2.6 秒に打ち、すぐ戻る（合成ラリーと同じく、着くのが打つ時刻）
    out = _lunge([2.5, -1.0], [2.5, 1.5], 1.8, 0.8)
    back = _lunge([0.0, 0.0], [0.0, -1.5], 2.6, 0.8)
    xy = np.where((T >= 2.6)[:, None], out + back, out)
    feet = {"h": np.tile([-3.0, 0.0], (len(T), 1)), "o": xy}
    true = shot_footwork(truth_track(T, xy), 2.6, 1.0, None, None)["move_distance_m"]
    # 横のカメラは、奥行きの向きに走ると浮いた高さが 0.3 m ほど出て「跳んだ」になるので、角のカメラで見る
    cam = corner_rally_camera()
    lt = player_tracks(_quiet(feet, camera=cam), cam)[("o", 0)]
    before = shot_footwork(lt, 2.6, 1.0, None, None, off)["move_distance_m"]
    after = shot_footwork(lt, 2.6, 1.0, None, None)["move_distance_m"]
    assert before < true - 0.15, (before, true)            # ならすと短く出る
    assert abs(after - true) < 0.5 * abs(before - true), (before, after, true)
    assert after <= true + 0.1
    # 止まっている選手・まっすぐ一定の速さの選手には足さない（加速度がない）
    still = {"h": np.tile([-3.0, 0.0], (len(T), 1)), "o": np.tile([3.0, 0.5], (len(T), 1))}
    tr = player_tracks(_quiet(still), rally_camera(CFG))[("o", 0)]
    assert shot_footwork(tr, 3.0, 2.0, None, None)["move_distance_m"] == shot_footwork(tr, 3.0, 2.0, None, None, off)[
        "move_distance_m"]
    walk = {"h": np.tile([-3.0, 0.0], (len(T), 1)), "o": _walk([2.0, -2.0], [2.0, 2.0], 0.0, 6.0)}
    tr = player_tracks(_quiet(walk), rally_camera(CFG))[("o", 0)]
    a = shot_footwork(tr, 4.0, 2.0, None, None)["move_distance_m"]
    assert a == pytest.approx(shot_footwork(tr, 4.0, 2.0, None, None, off)["move_distance_m"], abs=0.01)
    # 打つ所で高く跳んだ本は、終わりの端を戻さない（跳んだ所で足元が飛ぶ）
    from smash_speed.footwork import _end_gain
    assert _end_gain(lt, lt[(lt["t"] >= 1.0) & (lt["t"] <= 2.6)], 2.6, FootworkOptions()) > 0.1
    jt = player_tracks(_quiet(feet, {"o": _bump(2.6, 0.4, 0.5)}, cam), cam)[("o", 0)]
    assert jt["jump_lift"].max() > 0.3
    assert _end_gain(jt, jt[(jt["t"] >= 1.0) & (jt["t"] <= 2.6)], 2.6, FootworkOptions()) < 0.02
    # 正解の足元（ならしていない）には足さない
    assert _end_gain(truth_track(T, xy), truth_track(T, xy).iloc[30:79], 2.6, FootworkOptions()) == 0.0


def test_end_gain_weakened_for_shaky_players():
    """S18：窓の位置の揺れが大きい選手ほど、端の戻しを弱める（0.07 m までそのまま、0.18 m 以上で戻さない）。"""
    from smash_speed.footwork import _end_gain
    out = _lunge([2.5, -1.0], [2.5, 1.5], 1.8, 0.8)
    back = _lunge([0.0, 0.0], [0.0, -1.5], 2.6, 0.8)
    xy = np.where((T >= 2.6)[:, None], out + back, out)
    cam = corner_rally_camera()
    lt = player_tracks(_quiet({"h": np.tile([-3.0, 0.0], (len(T), 1)), "o": xy}, camera=cam), cam)[("o", 0)]

    def gain(jit, o=None):
        w = lt[(lt["t"] >= 1.0) & (lt["t"] <= 2.6)].assign(jitter_m=jit)
        return _end_gain(lt, w, 2.6, o or FootworkOptions())

    full = gain(0.0, FootworkOptions(dist_end_jitter_m=None))
    assert full > 0.1
    assert gain(0.0) == pytest.approx(full) and gain(0.07) == pytest.approx(full)
    assert gain(0.125) == pytest.approx(full / 2, rel=0.01)
    assert gain(0.18) == 0.0 and gain(0.3) == 0.0
    assert gain(0.3, FootworkOptions(dist_end_jitter_m=None)) == pytest.approx(full)


def test_move_distance_not_too_long_for_shaky_corner_camera():
    """S18：揺れ 3 倍の角のカメラで、端の戻しの後に移動距離が長めに出すぎない（揺れで長く出る分と打ち消し合う）。"""
    old = FootworkOptions(dist_end_jitter_m=None, dist_end_jitter_rel=None)
    cam = corner_rally_camera()
    a = synthetic_benchmark(n_sessions=1, n_rallies=4, camera=cam, noise_scale=3.0)["move_distance_m"]
    b = synthetic_benchmark(n_sessions=1, n_rallies=4, camera=cam, noise_scale=3.0, o=old)["move_distance_m"]
    assert b["bias"] > 0.05, b
    assert abs(a["bias"]) < 0.05 and abs(a["bias"]) < abs(b["bias"]), (a, b)
    assert a["p90_abs"] <= b["p90_abs"] + 0.01


def test_end_gain_weakened_for_box_shift_on_screen():
    """S21：画面の横の足元の揺れ ÷ 枠の高さが大きい選手ほど、端の戻しを弱める（0.008 までそのまま、0.035 以上で戻さない）。
    床の上の揺れ（S18）と小さい方を使う。"""
    from smash_speed.footwork import _end_gain
    out = _lunge([2.5, -1.0], [2.5, 1.5], 1.8, 0.8)
    back = _lunge([0.0, 0.0], [0.0, -1.5], 2.6, 0.8)
    xy = np.where((T >= 2.6)[:, None], out + back, out)
    cam = corner_rally_camera()
    lt = player_tracks(_quiet({"h": np.tile([-3.0, 0.0], (len(T), 1)), "o": xy}, camera=cam), cam)[("o", 0)]
    assert lt["jitter_rel"].notna().all() and lt["jitter_rel"].max() < 0.008

    def gain(rel, jit=0.0, o=None):
        w = lt[(lt["t"] >= 1.0) & (lt["t"] <= 2.6)].assign(jitter_m=jit, jitter_rel=rel)
        return _end_gain(lt, w, 2.6, o or FootworkOptions())

    full = gain(0.0, o=FootworkOptions(dist_end_jitter_rel=None))
    assert full > 0.1
    assert gain(0.0) == pytest.approx(full) and gain(0.008) == pytest.approx(full)
    assert gain(0.0215) == pytest.approx(full / 2, rel=0.01)
    assert gain(0.035) == 0.0 and gain(0.05) == 0.0
    assert gain(0.05, o=FootworkOptions(dist_end_jitter_rel=None)) == pytest.approx(full)
    # 床の上の揺れで半分・画面の揺れで 4 分の 1 なら、小さい方の 4 分の 1
    assert gain(0.02825, jit=0.125) == pytest.approx(full / 4, rel=0.01)
    assert gain(0.0, jit=0.125) == pytest.approx(full / 2, rel=0.01)


def test_jitter_rel_scales_with_box_noise():
    """S21：画面の横の足元の揺れ ÷ 枠の高さは、合成の揺れの倍率に比例し、カメラによらない（床の上の揺れは奥行きで変わる）。"""
    t = np.arange(0, 20, 1 / 30)
    feet = {"h": np.column_stack([-3 + 0.8 * np.sin(t), 0.6 * np.cos(0.7 * t)]),
            "o": np.column_stack([3 + 0.8 * np.sin(1.3 * t), 0.6 * np.cos(0.9 * t)])}
    for cam in (rally_camera(CFG), corner_rally_camera()):
        for scale in (1.0, 3.0):
            obs = observe_players(t, feet, cam, np.random.default_rng(1), jitter=0.005 * scale, outlier=0.04 * scale,
                                  drift=0.01 * scale, swing=0.0)
            for key, tr in player_tracks(obs, cam).items():
                rel = float(np.nanmedian(tr["jitter_rel"]))
                assert rel == pytest.approx(0.0068 * scale, rel=0.25), (cam, scale, key, rel)


def test_move_distance_not_too_long_for_shaky_side_camera():
    """S21：揺れ 3 倍の横のカメラで、移動距離が長めに出すぎない（打つときの枠の横ずれで長く出る分を、端の戻しの弱めで打ち消す）。"""
    old = FootworkOptions(dist_end_jitter_rel=None)
    a = synthetic_benchmark(n_sessions=2, n_rallies=5, seed=1, noise_scale=3.0)["move_distance_m"]
    b = synthetic_benchmark(n_sessions=2, n_rallies=5, seed=1, noise_scale=3.0, o=old)["move_distance_m"]
    assert b["bias"] > 0.05, b
    assert abs(a["bias"]) < 0.05 and abs(a["bias"]) < abs(b["bias"]), (a, b)
    assert a["p90_abs"] <= b["p90_abs"] + 0.01


def test_move_distance_bias_halved_on_synthetic_rallies():
    """S5：合成ラリーの 1 本ごとの移動距離の短めが、揺れなしで半分以下になる。"""
    off = FootworkOptions(dist_end_k=0.0)
    for cam in (rally_camera(CFG), corner_rally_camera()):
        a = synthetic_benchmark(n_sessions=1, n_rallies=4, camera=cam, noise_scale=0.0)["move_distance_m"]
        b = synthetic_benchmark(n_sessions=1, n_rallies=4, camera=cam, noise_scale=0.0, o=off)["move_distance_m"]
        assert b["bias"] < -0.1
        assert abs(a["bias"]) <= 0.5 * abs(b["bias"]), (a, b)
        assert a["p90_abs"] <= b["p90_abs"]


def test_recovery_seen_on_short_visit_to_base():
    """S8：打った後、いちばんいた所へ短く立ち寄ってすぐ次へ動く選手。移動距離用のならした位置では立ち寄りが丸まって
    「戻っていない」になるが、弱くならした位置なら正解から 1 コマ以内で戻った時刻が出る。"""
    out = _lunge([3.0, 0.0], [3.0, 2.5], 1.8, 0.8)
    back = _lunge([0.0, 0.0], [0.0, -2.2], 2.6, 0.6)      # 3.2 秒に、いちばんいた所の 0.3 m 手前まで戻り
    again = _lunge([0.0, 0.0], [0.0, 2.0], 3.2, 0.6)      # すぐ次の球へ動く
    xy = out + np.where((T >= 2.6)[:, None], back, 0.0) + np.where((T >= 3.2)[:, None], again, 0.0)
    feet = {"h": np.tile([-3.0, 0.0], (len(T), 1)), "o": xy}
    base = np.array([3.0, 0.0])
    truth = shot_footwork(truth_track(T, xy), 2.6, 1.0, 3.9, base)["recovery_s"]
    assert 0.35 < truth < 0.5
    off = FootworkOptions(recover_sigma_s=0.0)
    for cam in (corner_rally_camera(), rally_camera(CFG)):
        players = _quiet(feet, camera=cam)
        after = shot_footwork(player_tracks(players, cam)[("o", 0)], 2.6, 1.0, 3.9, base)["recovery_s"]
        assert after is not None and abs(after - truth) <= 1 / FPS + 0.002, (truth, after)   # 値は 1 ms に丸める
        # 前のとおり（移動距離用の位置）では戻っていないことになる
        assert shot_footwork(player_tracks(players, cam, o=off)[("o", 0)], 2.6, 1.0, 3.9, base, off)["recovery_s"] is None


def test_recovery_time_closer_on_synthetic_rallies():
    """S8：合成ラリーの戻るまでの時間の差が、揺れなし・2 倍で、移動距離用の位置で見るより小さい。"""
    off = FootworkOptions(recover_sigma_s=0.0)
    for cam in (rally_camera(CFG), corner_rally_camera()):
        for noise in (0.0, 2.0):
            a = synthetic_benchmark(n_sessions=1, n_rallies=4, camera=cam, noise_scale=noise)["recovery_s"]
            b = synthetic_benchmark(n_sessions=1, n_rallies=4, camera=cam, noise_scale=noise, o=off)["recovery_s"]
            assert a["n"] >= b["n"]
            assert a["p90_abs"] < b["p90_abs"] and abs(a["bias"]) < abs(b["bias"]), (noise, a, b)


def test_peak_restore_brings_back_the_smoothed_peak():
    """S1：ならして削れた 1 回の踏み込みの最高の速さを戻す。止まっている・跳んだ・窓の端の山は戻さない。"""
    from smash_speed.footwork import peak_restore

    o, off = FootworkOptions(), FootworkOptions(restore_peak=False)
    for dist, dur in ((2.0, 0.6), (3.0, 0.8), (1.2, 0.5)):
        true = 1.875 * dist / dur
        feet = {"h": np.tile([-3.0, 0.0], (len(T), 1)), "o": _lunge([2.5, -1.0], [2.5, -1.0 + dist], 2.0, dur)}
        for cam in (rally_camera(CFG), corner_rally_camera()):
            tr = player_tracks(_quiet(feet, camera=cam), cam)[("o", 0)]
            plain = peak_restore(tr, 1.6, 3.2, off)
            fixed = peak_restore(tr, 1.6, 3.2, o)
            assert plain < 0.9 * true, (dist, dur, plain, true)        # ならすと低く出る
            assert abs(fixed - true) < 0.12 * true, (dist, dur, fixed, true)
            assert shot_footwork(tr, 3.2, 1.6, None, None, o)["move_peak_mps"] == round(fixed, 2)
            # 山が窓の端にかかる（窓が動きの途中で終わる）なら戻さない
            t1 = 2.0 + dur / 2 + 0.05
            assert peak_restore(tr, 1.6, t1, o) == peak_restore(tr, 1.6, t1, off)
    # 正解の足元（ならしていない）はそのまま
    tr = truth_track(T, _lunge([0.0, 0.0], [2.0, 0.0], 2.0, 0.6))
    assert peak_restore(tr, 1.6, 3.2, o) == peak_restore(tr, 1.6, 3.2, off) == float(tr["peak_speed"].max())
    # 止まっている選手の揺れは大きくしない
    still = {"h": np.tile([-3.0, 0.0], (len(T), 1)), "o": np.tile([3.0, 0.5], (len(T), 1))}
    pl = observe_players(T, still, rally_camera(CFG), np.random.default_rng(3), jitter=0.01, outlier_rate=0, drift=0,
                         swing=0)
    tr = player_tracks(pl, rally_camera(CFG))[("o", 0)]
    for t0 in (0.5, 2.0, 3.5):
        assert peak_restore(tr, t0, t0 + 1.0, o) == peak_restore(tr, t0, t0 + 1.0, off)
    # 打つ前後に高く浮いた（跳んだ）本は戻さない
    feet = {"h": np.tile([-3.0, 0.0], (len(T), 1)), "o": _lunge([2.5, -1.0], [2.5, 1.0], 2.0, 0.6)}
    tr = player_tracks(_quiet(feet, {"o": _bump(3.0, 0.4, 0.5)}), rally_camera(CFG))[("o", 0)]
    assert peak_restore(tr, 1.6, 3.05, o) == peak_restore(tr, 1.6, 3.05, off)
    assert peak_restore(tr.iloc[:0], 1.6, 3.05, o) is None


def test_window_medians_same_as_one_by_one():
    """まとめて計算した中央値・平均が、1 コマずつ計算したのとまったく同じ（空欄・抜けたコマ・端も）。"""
    rng = np.random.default_rng(5)
    t = np.sort(rng.choice(np.arange(400), 330, replace=False)) / 30.0
    v = rng.normal(500, 80, len(t))
    v[rng.uniform(size=len(t)) < 0.1] = np.nan
    v[60:85] = np.nan
    for a, b in ((-0.45, -0.15), (0.15, 0.3), (0.3, 0.75)):
        lo, hi = np.searchsorted(t, t + a), np.searchsorted(t, t + b)
        for finite_t in (False, True):
            med, mid = _window_medians(t, v, lo, hi, finite_t)
            for i in range(len(t)):
                x, tx = v[lo[i]:hi[i]], t[lo[i]:hi[i]]
                ok = np.isfinite(x)
                if ok.sum() < 2:
                    assert np.isnan(med[i]) and np.isnan(mid[i])
                else:
                    assert med[i] == np.median(x[ok]) and mid[i] == np.mean(tx[ok] if finite_t else tx)


def test_peak_restore_weakened_for_shaky_players():
    """S19：窓の位置の揺れが大きい選手ほど、最高の速さの戻す分を弱める（0.07 m までそのまま、0.22 m 以上で戻さない）。"""
    from smash_speed.footwork import peak_restore

    feet = {"h": np.tile([-3.0, 0.0], (len(T), 1)), "o": _lunge([2.5, -1.0], [2.5, 1.0], 2.0, 0.6)}
    tr = player_tracks(_quiet(feet, camera=corner_rally_camera()), corner_rally_camera())[("o", 0)]
    plain = peak_restore(tr, 1.6, 3.2, FootworkOptions(restore_peak=False))
    old = FootworkOptions(restore_jitter_m=None)

    def peak(jit, o=None):
        return peak_restore(tr.assign(jitter_m=jit), 1.6, 3.2, o or FootworkOptions())

    full = peak(0.0, old)
    assert full > plain + 0.5
    assert peak(0.0) == pytest.approx(full) and peak(0.07) == pytest.approx(full)
    assert peak(0.145) == pytest.approx((plain + full) / 2, rel=0.01)
    assert peak(0.22) == pytest.approx(plain) and peak(0.4) == pytest.approx(plain)
    assert peak(0.4, old) == pytest.approx(full)
    # 揺れが出ていない（列がない・すべて空）ときはそのまま戻す
    assert peak_restore(tr.drop(columns="jitter_m"), 1.6, 3.2, FootworkOptions()) == pytest.approx(full)
    assert peak(np.nan) == pytest.approx(full)


def test_peak_restore_at_window_start_is_partial():
    """S23：山が窓の始めの端に近い本は、戻す分を 0.75 倍で戻す。打つ時刻の側の端は戻さないまま。"""
    from smash_speed.footwork import peak_restore

    feet = {"h": np.tile([-3.0, 0.0], (len(T), 1)), "o": _lunge([2.5, -1.0], [2.5, 1.0], 2.0, 0.6)}
    for cam in (rally_camera(CFG), corner_rally_camera()):
        tr = player_tracks(_quiet(feet, camera=cam), cam)[("o", 0)]
        w = tr[(tr["t"] >= 1.6) & (tr["t"] <= 3.2)]
        t0 = float(w["t"].iloc[int(np.argmax(w["peak_speed"].to_numpy()))]) - 0.03   # 動きの山の直前から始まる窓
        plain = peak_restore(tr, t0, 3.2, FootworkOptions(restore_peak=False))
        full = peak_restore(tr, t0, 3.2, FootworkOptions(restore_edge_start_gain=1.0))
        assert full > plain + 0.3, (plain, full)
        assert peak_restore(tr, t0, 3.2, FootworkOptions()) == pytest.approx(plain + 0.75 * (full - plain))
        assert peak_restore(tr, t0, 3.2, FootworkOptions(restore_edge_start_gain=0.0)) == plain
        # 揺れで弱める分とはかけ合わせる
        half = peak_restore(tr.assign(jitter_m=0.145), t0, 3.2, FootworkOptions())
        assert half == pytest.approx(plain + 0.375 * (full - plain), rel=0.01)


def test_peak_restore_short_quick_step():
    """S24：0.55 m を 0.35 秒で踏み込む短く速い動きも戻す（位置の差が 0.5 m に届かず戻していなかった）。
    揺れの大きい選手は、位置の差の下限を揺れの 5 倍（0.5 m まで）に上げて戻さない。"""
    from smash_speed.footwork import peak_restore

    feet = {"h": np.tile([-3.0, 0.0], (len(T), 1)), "o": _lunge([2.5, -0.3], [2.5, 0.25], 2.0, 0.35)}
    true = 1.875 * 0.55 / 0.35
    for cam in (rally_camera(CFG), corner_rally_camera()):
        tr = player_tracks(_quiet(feet, camera=cam), cam)[("o", 0)]
        plain = peak_restore(tr, 1.6, 3.2, FootworkOptions(restore_peak=False))
        old = peak_restore(tr, 1.6, 3.2, FootworkOptions(restore_min_m=0.5))
        new = peak_restore(tr, 1.6, 3.2, FootworkOptions())
        assert old == plain and plain < true - 1.0, (plain, true)
        assert abs(new - true) < 0.5 * abs(plain - true), (plain, new, true)
        # 揺れ 0.06 m なら下限 0.3 m のまま、0.1 m なら 0.5 m に上がって戻さない
        assert peak_restore(tr.assign(jitter_m=0.06), 1.6, 3.2, FootworkOptions(restore_jitter_m=None)) == new
        assert peak_restore(tr.assign(jitter_m=0.1), 1.6, 3.2, FootworkOptions(restore_jitter_m=None)) == plain


def test_move_peak_not_worse_for_shaky_corner_camera():
    """S19：揺れ 3 倍の角のカメラで、1 本ごとの最高の速さの戻しが差を大きくしない（戻しすぎて高く出ていた）。"""
    cam = corner_rally_camera()
    a = synthetic_benchmark(n_sessions=1, n_rallies=4, camera=cam, noise_scale=3.0)["move_peak_mps"]
    b = synthetic_benchmark(n_sessions=1, n_rallies=4, camera=cam, noise_scale=3.0,
                            o=FootworkOptions(restore_jitter_m=None))["move_peak_mps"]
    assert a["median_abs"] < b["median_abs"] - 0.1 and a["p90_abs"] <= b["p90_abs"], (a, b)


def test_quad_baseline_follows_acceleration():
    """S10：2 次式の基準は、加速する動きを追い、真ん中の短い跳びは基準に入れない。"""
    from smash_speed.footwork import _gap_baseline, _quad_baseline

    v = 300.0 + 0.5 * 400.0 * np.clip(T - 2.0, 0, None) ** 2      # 2 秒から 400 px/s² で動き出す
    k = (T > 1.6) & (T < 2.6)
    assert np.abs(_quad_baseline(T, v, 0.15, 0.45) - v)[k].max() < 3.0
    assert np.abs(_gap_baseline(T, v, 0.15, 0.45) - v)[k].max() > 8.0
    # 動き出してすぐ 20 px 跳ぶ：跳んだ所の基準との差が 20 px に近い（直線の基準は動きの分だけずれる）
    hop = v - 20.0 * _bump(2.2, 1.0, 0.24)
    i = int(np.argmin(np.abs(T - 2.2)))
    assert abs(_quad_baseline(T, hop, 0.15, 0.45)[i] - hop[i] - 20.0) < 3.0
    assert abs(_gap_baseline(T, hop, 0.15, 0.45)[i] - hop[i] - 20.0) > 8.0
    # 片側しかない端は直線の基準と同じ
    assert _quad_baseline(T, v, 0.15, 0.45)[0] == _gap_baseline(T, v, 0.15, 0.45)[0]


def _start_moving(d):
    """(-3, 0) に止まっていて、1.85 秒から 4 m/s² で向き ``d`` へ動き出す足元。"""
    return np.array([-3.0, 0.0]) + np.outer(0.5 * 4.0 * np.clip(T - 1.85, 0, None) ** 2, d)


def test_split_step_found_while_starting_to_move():
    """S10：相手が打つ少し前から動き出しながら 8 cm 跳ぶ。角のカメラから遠ざかる向きは、前（直線の基準）は見落とした。"""
    cam = corner_rally_camera()
    lift = {"h": _bump(2.0, 0.08, 0.24)}
    still = np.tile([3.0, 0.5], (len(T), 1))
    for d in ([1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]):
        xy = _start_moving(d)
        r = shot_footwork(player_tracks(_quiet({"h": xy, "o": still}, lift, cam), cam)[("h", 0)], 2.9, 2.0, None, xy[0])
        assert r["split_step"] is True, d
        assert abs(r["split_height_m"] - 0.08) < 0.015 and abs(r["split_dt_s"]) <= 0.04, (d, r)
        # 跳ばずに動き出すだけなら、スプリットステップなし
        r = shot_footwork(player_tracks(_quiet({"h": xy, "o": still}, camera=cam), cam)[("h", 0)], 2.9, 2.0, None,
                          xy[0])
        assert r["split_step"] is False, d
    old = FootworkOptions(split_quadratic=False)
    xy = _start_moving([1.0, 0.0])
    tr = player_tracks(_quiet({"h": xy, "o": still}, lift, cam), cam, o=old)[("h", 0)]
    assert shot_footwork(tr, 2.9, 2.0, None, xy[0], old)["split_step"] is False


def test_split_recall_up_on_corner_camera_synthetic_rallies():
    """S10：合成ラリーの角のカメラ（揺れ 0・1 倍）で、スプリットステップの見落としが減り、誤りが増えない。
    ほかの列（反応・移動・戻り・ジャンプ）は変わらない。"""
    old = FootworkOptions(split_quadratic=False)
    cam = corner_rally_camera()
    new_n, old_n = np.zeros(3, int), np.zeros(3, int)
    for noise in (0.0, 1.0):
        a = synthetic_benchmark(camera=cam, noise_scale=noise, seed=1)
        b = synthetic_benchmark(camera=cam, noise_scale=noise, seed=1, o=old)
        new_n += [a["split"][c] for c in ("tp", "fp", "fn")]
        old_n += [b["split"][c] for c in ("tp", "fp", "fn")]
        for c in ("reaction_s", "move_distance_m", "move_peak_mps", "prep_s", "recovery_s", "jump"):
            assert a[c] == b[c], (noise, c)
    assert old_n[2] >= 4 and new_n[2] <= old_n[2] / 2, (new_n, old_n)
    assert new_n[1] <= old_n[1] + 1, (new_n, old_n)


def test_height_noise_moves_only_box_top():
    """S11：``height_noise`` は枠の上の辺だけを揺らし、既定の 0 では前と同じ（乱数も引かない）。"""
    cam = corner_rally_camera()
    feet = {"h": _walk((-4.0, 0.5), (-2.0, -1.0), 1.0, 3.0)}
    rng_a, rng_b, rng_c = (np.random.default_rng(5) for _ in range(3))
    a = observe_players(T, feet, cam, rng_a)
    b = observe_players(T, feet, cam, rng_b, height_noise=0.0)
    c = observe_players(T, feet, cam, rng_c, height_noise=0.012)
    pd.testing.assert_frame_equal(a, b)
    assert rng_a.random() == rng_b.random()
    pd.testing.assert_frame_equal(a.drop(columns="y0"), c.drop(columns="y0"))
    h = (a["v"] - a["y0"]).to_numpy(float)
    rel = (a["y0"] - c["y0"]).to_numpy(float) / h
    assert 0.009 < float(np.std(rel)) < 0.015
    assert abs(float(np.mean(rel))) < 0.003


def test_lift_sensitivity_matches_projection():
    """S12：浮いた高さ 1 m あたりの床の位置のずれは、高さ h の足を床にあると見たときのずれ ÷ h に合う。"""
    from smash_speed.footwork import lift_sensitivity

    for cam in (rally_camera(CFG), corner_rally_camera()):
        C = cam.center
        g = pd.DataFrame({"x": [-5.0, -2.0, 1.0, 4.0], "y": [-2.0, 0.0, 1.5, 2.0]})
        s = lift_sensitivity(g, cam)
        h = 0.02
        for (x, y), si in zip(g[["x", "y"]].to_numpy(float), s):
            # 高さ h の点を通る、カメラからの光線が床に届く所
            P = np.array([x, y, h])
            G = C + (P - C) * C[2] / (C[2] - h)
            assert abs(np.hypot(G[0] - x, G[1] - y) / h - si) < 0.02 * si
    side = lift_sensitivity(pd.DataFrame({"x": [-6.0, 6.0], "y": [2.5, 2.5]}), rally_camera(CFG))
    assert (side < 4.0).all()      # 横の高いカメラはコート全体でずれにくい側
    corner = lift_sensitivity(pd.DataFrame({"x": [5.0], "y": [2.0]}), corner_rally_camera())
    assert (corner > 4.0).all()    # 角の低いカメラの奥はずれやすい側


def test_fill_both_improves_side_camera_and_keeps_corner():
    """S12：横のカメラ（ずれにくい）では、2 次式の基準でも浮いたコマだけ補うと移動距離・最高の速さ・反応が正解に近づき、
    角のカメラ（ほとんどずれやすい側）はほぼ変わらない。"""
    old = FootworkOptions(fill_both_max_sens=0)
    a = synthetic_benchmark(seed=0)
    b = synthetic_benchmark(seed=0, o=old)
    for c in ("move_distance_m", "move_peak_mps", "reaction_s"):
        assert a[c]["p90_abs"] < b[c]["p90_abs"], (c, a[c], b[c])
    assert a["move_distance_m"]["p90_abs"] < 0.8 * b["move_distance_m"]["p90_abs"]
    assert a["split"]["fp"] <= b["split"]["fp"] and a["jump"] == b["jump"]
    cam = corner_rally_camera()
    a = synthetic_benchmark(seed=0, camera=cam)
    b = synthetic_benchmark(seed=0, camera=cam, o=old)
    for c in ("move_distance_m", "move_peak_mps", "reaction_s", "recovery_s"):
        assert abs(a[c]["p90_abs"] - b[c]["p90_abs"]) <= 0.05 * b[c]["p90_abs"] + 1e-9, (c, a[c], b[c])
    assert a["split"] == b["split"] and a["jump"] == b["jump"]


def _split_with_head_noise(cam, seed, kind, h, o=None):
    """止まった o の選手の、2.0 秒の 0.05 秒前を山にした動き（``kind``：jump は 0.24 秒跳ぶ、foot は枠の下の辺だけ、
    head は上の辺だけが h [m] ぶん上がる）を、枠の上の辺の揺れ 1.2% の下で見て、スプリットステップとしたか。"""
    feet = {"h": np.tile([-3.0, 0.0], (len(T), 1)), "o": np.tile([3.0, 0.5], (len(T), 1))}
    d = observe_players(T, feet, cam, np.random.default_rng(seed), jitter=0, outlier_rate=0, drift=0, swing=0,
                        lift={"o": _bump(1.95, h, 0.24)} if kind == "jump" else None, height_noise=0.012)
    if kind in ("foot", "head"):
        m = d["side"] == "o"
        b = _bump(1.95, h / 1.75, 0.24) * (d.loc[m, "v"] - d.loc[m, "y0"]).to_numpy(float)   # 枠の高さ 1.75 m
        for c in (("y0",) if kind == "head" else ("v", "y1")):
            d.loc[m, c] = d.loc[m, c].to_numpy(float) - b
    tr = player_tracks(d, cam, o=o)[("o", 0)]
    return bool(shot_footwork(tr, 2.8, 2.0, None, np.array([3.0, 0.5]), o)["split_step"])


def test_head_noise_estimate():
    """S13：頭と足の差の揺れの見積もりは、枠の上の辺の揺れ（``height_noise`` × 枠の高さ 1.75 m）に合い、揺れなしでは 0 に近い。"""
    from smash_speed.footwork import _head_noise, _lift_parts

    cam = corner_rally_camera()
    feet = {"o": _walk((3.0, 0.5), (5.0, -1.5), 2.0, 3.5)}
    for hn, lo, hi in ((0.0, 0.0, 0.002), (0.012, 0.016, 0.026)):
        d = observe_players(T, feet, cam, np.random.default_rng(3), jitter=0, outlier_rate=0, drift=0, swing=0,
                            lift={"o": _bump(2.5, 0.08, 0.24)}, height_noise=hn)
        foot, head, _ = _lift_parts(d, cam, *FootworkOptions().lift_gap_s, quadratic=True)
        assert lo <= _head_noise(foot, head) <= hi, hn


def test_split_step_kept_under_head_noise():
    """S13：枠の上の辺がコマごとに 1.2% 揺れても、止まって 5 cm 跳んだのを前より見落とさない。
    頭だけが上がる（腕を伸ばす）のは通さず、足だけが上がるのを通す数は前とほぼ同じ。"""
    old = FootworkOptions(split_head_slack_k=0)
    for cam in (rally_camera(CFG), corner_rally_camera()):
        n = {}
        for name, o in (("new", None), ("old", old)):
            n[name] = [sum(_split_with_head_noise(cam, s, kind, h, o) for s in range(20))
                       for kind, h in (("jump", 0.05), ("head", 0.15), ("foot", 0.10))]
        assert n["new"][0] >= 18 and n["new"][0] >= n["old"][0] + 3, n
        assert n["new"][1] == 0, n
        assert n["new"][2] <= n["old"][2] + 3, n


def test_split_recall_up_under_head_noise_synthetic_rallies():
    """S13：合成ラリー（揺れ 0・1 倍）で、枠の上の辺の揺れ 1.2% のときの見落としが減り、揺れなしでは前と同じ。
    ほかの列は変わらない。"""
    old = FootworkOptions(split_head_slack_k=0)
    for cam in (rally_camera(CFG), corner_rally_camera()):
        new_n, old_n = np.zeros(3, int), np.zeros(3, int)
        for noise in (0.0, 1.0):
            a = synthetic_benchmark(camera=cam, noise_scale=noise, seed=0, height_noise=0.012)
            b = synthetic_benchmark(camera=cam, noise_scale=noise, seed=0, height_noise=0.012, o=old)
            new_n += [a["split"][c] for c in ("tp", "fp", "fn")]
            old_n += [b["split"][c] for c in ("tp", "fp", "fn")]
            for c in ("reaction_s", "move_distance_m", "move_peak_mps", "prep_s", "recovery_s", "jump"):
                assert a[c] == b[c], (noise, c)
        assert new_n[2] < old_n[2] and new_n[1] <= old_n[1] + 1, (new_n, old_n)
        a = synthetic_benchmark(camera=cam, noise_scale=0.0, seed=0)
        b = synthetic_benchmark(camera=cam, noise_scale=0.0, seed=0, o=old)
        assert a == b


def _stop_at(p_end, d, t_stop, v0=4.0, dec=0.6):
    """向き ``d`` へ ``v0`` で走ってきて、``dec`` 秒の一定の減速で ``t_stop`` に ``p_end`` で止まる足元。"""
    d = np.asarray(d, float) / np.linalg.norm(d)
    tt = T - t_stop
    s = np.where(tt < -dec, v0 * (tt + dec) - 0.5 * v0 * dec, np.where(tt < 0, -0.5 * v0 / dec * tt ** 2, 0.0))
    return np.asarray(p_end, float) + np.outer(s, d)


def test_jump_found_when_stopping_to_jump():
    """S14：走ってきて止まりながら 30 cm 跳んで打つ。直線の基準では、止まる動きが浮いた高さに混ざって
    空欄になる向きがあったが、2 次式の基準ならどの向きでも跳んだと分かり、跳ばずに止まるだけなら跳んでいない。"""
    old = FootworkOptions(jump_quadratic=False)
    still = np.tile([3.0, 0.5], (len(T), 1))
    n_old_blank = 0
    for cam in (rally_camera(CFG), corner_rally_camera()):
        for d in ([1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]):
            xy = _stop_at([-4.0, 0.5], d, 3.0)
            obs = _quiet({"h": xy, "o": still}, {"h": _bump(3.0, 0.3, 0.5)}, cam)
            r = shot_footwork(player_tracks(obs, cam)[("h", 0)], 3.0, 2.0, None, xy[0])
            assert r["jump"] is True and abs(r["jump_height_m"] - 0.3) <= 0.03, (d, r["jump_height_m"])
            n_old_blank += shot_footwork(player_tracks(obs, cam, o=old)[("h", 0)], 3.0, 2.0, None, xy[0],
                                         old)["jump"] is None
            r = shot_footwork(player_tracks(_quiet({"h": xy, "o": still}, camera=cam), cam)[("h", 0)], 3.0, 2.0,
                              None, xy[0])
            assert r["jump"] is False, (d, r["jump_height_m"])
    assert n_old_blank >= 2


def test_jump_blanks_halved_on_synthetic_rallies():
    """S14：合成ラリー（揺れ 0・1 倍）で、跳んだかが空欄のスマッシュが半分以下になり、跳んでいないのに跳んだとする本は
    確かなスマッシュの 1 割以下、高さのずれの中央値は 8 cm 以内（横の遠いカメラで 7 cm ほど。前は止まって跳んだ本だけ
    出ていて 5 cm）。ジャンプのほかの列は変わらない。"""
    old = FootworkOptions(jump_quadratic=False)
    for cam in (rally_camera(CFG), corner_rally_camera()):
        new_n, old_n, n_smash = np.zeros(3, int), np.zeros(3, int), 0
        for noise in (0.0, 1.0):
            a = synthetic_benchmark(camera=cam, noise_scale=noise, seed=0)
            b = synthetic_benchmark(camera=cam, noise_scale=noise, seed=0, o=old)
            new_n += [a["jump"][c] for c in ("blank", "fp", "fn")]
            old_n += [b["jump"][c] for c in ("blank", "fp", "fn")]
            n_smash += sum(a["jump"][c] for c in ("tp", "fp", "fn", "tn", "blank"))
            assert a["jump"]["height"]["median_abs"] <= 0.08, a["jump"]
            for c in ("split", "reaction_s", "move_distance_m", "move_peak_mps", "prep_s", "recovery_s"):
                assert a[c] == b[c], (noise, c)
        assert old_n[0] >= 10 and new_n[0] <= old_n[0] / 2, (new_n, old_n)
        assert new_n[1] <= 0.1 * n_smash and new_n[2] <= old_n[2] + 1, (new_n, old_n, n_smash)


def _split_under_drift(cam, seed, h, o=None):
    """止まった o の選手（枠の揺れが合成の 3 倍）が、2.0 秒の 0.05 秒前を山に h [m] 跳んだ（h 0 なら跳ばない）ときの、
    スプリットステップの判定（True／False／None＝決めない）。"""
    feet = {"h": np.tile([-3.0, 0.0], (len(T), 1)), "o": np.tile([3.0, 0.5], (len(T), 1))}
    d = observe_players(T, feet, cam, np.random.default_rng(seed), jitter=0.015, outlier_rate=0.05, outlier=0.12,
                        drift=0.03, swing=0, lift={"o": _bump(1.95, h, 0.24)} if h > 0 else None)
    tr = player_tracks(d, cam, o=o)[("o", 0)]
    return shot_footwork(tr, 2.8, 2.0, None, np.array([3.0, 0.5]), o)["split_step"]


def test_split_step_left_blank_for_shaky_players():
    """S16：枠の揺れが大きい選手では、揺れと分けられない高さのスプリットステップを決めない（空欄）。跳んでいないのに
    跳んだとする数が前より減り、高く（15 cm）跳んだのは前とほぼ同じだけ見つける。揺れのない選手は前と同じ。"""
    old = FootworkOptions(split_noise_k=0)
    for cam in (rally_camera(CFG), corner_rally_camera()):
        new_fp = sum(_split_under_drift(cam, s, 0.0) is True for s in range(20))
        old_fp = sum(_split_under_drift(cam, s, 0.0, old) is True for s in range(20))
        new_hit = sum(_split_under_drift(cam, s, 0.15) is True for s in range(20))
        old_hit = sum(_split_under_drift(cam, s, 0.15, old) is True for s in range(20))
        assert old_fp >= 10 and new_fp <= 0.6 * old_fp, (new_fp, old_fp)
        assert new_hit >= old_hit - 3, (new_hit, old_hit)
        assert [_split_with_head_noise(cam, s, "jump", 0.05) for s in range(5)] == \
            [_split_with_head_noise(cam, s, "jump", 0.05, old) for s in range(5)]


def test_split_precision_up_for_shaky_synthetic_rallies():
    """S16：合成ラリーの揺れ 3 倍で、スプリットステップの適合率が上がり、F1 が下がらない。揺れ 1 倍は 1 つも変わらない。
    ほかの列は変わらない。"""
    old = FootworkOptions(split_noise_k=0)

    def f1(s):
        return 2 * s["tp"] / max(1, 2 * s["tp"] + s["fp"] + s["fn"])

    cam = corner_rally_camera()
    a = synthetic_benchmark(camera=cam, noise_scale=3.0, seed=0)
    b = synthetic_benchmark(camera=cam, noise_scale=3.0, seed=0, o=old)
    assert a["split"]["precision"] > b["split"]["precision"] and f1(a["split"]) >= f1(b["split"]), \
        (a["split"], b["split"])
    for c in ("reaction_s", "move_distance_m", "move_peak_mps", "prep_s", "recovery_s", "jump"):
        assert a[c] == b[c], c
    assert synthetic_benchmark(camera=cam, noise_scale=1.0, seed=0) == \
        synthetic_benchmark(camera=cam, noise_scale=1.0, seed=0, o=old)
