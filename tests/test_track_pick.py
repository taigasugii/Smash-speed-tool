"""重なった軌道から、このコートのシャトルの軌道を選ぶ（N5、track_pick.py）。"""

import numpy as np
import pandas as pd
import pytest

from smash_speed.config import load_config
from smash_speed.physics import PhysicsParams
from smash_speed.shot_list import shuttle_tracks, track_table
from smash_speed.synth_clutter import ClutterOptions, clutter_camera, hits_benchmark, make_scene, observe_cluttered
from smash_speed.track_pick import FEATURES, COEF, PickOptions, pick_tracks, track_features, used_points

CFG = load_config()
CAM = clutter_camera("corner_low", CFG)


def _scene(seed: int, o: ClutterOptions | None = None):
    o = o or ClutterOptions()
    scene = make_scene(np.random.default_rng([seed, 7, 0]), PhysicsParams.from_config(CFG), 3, (1.0, 3.0), o)
    det, onsets, _ = observe_cluttered(scene, CAM, 30.0, np.random.default_rng([seed, 8, 0]), o)
    return det, onsets


def _shares(det: pd.DataFrame, used: pd.Series) -> tuple[float, float]:
    """（シャトルの点のうち使った割合、使った点のうちシャトルの割合）"""
    sh = det.source == "shuttle"
    return float((used & sh).sum() / sh.sum()), float((used & sh).sum() / used.sum())


@pytest.mark.parametrize("sound", [True, False])
def test_picks_the_shuttle_of_this_court(sound):
    det, onsets = _scene(30)
    d = det.drop(columns=["source"])
    _, old = shuttle_tracks(d, CAM, CFG)
    tab = pick_tracks(d, track_table(d, CAM, CFG), CAM, CFG, onsets if sound else None)
    before = _shares(det, det.track_id.isin(old.track_id[old.selected]))
    after = _shares(det, used_points(d, tab))
    assert after[0] >= before[0] and after[1] > before[1]
    assert after[0] >= 0.85 and after[1] >= 0.75


def test_hits_are_not_worse_with_only_the_shuttle():
    # 雑音のあるときの打球は、場面 1 つでは良くも悪くもなるので ``agent/checks/check_clutter_hits.py``（3 場面）で見る
    kw = dict(camera_name="side", n_sessions=1, n_rallies=4, seed=31)
    old, new = (hits_benchmark(pick=p, opts=ClutterOptions.clean(), **kw) for p in (False, True))
    assert new["tp"] >= old["tp"] and new["fp"] <= old["fp"]
    # 横のカメラのネット前の遅い軌道は、打球音の後に始まれば残すので、点の数で選ぶ前の選び方より多く見つかる
    # （S35。乱数 31 で 23 → 26 本、見つけすぎ 1 → 0 本）
    assert new["tp"] > old["tp"]


def test_an_overlapping_tail_is_trimmed():
    # 前の軌道の終わりが別の物に乗り移って、次の軌道と 0.2 秒重なる。前を捨てずに、らしくない方の重なりだけを切り詰める
    det, _ = _scene(32, ClutterOptions.clean())
    d = det[det.visible > 0].drop(columns=["source"])
    ids = d.groupby("track_id").agg(t0=("timestamp", "min"), t1=("timestamp", "max"), n=("frame", "size")).sort_values("t0")
    a = next(i for i, j in zip(ids.index[:-1], ids.index[1:]) if ids.n[i] >= 14 and ids.n[j] >= 14 and ids.t0[j] - ids.t1[i] < 0.2)
    b = ids.index[list(ids.index).index(a) + 1]
    last = d[d.track_id == a].iloc[-1]
    late = d[(d.track_id == b)].head(7)
    tail = late.assign(track_id=a, x_px=last.x_px + 3.0 * np.arange(1, 8), y_px=last.y_px)
    d = pd.concat([d, tail], ignore_index=True).sort_values(["frame", "track_id"], kind="stable")
    tab = pick_tracks(d, track_table(d, CAM, CFG), CAM, CFG).set_index("track_id")
    assert tab.selected[a] and tab.selected[b]
    assert max(tab.use_start[a], tab.use_start[b]) > min(tab.use_end[a], tab.use_end[b])
    out, _ = shuttle_tracks(d, CAM, CFG, pick=True)
    assert out.frame.is_unique


def test_an_overlap_cuts_the_tail_of_the_earlier_track(monkeypatch):
    """重なりは、前の軌道の方がらしくても前の軌道の終わりを切り、後の軌道の初め（打った直後のシャトル）を残す（S45）。
    前のように、らしくない方を切ると、後の軌道の初めが切られる。"""
    import smash_speed.track_pick as tp

    det, _ = _scene(32, ClutterOptions.clean())
    d = det[det.visible > 0].drop(columns=["source"])
    ids = d.groupby("track_id").agg(t0=("timestamp", "min"), t1=("timestamp", "max"), n=("frame", "size")).sort_values("t0")
    a = next(i for i, j in zip(ids.index[:-1], ids.index[1:]) if ids.n[i] >= 14 and ids.n[j] >= 14 and ids.t0[j] - ids.t1[i] < 0.2)
    b = ids.index[list(ids.index).index(a) + 1]
    last = d[d.track_id == a].iloc[-1]
    tail = d[d.track_id == b].head(7).assign(track_id=a, x_px=last.x_px + 3.0 * np.arange(1, 8), y_px=last.y_px)
    d = pd.concat([d, tail], ignore_index=True).sort_values(["frame", "track_id"], kind="stable")
    tab = track_table(d, CAM, CFG)
    # 前の軌道の方がらしいとする
    monkeypatch.setattr(tp, "shuttle_prob", lambda feat, s: np.where(tab.track_id.to_numpy() == a, 0.99, 0.9))
    t0b = float(ids.t0[b])
    new = pick_tracks(d, tab, CAM, CFG).set_index("track_id")
    assert new.selected[a] and new.selected[b]
    assert new.use_start[b] == t0b and new.use_end[a] < t0b
    old = pick_tracks(d, tab, CAM, CFG, o=tp.PickOptions(cut_tail=False)).set_index("track_id")
    assert old.use_start[b] > t0b and old.use_end[a] == old.t_end[a]
    out, _ = shuttle_tracks(d, CAM, CFG, pick=True)
    first = out[(out.visible > 0) & (out.timestamp >= t0b)].iloc[0]
    assert first.timestamp == t0b and first.frame in set(d[d.track_id == b].frame)


def test_side_60fps_hits_with_the_tail_cut(monkeypatch):
    """雑音を足した合成の横 60 fps（乱数 0 の 1 場面）で、前の軌道の終わりを切ると、らしくない方を切るより打球を多く見つけ、
    見つけすぎは増えない（S45。乱数 0〜3・40 の 15 場面で再現率 0.800 → 0.835・適合率 0.771 → 0.805）。"""
    import smash_speed.track_pick as tp

    kw = dict(camera_name="side", n_sessions=1, n_rallies=5, fps=60.0, seed=0)
    new = hits_benchmark(**kw)
    pick = tp.pick_tracks
    monkeypatch.setattr(tp, "pick_tracks", lambda det, tab, camera, cfg, onsets=None, o=None:
                        pick(det, tab, camera, cfg, onsets, tp.PickOptions(cut_tail=False)))
    old = hits_benchmark(**kw)
    assert new["tp"] > old["tp"] and new["fp"] <= old["fp"]


@pytest.mark.parametrize("speed, sound, kept", [(0.092, True, True), (0.092, False, False), (0.08, True, False)])
def test_a_slow_track_after_a_click_is_kept(speed, sound, kept):
    """画面の上で遅い（画像の幅 0.1/秒 より遅い）だけで落ちる軌道も、打球音のすぐ後に始まれば残す（S35。遠くから横に撮った
    ネット前のショットは 0.093〜0.098）。音がない・遅すぎる（0.085 より遅い）ときは前のまま落とす（遅すぎても、らしさと曲がりで S74 の決まりが残す）。"""
    det, onsets = _scene(32, ClutterOptions.clean())
    d = det.drop(columns=["source"])
    tab = track_table(d, CAM, CFG).set_index("track_id")
    feat = track_features(d, tab.reset_index(), CAM, CFG, onsets)
    # 打球音の後に始まり、画像の上の速さが 0.1〜0.12 の軌道を、始まりの点を中心に縮めて遅くする
    tid = int(tab.reset_index().track_id[(feat.sound0 > 0) & tab.reset_index().image_speed.between(0.1, 0.12).to_numpy()
                                         & tab.reset_index().keep.to_numpy()].iloc[0])
    g = d.track_id == tid
    p0 = d.loc[g & (d.visible > 0)].sort_values("timestamp")[["x_px", "y_px"]].iloc[0].to_numpy(float)
    f = speed / tab.image_speed[tid]
    d.loc[g, ["x_px", "y_px"]] = p0 + (d.loc[g, ["x_px", "y_px"]].to_numpy(float) - p0) * f
    slow = track_table(d, CAM, CFG)
    assert not slow.set_index("track_id").keep[tid]
    # 遅さだけで落ちた軌道をらしさと曲がりで残す決まり（S74）は外して、打球音の決まりだけを見る
    no_slow = PickOptions(slow_prob=99.0)
    out = pick_tracks(d, slow, CAM, CFG, onsets if sound else None, no_slow).set_index("track_id")
    assert out.keep[tid] == kept and out.selected[tid] == kept
    if speed < 0.085:
        # 0.085 より遅くても、シャトルらしく、画面の上で下向きに曲がる軌道は S74 の決まりで残す
        assert slow.set_index("track_id").keep_if_slow[tid]
        assert pick_tracks(d, slow, CAM, CFG, onsets if sound else None).set_index("track_id").selected[tid]


def test_empty_and_all_dropped():
    det = pd.DataFrame({"frame": [0, 1], "timestamp": [0.0, 1 / 30], "x_px": np.nan, "y_px": np.nan, "visible": 0,
                        "confidence": 0.0, "track_id": -1})
    out, tab = shuttle_tracks(det, CAM, CFG, pick=True, onsets=[(0.0, 10.0)])
    assert not len(tab) and int(out.visible.sum()) == 0 and len(out) == 2
    assert all(len(w) == len(FEATURES) for w, _ in COEF.values())


def _frag_det(fps: float, parts: list[tuple[int, int, int, np.ndarray]]) -> pd.DataFrame:
    """（軌道の番号, 始まりのコマ, 終わりのコマ, コマ → 位置の配列）から、重なった軌道も残した検出の形を作る。"""
    rows = []
    for tid, f0, f1, path in parts:
        for f in range(f0, f1 + 1):
            rows.append((f, f / fps, float(path[f, 0]), float(path[f, 1]), 1, 0.5, tid))
    return pd.DataFrame(rows, columns=["frame", "timestamp", "x_px", "y_px", "visible", "confidence", "track_id"]
                        ).sort_values(["frame", "track_id"], kind="stable").reset_index(drop=True)


def test_slow_fragments_are_joined_into_one_track():
    """240 fps でゆっくり飛ぶシャトルの、絞り込みで落ちる切れ端どうし・残る軌道へ続く切れ端は 1 本につなぐ（S37）。
    打ち返した所（向きが逆）・残る軌道どうし・遅いコマの動画・つなぎ目で音のない打球に見えるほど曲がる所はつながない。"""
    from smash_speed.track_pick import join_fragments

    fps = 240.0
    rng = np.random.default_rng(0)
    k = np.arange(400)
    # 1 コマ 0.6 px で左へ動き、ゆるく下がる（ネットの後の遅いシャトル）。300 コマ目で打ち返して右へ
    x = np.where(k < 300, 900 - 0.6 * k, 900 - 0.6 * 300 + 2.0 * (k - 300))
    y = np.where(k < 300, 400 + 0.0004 * k ** 2, 400 + 0.0004 * 300 ** 2 - 1.5 * (k - 300))
    path = np.column_stack([x, y]) + rng.normal(0, 0.1, (400, 2))
    det = _frag_det(fps, [(1, 0, 40, path), (2, 43, 80, path), (3, 78, 299, path), (4, 301, 360, path)])
    tab = pd.DataFrame({"track_id": [1, 2, 3, 4], "keep": [False, False, True, True]})
    out = join_fragments(det, tab)
    vis = out[out.visible > 0]
    assert sorted(set(vis.track_id)) == [1, 4]                  # 1・2・3 は 1 本、打ち返した後の 4 は別
    one = vis[vis.track_id == 1]
    assert one.frame.is_unique and one.frame.min() == 0 and one.frame.max() == 299
    assert len(one) == 41 + 38 + 222 - 3                         # 重なった 3 コマは前からあった方だけ
    # 残る軌道どうしはつながない・遅いコマの動画では何もしない
    assert join_fragments(det, tab.assign(keep=True)) is det
    slow = det.assign(timestamp=det.frame / 60.0)
    assert join_fragments(slow, tab) is slow
    # つなぎ目で 45 度曲がる（音のない打球に見える）並びはつながない。まっすぐなら同じ間でもつなぐ
    d = np.array([-1.0, 1.0]) / np.sqrt(2) * 2.0
    turn = np.column_stack([900 - 2.0 * k, np.full(400, 400.0)])
    turn[60:] = turn[59] + d * np.arange(1, 341)[:, None]
    det2 = _frag_det(fps, [(1, 0, 59, turn), (2, 61, 120, turn)])
    tab2 = pd.DataFrame({"track_id": [1, 2], "keep": [False, False]})
    assert join_fragments(det2, tab2) is det2
    straight = np.column_stack([900 - 2.0 * k, np.full(400, 400.0)]) + rng.normal(0, 0.1, (400, 2))
    det3 = _frag_det(fps, [(1, 0, 59, straight), (2, 61, 120, straight)])
    assert sorted(set(join_fragments(det3, tab2).track_id)) == [1]


@pytest.mark.parametrize("cam", ["corner_low", "side"])
def test_flight_away_puts_a_neighbor_court_flight_outside(cam):
    """1 台のカメラでも、重さと空気の抵抗の飛び方で奥行きが決まり、隣のコート（7.5 m 横）の同じ飛行はコートの外に出る（S43）。
    このコートの飛行・シャトルの飛び方でない動き（等速の直線）は 0。"""
    from smash_speed.physics import simulate
    from smash_speed.track_pick import AwayOptions, flight_away

    camera = clutter_camera(cam, CFG)
    phys = PhysicsParams.from_config(CFG)
    rng = np.random.default_rng(1)
    t = np.arange(25) / 30.0
    tracks, want = [], []
    for p0, v0 in (([-5.0, -1.0, 1.0], [14.0, 2.0, 12.0]), ([4.5, 1.0, 2.5], [-25.0, -3.0, -6.0]),
                   ([-2.0, 0.5, 1.2], [6.0, 0.5, 7.0])):
        for dy in (0.0, 7.5):
            P, _ = simulate(np.array(p0) + [0.0, dy, 0.0], np.array(v0, float), 0.0, t, phys)
            tracks.append((t, camera.project(P) + rng.normal(0, 1.5, (len(t), 2))))
            want.append(dy > 0)
    line = np.column_stack([900 + 20.0 * np.arange(25), np.full(25, 500.0)]) + rng.normal(0, 1.5, (25, 2))
    tracks.append((t, line))
    want.append(None)
    tracks.append((t[:5], tracks[0][1][:5]))          # 点が少なすぎる
    want.append(None)
    away = flight_away(tracks, camera, CFG)
    # 少しずつ解いても同じ（長い動画）
    np.testing.assert_allclose(flight_away(tracks, camera, CFG, AwayOptions(chunk=2)), away, atol=1e-6)
    for a, w in zip(away, want):
        if w is None:
            assert a == 0.0
        elif w:
            assert a >= 2.0
        else:
            assert a <= 0.3


def test_flight_away_takes_the_nearest_of_equally_good_fits(monkeypatch):
    """ほぼ視線に沿って飛ぶ短い軌道は、どの奥行きでも同じくらい合う。いちばん合う当てはめとのずれの差が ``tie_px`` 以内なら、
    いちばん近い距離をとる（S46。合成ラリー 角 120・240 fps 乱数 2 のサーブは、ずれ 0.54〜0.60 px の 4 つの当てはめのうち
    わずかに合う 26 m の方をとって 5 m の外に出され、選ばれなかった）。"""
    import smash_speed.track_pick as tp
    from smash_speed.physics import simulate
    from smash_speed.synth_rally import corner_rally_camera, make_rally

    rms = np.array([[0.54, 0.55, 0.58, 0.60], [0.50, 3.0, 3.0, 3.0], [5.0, 5.0, 5.0, 5.0], [np.nan] * 4])
    away = np.array([[5.0, 5.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [np.nan] * 4])
    tracks = [(np.zeros(1), np.zeros((1, 2)))] * 4
    with monkeypatch.context() as m:
        m.setattr(tp, "flight_fits", lambda *a, **k: (rms, away))
        np.testing.assert_array_equal(tp.flight_away(tracks, CAM, CFG), [0.0, 5.0, 0.0, 0.0])
        np.testing.assert_array_equal(tp.flight_away(tracks, CAM, CFG, tp.AwayOptions(tie_px=0.0)), [5.0, 5.0, 0.0, 0.0])
    # 角のカメラから見たショートサーブ（画面の上で横に 5 px・縦に 70 px）に、検出の雑音を足しても、コートの中に出る
    phys = PhysicsParams.from_config(CFG)
    camera = corner_rally_camera()
    s = make_rally(np.random.default_rng(2), phys, n_shots=10).to_shots(0.0, phys=phys)[0]
    t = np.arange(49) / 240.0
    P, _ = simulate(np.array([s.hit_x_m, s.hit_y_m, s.hit_z_m]), np.array([s.v0_x_mps, s.v0_y_mps, s.v0_z_mps]), 0.0, t, phys)
    tracks = [(t, camera.project(P) + np.random.default_rng(k).normal(0, 1.0, (len(t), 2))) for k in range(12)]
    assert s.shot_type == "serve"
    assert (tp.flight_away(tracks, camera, CFG) <= 0.3).all()
    assert (tp.flight_away(tracks, camera, CFG, tp.AwayOptions(tie_px=0.0)) > 1.0).any()


def test_neighbor_court_tracks_are_picked_less(monkeypatch):
    """コートの外にいる距離をらしさに入れると、隣のコートの軌道を選ぶ点が減り、このコートのシャトルの点は減らない（S43）。"""
    import smash_speed.track_pick as tp

    det, onsets = _scene(35)
    d = det.drop(columns=["source"])
    tab = track_table(d, CAM, CFG)
    used = used_points(d, pick_tracks(d, tab, CAM, CFG, onsets))
    monkeypatch.setattr(tp, "AWAY_COEF", {True: 0.0, False: 0.0})
    used0 = used_points(d, pick_tracks(d, tab, CAM, CFG, onsets))
    nb, sh = det.source == "neighbor", det.source == "shuttle"
    assert (used & nb).sum() < 0.5 * (used0 & nb).sum()
    assert (used & sh).sum() >= (used0 & sh).sum()


def test_a_short_track_takes_the_away_of_the_track_it_continues():
    """当てはめられない点の少ない軌道は、すぐ前・すぐ後に近くでつながる当てはめた軌道の、コートの外の距離をとる（S72）。
    離れた所・間の空いた軌道、点の多い軌道は、そのまま。"""
    import smash_speed.track_pick as tp

    # 0：隣のコートの当てはめた軌道、1：その続きの切れ端、2：離れた所の切れ端、3：間の空いた切れ端、4：点の多い軌道
    tab = pd.DataFrame({"n": [20, 5, 5, 5, 20], "t_start": [0.0, 1.05, 1.05, 1.5, 1.05],
                        "t_end": [1.0, 1.2, 1.2, 1.7, 1.8]})
    feat = pd.DataFrame({"away": [4.0, 0.0, 0.0, 0.0, 0.0],
                         "x0": [0.1, 0.51, 0.8, 0.51, 0.51], "y0": [0.5, 0.5, 0.5, 0.5, 0.5],
                         "x1": [0.5, 0.6, 0.9, 0.6, 0.6], "y1": [0.5, 0.5, 0.5, 0.5, 0.5],
                         "vx1": [0.1, 0.1, 0.1, 0.1, 0.1], "vy1": [0.0, 0.0, 0.0, 0.0, 0.0]})
    away = tp.linked_away(tab, feat, np.ones(5, bool))
    assert away.tolist() == [4.0, 4.0, 0.0, 0.0, 0.0]
    # 当てはめていない軌道（候補でない）の距離は使わない
    assert tp.linked_away(tab, feat, np.array([False, True, True, True, True])).tolist() == [4.0, 0.0, 0.0, 0.0, 0.0]


def test_neighbor_court_fragments_are_not_picked():
    """雑音を足した合成の角の低いカメラ（乱数 0 の 3 本目）で、隣のコートのシャトルの 7 点の切れ端（15.02〜15.29 秒）が
    当てはめられずに選ばれ、隣のコートの打球音と組になって打球が 1 本多く出ていた。前後の隣のコートの軌道から距離をとると選ばない（S72）。"""
    o = ClutterOptions()
    scene = make_scene(np.random.default_rng([0, 7, 2]), PhysicsParams.from_config(CFG), 5, (1.0, 4.0), o)
    det, onsets, _ = observe_cluttered(scene, CAM, 30.0, np.random.default_rng([0, 8, 2]), o)
    _, tab = shuttle_tracks(det.drop(columns=["source"]), CAM, CFG, pick=True, onsets=onsets)
    src = det[det.visible > 0].groupby("track_id").source.first()
    sel = tab[tab.selected]
    nb = sel[sel.track_id.map(src) == "neighbor"]
    assert not ((nb.t_start < 15.1) & (nb.t_end > 15.2)).any()
    assert (sel.track_id.map(src) == "shuttle").sum() >= 0.9 * len(sel)


def test_a_fast_smooth_track_becomes_a_candidate():
    """近くから横に撮ると、スマッシュ・その返球は画面の上で速すぎる（画像の幅 1.2/秒 を超える）だけで落ちていた。
    なめらかで、コートのいちばん奥にあるとしたときの速さがシャトルの出せる速さの軌道は、選ぶ候補にする（S48）。
    1 コマおきに別の物へ飛び移る（ジグザグ）・速すぎる軌道は前のまま落とす。"""
    camera = clutter_camera("side_low", CFG)
    o = ClutterOptions()
    scene = make_scene(np.random.default_rng([0, 7, 0]), PhysicsParams.from_config(CFG), 5, (1.0, 4.0), o)
    det, _, _ = observe_cluttered(scene, camera, 30.0, np.random.default_rng([0, 8, 0]), o)
    d = det.drop(columns=["source"])
    tab = track_table(d, camera, CFG).set_index("track_id")
    src = det[det.visible > 0].groupby("track_id").source.first()
    fast = tab[tab.keep_if_fast]
    assert not (tab.keep & tab.keep_if_fast).any()
    assert len(fast) >= 3 and (src[fast.index] == "shuttle").all()
    out = pick_tracks(d, tab.reset_index(), camera, CFG).set_index("track_id")
    assert out.selected[fast.index].sum() >= 2     # 乱数 0 で 3 本中 2 本（残りは画面の上で大きく曲がり、らしさが低い）
    # 同じ軌道を 1 コマおきに 40 px ずらす（飛び移り）・3 倍の速さにする と候補にならない
    tid = int(fast.n.idxmax())
    g = (d.track_id == tid) & (d.visible > 0)
    pts = d.loc[g, ["x_px", "y_px"]].to_numpy(float)
    zig = d.copy()
    zig.loc[g, "y_px"] = pts[:, 1] + 40.0 * (np.arange(len(pts)) % 2)
    far = d.copy()
    far.loc[g, ["x_px", "y_px"]] = pts[0] + (pts - pts[0]) * 3.0
    for bad in (zig, far):
        t = track_table(bad, camera, CFG).set_index("track_id")
        assert not t.keep[tid] and not t.keep_if_fast[tid]


def test_side_low_hits_without_sound_with_fast_tracks(monkeypatch):
    """雑音を足した合成の横の近く 30 fps・音なし（乱数 0 の 1 場面）で、速いだけで落ちていた軌道を候補にすると、
    打球を多く見つけ、見つけすぎは増えない（S48）。"""
    import smash_speed.shot_list as sl

    kw = dict(camera_name="side_low", n_sessions=1, n_rallies=5, fps=30.0, seed=0, use_audio=False)
    new = hits_benchmark(**kw)
    table = sl.track_table
    monkeypatch.setattr(sl, "track_table", lambda *a, **k: table(*a, **k).assign(keep_if_fast=False,
                                                                                    keep_if_short_fast=False))
    old = hits_benchmark(**kw)
    assert new["tp"] > old["tp"] and new["fp"] <= old["fp"]


def test_a_short_fast_track_is_picked_only_right_after_another():
    """30 fps で 4〜5 点しか写らない速いスマッシュは、選んだ軌道のすぐ後に近くで始まるときだけ選ぶ（S52）。
    1 本だけで置かれた短い軌道（実動画では多くがシャトルでない）は選ばない。"""
    camera = clutter_camera("side_low", CFG)
    o = ClutterOptions()
    scene = make_scene(np.random.default_rng([0, 7, 0]), PhysicsParams.from_config(CFG), 5, (1.0, 4.0), o)
    det, _, _ = observe_cluttered(scene, camera, 30.0, np.random.default_rng([0, 8, 0]), o)
    d = det.drop(columns=["source"])
    tab = track_table(d, camera, CFG)
    src = det[det.visible > 0].groupby("track_id").source.first()
    short = tab[tab.keep_if_short_fast]
    assert len(short) >= 2 and (src[short.track_id] == "shuttle").all()
    assert not (short.keep | short.keep_if_fast).any() and (short.n < 6).all()
    out = pick_tracks(d, tab, camera, CFG)
    sel = out[out.selected]
    picked = sel[sel.keep_if_short_fast]
    assert len(picked) >= 1     # 乱数 0 で 24.19 秒のスマッシュ（前の軌道の終わりから 0.1 秒）
    long_sel = sel[~sel.keep_if_short_fast]
    for r in picked.itertuples():
        gap = r.t_start - long_sel.t_end
        assert ((gap >= -0.07) & (gap <= 0.15)).any()
    # 同じ短い軌道だけを残すと、前に続く軌道がないので選ばない
    alone = d[d.track_id.isin(picked.track_id)]
    t1 = track_table(alone, camera, CFG)
    assert t1.keep_if_short_fast.any()
    assert not pick_tracks(alone, t1, camera, CFG).selected.any()


def test_side_low_hits_without_sound_with_short_fast_tracks(monkeypatch):
    """雑音を足した合成の横の近く 30 fps・音なし（乱数 0 の 1 場面）で、前に続く短い速い軌道を選ぶと、
    打球を多く見つけ、見つけすぎは増えない（S52）。"""
    import smash_speed.shot_list as sl

    kw = dict(camera_name="side_low", n_sessions=1, n_rallies=5, fps=30.0, seed=0, use_audio=False)
    new = hits_benchmark(**kw)
    table = sl.track_table
    monkeypatch.setattr(sl, "track_table", lambda *a, **k: table(*a, **k).assign(keep_if_short_fast=False))
    old = hits_benchmark(**kw)
    assert new["tp"] > old["tp"] and new["fp"] <= old["fp"]


def test_slow_high_shot_between_two_clicks_is_picked():
    """遅さだけで落ちていた、遠くの奥へ高く上げた球の軌道（雑音を足した合成の角の低いカメラ、乱数 0 の 3 つ目の場面の
    14.72〜15.39 秒）は、らしさが高く、画面の上で下向きに曲がるので選ぶ。選ぶと、その間の途切れの
    打球（15.18 秒。正解は 14.70・15.43）が出ない。曲がりが小さければ（手で運ぶシャトル）選ばない（S74）。"""
    from smash_speed.hits import find_hits

    o = ClutterOptions()
    scene = make_scene(np.random.default_rng([0, 7, 2]), PhysicsParams.from_config(CFG), 5, (1.0, 4.0), o)
    det, onsets, _ = observe_cluttered(scene, CAM, 30.0, np.random.default_rng([0, 8, 2]), o)
    d = det.drop(columns=["source"])
    src = det[det.visible > 0].groupby("track_id").source.first()
    tab = track_table(d, CAM, CFG)
    slow = tab[tab.keep_if_slow & (tab.t_start > 14.6) & (tab.t_end < 15.5)]
    assert len(slow) == 1 and src[int(slow.track_id.iloc[0])] == "shuttle"
    tid = int(slow.track_id.iloc[0])
    assert not slow.keep.iloc[0]
    out = pick_tracks(d, tab, CAM, CFG, onsets).set_index("track_id")
    assert out.selected[tid]
    d1, _ = shuttle_tracks(d, CAM, CFG, pick=True, onsets=onsets)
    hits = [h.t for h in find_hits(d1, 30.0, onsets, camera=CAM)]
    assert not any(14.8 < t < 15.35 for t in hits)
    assert any(abs(t - 14.70) < 0.08 for t in hits) and any(abs(t - 15.43) < 0.08 for t in hits)
    # 曲がりのしきい値を上げると選ばない。前後の打球音も要るようにしても、この軌道は前後に音があるので選ぶ
    assert not pick_tracks(d, tab, CAM, CFG, onsets, PickOptions(slow_curve=1.0)).set_index("track_id").selected[tid]
    assert pick_tracks(d, tab, CAM, CFG, onsets, PickOptions(slow_sound=True)).set_index("track_id").selected[tid]
