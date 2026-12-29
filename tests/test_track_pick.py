"""重なった軌道から、このコートのシャトルの軌道を選ぶ（N5、track_pick.py）。"""

import numpy as np
import pandas as pd
import pytest

from smash_speed.config import load_config
from smash_speed.physics import PhysicsParams
from smash_speed.shot_list import shuttle_tracks, track_table
from smash_speed.synth_clutter import ClutterOptions, clutter_camera, hits_benchmark, make_scene, observe_cluttered
from smash_speed.track_pick import FEATURES, COEF, pick_tracks, track_features, used_points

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


@pytest.mark.parametrize("speed, sound, kept", [(0.092, True, True), (0.092, False, False), (0.08, True, False)])
def test_a_slow_track_after_a_click_is_kept(speed, sound, kept):
    """画面の上で遅い（画像の幅 0.1/秒 より遅い）だけで落ちる軌道も、打球音のすぐ後に始まれば残す（S35。遠くから横に撮った
    ネット前のショットは 0.093〜0.098）。音がない・遅すぎる（0.085 より遅い）ときは前のまま落とす。"""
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
    out = pick_tracks(d, slow, CAM, CFG, onsets if sound else None).set_index("track_id")
    assert out.keep[tid] == kept and out.selected[tid] == kept


def test_empty_and_all_dropped():
    det = pd.DataFrame({"frame": [0, 1], "timestamp": [0.0, 1 / 30], "x_px": np.nan, "y_px": np.nan, "visible": 0,
                        "confidence": 0.0, "track_id": -1})
    out, tab = shuttle_tracks(det, CAM, CFG, pick=True, onsets=[(0.0, 10.0)])
    assert not len(tab) and int(out.visible.sum()) == 0 and len(out) == 2
    assert all(len(w) == len(FEATURES) for w, _ in COEF.values())
