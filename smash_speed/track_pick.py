"""重なった軌道から、このコートのシャトルの軌道を選ぶ（N5）。

``shot_list.select_tracks`` は、同じ時間に重ならない組で点の数の合計が最も多いものを選ぶ。検出が抜けてシャトルの軌道が
細切れになると、隣のコートのシャトル・振ったラケット・走る人の軌道に負ける。ここでは、軌道ごとに「このコートのシャトルらしさ」
（0〜1）を出し、らしさと点の数、前の軌道とのつながりの合計が最も大きい並びを選ぶ。

- らしさ：コートの空間を通る割合・そこにあるとしたときの速さ・点の数・打球音との組（始まり・終わりの近くの音の強さ）・画像の上の
  曲がり方などの重み付きの和（``COEF``）。重みは、雑音を足した合成ラリー（``synth_clutter``。3 つのカメラ × 乱数 10〜13）の
  軌道 2030 本で決め、乱数 0〜3 で確かめた（JOURNAL 2026-12-25 N5）
- 重なり：軌道の終わりが別の物に乗り移ると、次の軌道と重なる。短い方の半分までの重なりは、らしくない方を切り詰めて両方使う

学習したモデルの検出はほかの物をほとんど拾わないので、今までの ``select_tracks`` のままにする（``shot_list.shuttle_tracks`` の ``pick``）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from smash_speed.camera import Camera

FEATURES = ("inside", "tight", "logn", "speed", "extent", "vmax", "edge0", "edge1", "sound0", "sound1", "curve_y",
            "curve_x", "depth")
# 打球音あり・なしの重み（``FEATURES`` の順）と切片。音なしは音の 2 つを使わずに決め直したもの
COEF = {True: ((62.905, 27.591, 2.1708, 4.3006, -3.6864, 4.577, 0.95342, 0.58621, 0.30643, 0.17926, -0.96464, -1.1904,
                0.52472), -110.26),
        False: ((60.694, 27.467, 2.3388, 4.2561, -2.9073, 4.5126, 0.62114, 0.25802, 0.0, 0.0, -0.98883, -1.0575,
                 0.53172), -107.59)}
BASE_FPS = 30.0         # 重みを決めた fps。点の数はこの fps での数に直して使う


@dataclass(frozen=True)
class PickOptions:
    """軌道の並びの選び方。点数は「30 fps での点の数 ×（らしさ − ``min_prob``）」の合計。"""

    min_prob: float = 0.15          # らしさがこれより低い軌道は、入れると損になる
    link: float = 3.0               # 前の軌道の終わりから続いていれば足す点数の上限
    link_scale: float = 0.05        # つながりを見る距離 [画像の幅・高さが 1]（離れるほど点数が減る）
    link_gap_s: float = 0.4         # これより間が空いたら、つながりは見ない
    free_overlap_s: float = 0.07    # これまでの重なりは、同じシャトルの続きとして許す（``TrackFilter.max_overlap_s`` と同じ）
    trim_frac: float = 0.5          # 短い方の長さのこの割合までの重なりは、らしくない方を切り詰めて両方使う
    trim_cost: float = 2.0          # 切り詰めるたびに引く点数


def _slope(t: np.ndarray, x: np.ndarray, deg: int) -> np.ndarray:
    return np.polyfit(t, x, deg)[0]


def track_features(det: pd.DataFrame, tab: pd.DataFrame, camera: Camera, cfg: dict[str, Any],
                   onsets: list[tuple[float, float]] | None = None) -> pd.DataFrame:
    """``track_table`` の軌道ごとの手がかり（``FEATURES``）と、つながりを見るための端の位置・速さ。"""
    from smash_speed.shot_list import TrackFilter, court_depth_range

    vis = det[(det.visible > 0) & det.x_px.notna()]
    tracks = {k: g.sort_values("timestamp") for k, g in vis.groupby("track_id")}
    size = np.array([camera.width, camera.height], float)
    on = np.array(onsets or [], float).reshape(-1, 2)
    fps = _fps(det)
    court = TrackFilter(margin_m=(0.3, 0.0), max_height_m=9.0)   # コートの線の内側だけの狭い空間

    def sound(a: float, b: float) -> float:
        m = (on[:, 0] >= a) & (on[:, 0] <= b)
        return float(np.log1p(on[m, 1].max())) if m.any() else 0.0

    rows = []
    for r in tab.itertuples():
        g = tracks[r.track_id]
        t, px = g.timestamp.to_numpy(float), g[["x_px", "y_px"]].to_numpy(float)
        uv, xy = px / camera.width, px / size
        lo, hi = court_depth_range(camera, px, cfg, court)
        ok = hi > lo
        k = min(len(t), 5)
        v0 = _slope(t[:k] - t[0], px[:k] / camera.width, 1) if k > 1 else np.zeros(2)
        v1 = _slope(t[-k:] - t[-1], px[-k:] / camera.width, 1) if k > 1 else np.zeros(2)
        acc = 2.0 * _slope(t - t[0], uv, 2) if len(t) >= 5 else np.zeros(2)
        rows.append({
            "inside": r.inside, "tight": float(ok.mean()), "logn": float(np.log(max(len(t) * BASE_FPS / fps, 1.0))),
            "speed": r.image_speed, "extent": r.extent, "vmax": float(np.log1p(r.speed_max_mps)),
            "edge0": float(r.edge_start), "edge1": float(abs(xy[-1, 0] - 0.5) > 0.48),
            # 打つ前後は体やラケットに隠れるので、軌道は打球音の少し後に始まり、少し前に終わる
            "sound0": sound(t[0] - 0.12, t[0] + 0.04), "sound1": sound(t[-1] - 0.03, t[-1] + 0.13),
            "curve_y": float(acc[1]), "curve_x": float(abs(acc[0])),
            "depth": float(np.mean((hi - lo)[ok])) if ok.any() else 0.0,
            "x0": xy[0, 0], "y0": xy[0, 1], "x1": xy[-1, 0], "y1": xy[-1, 1], "vx1": v1[0], "vy1": v1[1]})
    return pd.DataFrame(rows, index=tab.index, columns=[*FEATURES, "x0", "y0", "x1", "y1", "vx1", "vy1"])


def _fps(det: pd.DataFrame) -> float:
    dt = np.diff(np.unique(det.timestamp.to_numpy(float)))
    return 1.0 / float(np.median(dt)) if len(dt) else BASE_FPS


def shuttle_prob(feat: pd.DataFrame, use_sound: bool) -> np.ndarray:
    """軌道ごとの、このコートのシャトルらしさ（0〜1）。"""
    w, b = COEF[use_sound]
    z = feat[list(FEATURES)].to_numpy(float) @ np.array(w) + b
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


def pick_tracks(det: pd.DataFrame, tab: pd.DataFrame, camera: Camera, cfg: dict[str, Any],
                onsets: list[tuple[float, float]] | None = None, o: PickOptions | None = None) -> pd.DataFrame:
    """``tab``（``track_table``）に、列 ``prob``（らしさ）・``selected``・``use_start``・``use_end``（使う時間。選ばなければ NaN）を足す。"""
    o = o or PickOptions()
    out = tab.copy()
    out["prob"], out["selected"], out["use_start"], out["use_end"] = 0.0, False, np.nan, np.nan
    if out.empty:
        return out
    feat = track_features(det, tab, camera, cfg, onsets)
    out["prob"] = shuttle_prob(feat, bool(onsets))
    if "keep_if_sound" in out:
        # 画面の上で遅いだけで落ちた軌道も、打球音のすぐ後に始まれば残す（遠くから横に撮ったネット前のショット。S35）
        out["keep"] = out.keep | (out.keep_if_sound & (feat.sound0 > 0))
    k = out[out.keep].sort_values(["t_start", "t_end"], kind="stable")
    if k.empty:
        return out
    t0, t1 = k.t_start.to_numpy(float), k.t_end.to_numpy(float)
    gain = k.prob.to_numpy(float) - o.min_prob              # 点 1 つあたりの点数
    n30 = k.n.to_numpy(float) * BASE_FPS / _fps(det)
    e = feat.loc[k.index]
    p0, p1, v1 = (e[c].to_numpy(float) for c in (["x0", "y0"], ["x1", "y1"], ["vx1", "vy1"]))
    rate = n30 / np.maximum(t1 - t0, 1e-6)                  # 1 秒あたりの点の数
    best, prev = gain * n30, np.full(len(k), -1)
    for j in range(1, len(k)):
        gap = t0[j] - t1[:j]
        over = np.maximum(-gap, 0.0)
        allow = np.maximum(o.trim_frac * np.minimum(t1[:j] - t0[:j], t1[j] - t0[j]), o.free_overlap_s)
        ok = (over <= allow) & (t1[:j] < t1[j])
        if not ok.any():
            continue
        # 切り詰める方（らしくない方）の、重なった時間の分の点数を引く
        weak = np.where(gain[:j] < gain[j], gain[:j] * rate[:j], gain[j] * rate[j])
        trim = over > o.free_overlap_s
        g = np.maximum(gap, 0.0)
        dist = np.minimum(np.linalg.norm(p1[:j] - p0[j], axis=1),
                          np.linalg.norm(p1[:j] + v1[:j] * g[:, None] - p0[j], axis=1))
        s = best[:j] - np.where(trim, over * np.maximum(weak, 0.0) + o.trim_cost, 0.0)
        s = s + np.where(~trim & (g < o.link_gap_s), o.link * np.exp(-dist / o.link_scale), 0.0)
        s[~ok] = -np.inf
        i = int(np.argmax(s))
        if s[i] > 0:
            best[j], prev[j] = best[j] + s[i], i
    j = int(np.argmax(best))
    if best[j] <= 0:
        return out
    a, b = t0.copy(), t1.copy()
    chain = [j]
    while prev[j] >= 0:
        i = prev[j]
        if t1[i] - t0[j] > o.free_overlap_s:
            if gain[i] < gain[j]:
                b[i] = np.nextafter(t0[j], -np.inf)
            else:
                a[j] = np.nextafter(t1[i], np.inf)
        chain.append(i)
        j = i
    rows = k.index[chain]
    out.loc[rows, "selected"] = True
    out.loc[rows, "use_start"], out.loc[rows, "use_end"] = a[chain], b[chain]
    return out


def used_points(det: pd.DataFrame, tab: pd.DataFrame) -> pd.Series:
    """``pick_tracks`` で選んだ軌道の、使う時間の中の点（``det`` と同じ並びの真偽の列）。"""
    sel = tab[tab.selected].set_index("track_id")
    t = det.timestamp
    a, b = det.track_id.map(sel.use_start), det.track_id.map(sel.use_end)
    return (t >= a - 1e-9) & (t <= b + 1e-9)
