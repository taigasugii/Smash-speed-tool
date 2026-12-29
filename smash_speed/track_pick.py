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


@dataclass(frozen=True)
class JoinOptions:
    """速いコマの動画でゆっくり飛ぶシャトルの、細切れの軌道をつなぐ条件（``join_fragments``。S37）。"""

    min_fps: float = 100.0          # これより遅いコマの動画ではつながない（1 コマの動きが大きく、今の検出で切れない）
    min_points: int = 10            # つなぐ軌道の点の数の下限（数コマの切れ端は端の向き・速さがあてにならない）
    max_gap_s: float = 0.06         # A の終わりから B の始まりまでの間の上限 [s]
    max_overlap_s: float = 0.07     # 重なりの上限 [s]（``TrackFilter.max_overlap_s`` と同じ）
    end_s: float = 0.04             # 端の速さを測る長さ [s]
    tol_px: float = 3.0             # A の終わりから延ばした位置と、B の始まりのずれの許し [px]（元の解像度）
    tol_frac: float = 0.5           # 延ばした時間に動く距離に対する、ずれの許しの割合
    min_cos: float = 0.5            # 端の向きのそろい方（打った所は向きが逆になるのでつながない）
    max_ratio: float = 2.5          # 端の速さの比の上限
    break_score: float = 1.2        # 数える向きの変化の大きさ（``hits.find_hits`` の ``min_track_score`` と同じ）


def _end_motion(t: np.ndarray, px: np.ndarray, at_end: bool, span_s: float) -> tuple[np.ndarray, np.ndarray]:
    """軌道の端（``at_end`` なら終わり）の位置と速さ [px/s]（端から ``span_s`` の点に直線を当てはめる）。"""
    m = t >= t[-1] - span_s if at_end else t <= t[0] + span_s
    tt, pp = t[m], px[m]
    if len(tt) < 2:
        return px[-1 if at_end else 0], np.zeros(2)
    c = np.polyfit(tt - tt.mean(), pp, 1)
    t_end = tt[-1] if at_end else tt[0]
    return c[1] + c[0] * (t_end - tt.mean()), c[0]


def _n_breaks(pts: pd.DataFrame, fps: float, min_score: float) -> int:
    """点（1 コマに 2 つあれば先の方）の、音のない打球になる大きさの向きの変化の数（``hits.track_breaks``）。"""
    from smash_speed.hits import track_breaks

    pts = pts.sort_values("timestamp", kind="stable").drop_duplicates("frame")
    if len(pts) < 6:
        return 0
    return sum(b.kind == "track" and b.score >= min_score for b in track_breaks(pts, fps))


def join_fragments(det: pd.DataFrame, tab: pd.DataFrame, o: JoinOptions | None = None) -> pd.DataFrame:
    """速いコマの動画で、1 コマにほとんど動かないシャトルの軌道は、今の検出で 0.1〜0.3 秒ごとに切れ、
    1 本ずつでは短い・広がりが小さいとして絞り込み（``track_table``）に落ちる（240 fps のネットの後。S37）。
    A の終わりのすぐ後（または少し重なって）に B が始まり、A の終わりを延ばした位置に B の始まりがあり、端の向きと速さが
    そろっていれば、B を A の続きにする（``track_id`` を付けかえ、重なったコマの B の点は捨てる）。
    片方は 1 本では絞り込みで落ちる（``tab`` の ``keep`` が偽の）組だけにし、残る軌道どうしはつながない。
    つないだ軌道に、前は使わなかった音のない向きの変化（``hits.track_breaks`` の ``track``）が増えるなら、その並びはつながない
    （頂点の曲がり・つなぎ目の揺れが打球に見え、ショットが 2 つに割れる。合成の横 240 fps のネット・角 240 fps のサーブ）。
    つないだものがなければ ``det`` をそのまま返す。
    """
    o = o or JoinOptions()
    if tab.empty or _fps(det) < o.min_fps:
        return det
    vis = det[(det.visible > 0) & det.x_px.notna()]
    keep = dict(zip(tab.track_id, tab.keep))
    ends = {}
    for tid, g in vis.groupby("track_id"):
        if tid not in keep or len(g) < o.min_points:
            continue
        g = g.sort_values("timestamp")
        t, px = g.timestamp.to_numpy(float), g[["x_px", "y_px"]].to_numpy(float)
        ends[tid] = (t[0], t[-1], *_end_motion(t, px, False, o.end_s), *_end_motion(t, px, True, o.end_s))
    ids = sorted(ends, key=lambda k: ends[k][0])
    succ: dict[int, tuple[float, int]] = {}
    for a in ids:
        a0, a1, _, _, pa, va = ends[a]
        for b in ids:
            b0, b1, pb, vb, _, _ = ends[b]
            if b == a or not (-o.max_overlap_s <= b0 - a1 <= o.max_gap_s) or b1 <= a1 or (keep[a] and keep[b]):
                continue
            na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
            if na < 1e-6 or nb < 1e-6 or float(va @ vb) / (na * nb) < o.min_cos or max(na, nb) / min(na, nb) > o.max_ratio:
                continue
            dt = b0 - a1
            d = float(np.linalg.norm(pa + va * dt - pb))
            if d <= o.tol_px + o.tol_frac * na * abs(dt) and (a not in succ or d < succ[a][0]):
                succ[a] = (d, b)
    # B を前にしたい A が 2 つ以上あれば、いちばん近い A だけ
    pred: dict[int, tuple[float, int]] = {}
    for a, (d, b) in succ.items():
        if b not in pred or d < pred[b][0]:
            pred[b] = (d, a)
    if not pred:
        return det
    root = {}
    for a in ids:
        if a in pred:
            p = pred[a][1]
            root[a] = root.get(p, p)
    members: dict[int, list[int]] = {}
    for b, r in root.items():
        members.setdefault(r, [r]).append(b)
    fps = _fps(det)
    bad = {r for r, m in members.items()
           if _n_breaks(vis[vis.track_id.isin(m)], fps, o.break_score)
           > sum(_n_breaks(vis[vis.track_id == k], fps, o.break_score) for k in m if keep[k])}
    root = {b: r for b, r in root.items() if r not in bad}
    if not root:
        return det
    out = det.copy()
    tid = out.track_id.to_numpy().copy()
    for b in ids:                      # 始まりの順に付けかえる（A がさらに前の軌道の続きなら、その番号にそろう）
        if b in root:
            tid[tid == b] = root[b]
    out["track_id"] = tid
    # 同じ軌道の同じコマに点が 2 つあれば、前からあった方（付けかえていない方）を残す
    v = out[out.visible > 0].assign(_moved=det.track_id.isin(list(root)).to_numpy()[(out.visible > 0).to_numpy()])
    v = v.sort_values(["_moved", "timestamp"], kind="stable")
    drop = v.index[v.duplicated(["track_id", "frame"], keep="first")]
    return out.drop(index=drop).reset_index(drop=True)


def used_points(det: pd.DataFrame, tab: pd.DataFrame) -> pd.Series:
    """``pick_tracks`` で選んだ軌道の、使う時間の中の点（``det`` と同じ並びの真偽の列）。"""
    sel = tab[tab.selected].set_index("track_id")
    t = det.timestamp
    a, b = det.track_id.map(sel.use_start), det.track_id.map(sel.use_end)
    return (t >= a - 1e-9) & (t <= b + 1e-9)
