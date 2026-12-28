"""深層学習を使わないシャトル検出（ベースライン）。

1. 3フレーム差分（前後のフレームとの差の小さい方）で動いている画素を取り出す
2. 連結成分のうち、面積が小さいもの（シャトル・その残像）を候補にする
3. 候補をフレーム間でつなぎ、等加速度の予測からのずれが小さい軌道を作る
4. 最もシャトルらしい軌道（長く・速く・滑らか）を選び、局所的な2次式から外れた点を除く

TrackNet との比較対象、およびアノテーションの初期値として使う。
4K 動画は ``process_width`` まで縮小して処理し、座標は元の解像度に戻して出力する。
"""

from __future__ import annotations

import math
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Iterable

import cv2
import numpy as np
import pandas as pd

from smash_speed.video_io import VideoMeta, VideoReader

# 検出の方法を変えたら上げる（保存済みの検出結果を使い回さないため）
DETECTOR_VERSION = 5

DETECTION_COLUMNS = ["frame", "timestamp", "x_px", "y_px", "visible", "confidence"]

CANDIDATE_THREADS = 4   # 差分の候補を並べて求めるスレッドの数（``detect_frames``）


@dataclass
class BaselineParams:
    """ベースライン検出の設定（距離は縮小後の画像の px）。"""

    process_width: int = 1280
    diff_threshold: int = 15          # 差分の閾値 [輝度]
    min_area_px: int = 2
    max_area_px: int = 600
    max_streak_area_px: int = 4000    # 細長い残像なら面積がここまでの候補を許す
    max_streak_width_px: float = 8.0  # 残像とみなす平均の太さ（面積 / 長さ）の上限 [px]
    max_candidates: int = 30          # 1フレームあたりの候補の上限（面積の小さい順ではなく差分の強い順）
    max_speed_px_s: float = 8000.0    # 画像上の最大速さ [px/s]（縮小後）。対応付けの探索半径に使う
    gate_px: float = 12.0             # 予測位置からの許容ずれ [px]（縮小後）
    gate_step_ratio: float = 0.8      # 直前の移動量に対する許容ずれの割合（カメラに近づくシャトルは画面上で加速して見える）
    max_gap_frames: int = 2           # 軌道の途切れを許すフレーム数
    min_track_len: int = 4
    outlier_px: float = 4.0           # 局所2次式からのずれがこれを超える点を外れ値とする [px]（縮小後）
    roi: list[float] | None = None    # [x0, y0, x1, y1]（元解像度 px）。None なら全体
    roi_polygon: list[list[float]] | None = None  # 多角形の範囲 [[x, y], ...]（元解像度 px）。roi と両方なら重なる部分
    min_brightness: int = 0           # 候補の最低輝度（白いシャトルに限る場合に使う）
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "BaselineParams":
        d = dict(cfg.get("detection", {}).get("baseline", {}))
        known = {k: d.pop(k) for k in list(d) if k in cls.__dataclass_fields__}
        return cls(**known, extra=d)


def candidates_from_frames(prev: np.ndarray, cur: np.ndarray, nxt: np.ndarray, p: BaselineParams,
                           roi_mask: np.ndarray | None = None) -> list[dict[str, float]]:
    """3枚のグレースケール画像から、現在フレームの小さな動体の候補を返す。

    Returns:
        候補のリスト（``x, y`` 重心 [px]、``area`` [px^2]、``strength`` 差分の総和、
        ``length`` 長軸の長さ [px]、``angle`` 長軸の向き [deg]、``brightness``）
    """
    d1 = cv2.absdiff(cur, prev)
    d2 = cv2.absdiff(nxt, cur)
    d = cv2.min(d1, d2)
    if roi_mask is not None:
        d = cv2.bitwise_and(d, roi_mask)
    _, mask = cv2.threshold(d, p.diff_threshold, 255, cv2.THRESH_BINARY)
    # 途切れた残像（ブレ）の断片を1つにまとめるため、膨張させた画像で連結成分を求める
    k = max(1, int(p.extra.get("group_px", 5)))
    grouped = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    labels[mask == 0] = 0
    out = []
    for i in range(1, n):
        x, y, w, h = stats[i, :4]
        sub = labels[y:y + h, x:x + w] == i
        area = int(sub.sum())
        if area < p.min_area_px or area > p.max_streak_area_px:
            continue
        wts = d[y:y + h, x:x + w].astype(np.float64) * sub
        s = wts.sum()
        if s <= 0:
            continue
        ys, xs = np.mgrid[y:y + h, x:x + w]
        cx, cy = (wts * xs).sum() / s, (wts * ys).sum() / s
        mu20 = (wts * (xs - cx) ** 2).sum() / s
        mu02 = (wts * (ys - cy) ** 2).sum() / s
        mu11 = (wts * (xs - cx) * (ys - cy)).sum() / s
        common = np.sqrt(((mu20 - mu02) / 2) ** 2 + mu11**2)
        major = 4 * np.sqrt(max((mu20 + mu02) / 2 + common, 0))
        angle = 0.5 * np.degrees(np.arctan2(2 * mu11, mu20 - mu02))
        # 面積の大きい候補は、細長い残像（低 fps・長い露光のシャトル）だけを残す
        if area > p.max_area_px and area / max(major, 1.0) > p.max_streak_width_px:
            continue
        bright = float(cur[y:y + h, x:x + w][sub].mean())
        if bright < p.min_brightness:
            continue
        out.append({"x": cx, "y": cy, "area": float(area), "strength": float(s),
                    "length": float(major), "angle": float(angle), "brightness": bright})
    out.sort(key=lambda c: -c["strength"])
    return out[: p.max_candidates]


_MAX_TURN_RAD = float(np.radians(30))  # 予測で引き継ぐ向きの変化の上限（1 コマあたり）


@dataclass
class _Track:
    ids: list[int]          # 候補の通し番号
    frames: list[int]
    t: list[float]
    xy: list[np.ndarray]
    misses: int = 0
    strength: float = 0.0   # 直前の候補の差分の強さ（似た強さの候補を優先してつなぐ）
    strengths: list[float] = field(default_factory=list)

    def predict(self, t: float) -> np.ndarray:
        """次の位置を予測する。

        3 点以上では「直前の移動 × 直前の移動量の比（減速・加速の割合）」で外挿し、向きの変化も引き継ぐ。
        遠ざかるシャトルは画面上で 1 コマごとに半分近くまで減速し、近づくシャトルは加速して見えるので、
        2 次式（等加速度）の外挿では逆向きに戻ったり行き過ぎたりする。
        """
        # 速さのため、2 次元の値は Python の数で計算する（numpy の配列の式と 1 ビットも同じ。F3c）。
        # 回転の行列の掛け算だけは、numpy（中で FMA を使う）と同じにならないので numpy のまま
        if len(self.t) == 1:
            return self.xy[-1]
        p1, p2 = self.xy[-2], self.xy[-1]
        x1, y1, x2, y2 = float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1])
        dt1 = self.t[-1] - self.t[-2]
        d1 = max(dt1, 1e-9)
        v1x, v1y = (x2 - x1) / d1, (y2 - y1) / d1
        steps = (t - self.t[-1]) / d1  # 直前の間隔の何倍先か
        if len(self.t) == 2:
            return np.array([x2 + v1x * dt1 * steps, y2 + v1y * dt1 * steps])
        p0 = self.xy[-3]
        d0 = max(self.t[-2] - self.t[-3], 1e-9)
        v0x, v0y = (x1 - float(p0[0])) / d0, (y1 - float(p0[1])) / d0
        n0, n1 = math.sqrt(v0x * v0x + v0y * v0y), math.sqrt(v1x * v1x + v1y * v1y)
        if n0 < 1e-9 or n1 < 1e-9:
            return np.array([x2 + v1x * dt1 * steps, y2 + v1y * dt1 * steps])
        r = min(max(n1 / n0, 0.3), 1.6)
        ang = math.atan2(v0x * v1y - v0y * v1x, v0x * v1x + v0y * v1y)
        ang = min(max(ang, -_MAX_TURN_RAD), _MAX_TURN_RAD)
        c, s_ = math.cos(ang), math.sin(ang)
        rot = np.array([[c, -s_], [s_, c]])
        # 等比級数で steps 個先まで足す（1 コマなら v1 * dt1 * r）
        pos, v = np.array([x2, y2]), np.array([v1x * dt1, v1y * dt1])
        k = 0.0
        while k < steps - 1e-9:
            frac = min(1.0, steps - k)
            v = r * (rot @ v)
            pos = pos + v * frac
            k += 1.0
        return pos


def _recent_resid(tr: _Track, n: int = 5) -> float:
    """直近 n 点に 2 次式（3 点以下なら直線）を当てはめた残差の RMS [px]。"""
    if len(tr.t) < 3:
        return 0.0
    t, xy = np.array(tr.t[-n:]), np.array(tr.xy[-n:])
    deg = 2 if len(t) >= 4 else 1
    fit = _polyfit_xy(t - t[-1], xy, deg)
    return float(np.sqrt(np.mean(np.sum((fit - xy) ** 2, axis=1))))


def _polyfit_xy(t: np.ndarray, xy: np.ndarray, deg: int, at: np.ndarray | float | None = None) -> np.ndarray:
    """x・y を t の deg 次式に当てはめ、``at``（省略なら t）での値を返す。

    2 列まとめて 1 回の ``np.polyfit`` にする（列ごとに当てはめたときと 1 ビットも同じで、呼ぶ回数が半分。F3c）。
    """
    c = np.polyfit(t, xy, deg)
    if at is None:
        return np.polyval(c, t[:, None])
    return np.polyval(c, at)


def link_tracks(cands: pd.DataFrame, p: BaselineParams) -> list[_Track]:
    """候補をフレーム間でつないで軌道を作る。

    1 つの候補を複数の軌道が使ってもよい（関係のない動き同士がたまたまつながった軌道に、
    シャトルの候補を取られないようにするため）。すべての候補から新しい軌道も始める。
    最後の 3 点が同じ軌道は重複とみなし、1 本だけを残す（``_better``）。2 点では、直前に無関係な点が
    付いた軌道と付いていない軌道の両方を残しておく（どちらが正しいかは次のコマで決まる）。
    """
    tracks: list[_Track] = []
    active: list[_Track] = []
    for frame, grp in cands.groupby("frame", sort=True):
        t = float(grp["timestamp"].iloc[0])
        pts = grp[["x", "y"]].to_numpy()
        ids = grp["cid"].to_numpy()
        strength = grp["strength"].to_numpy() if "strength" in grp else np.ones(len(pts))
        for tr in active:
            dt = t - tr.t[-1]
            pred = tr.predict(t)
            if len(tr.t) >= 2:
                # 低 fps では1フレームで大きく減速するので、直前の移動量に比例して探索半径を広げる
                step = np.linalg.norm(tr.xy[-1] - tr.xy[-2])
                radius = (p.gate_px + p.gate_step_ratio * step) * (1 + tr.misses)
            else:
                radius = p.max_speed_px_s * dt + p.gate_px
            dist = np.linalg.norm(pts - pred, axis=1)
            inside = dist <= radius
            if inside.any():
                # 予測位置に近く、直前と同じくらいの強さの候補を選ぶ（予測の近くの小さな雑音より、
                # 少し離れた本物の残像を選ぶため。低 fps で急に減速すると予測は行き過ぎる）
                ratio = np.log(np.maximum(strength, 1e-6) / max(tr.strength, 1e-6)) if tr.strength > 0 else 0.0
                cost = np.where(inside, dist / radius + 0.5 * np.abs(ratio), np.inf)
                j = int(np.argmin(cost))
                tr.strength = float(strength[j])
                tr.strengths.append(tr.strength)
                tr.ids.append(int(ids[j]))
                tr.frames.append(int(frame))
                tr.t.append(t)
                tr.xy.append(pts[j])
                tr.misses = 0
            else:
                tr.misses += 1
        active = [a for a in active if a.misses <= p.max_gap_frames]
        # 重複（最後の 3 点が同じ）の整理
        best: dict[tuple[int, int, int], _Track] = {}
        rest = []
        resid: dict[int, float] = {}   # このコマの間は軌道が変わらないので、残差は 1 本 1 回だけ計算する（F3c）
        for tr in active:
            if len(tr.ids) < 3 or tr.misses:
                rest.append(tr)
                continue
            key = (tr.ids[-3], tr.ids[-2], tr.ids[-1])
            cur = best.get(key)
            if cur is None or _better(tr, cur, p, resid):
                best[key] = tr
        active = rest + list(best.values())
        for j in range(len(pts)):
            tr = _Track([int(ids[j])], [int(frame)], [t], [pts[j]], strength=float(strength[j]),
                        strengths=[float(strength[j])])
            tracks.append(tr)
            active.append(tr)
    return _drop_subsumed([tr for tr in tracks if len(tr.t) >= 2])


def _better(a: _Track, b: _Track, p: BaselineParams, resid: dict[int, float] | None = None) -> bool:
    """重複した 2 本の軌道のうち a を残すべきか（``resid`` は軌道の ``id`` → ``_recent_resid`` の使い回し）。

    長い方を残す。ただし長い方の直近の当てはめの残差が大きい（無関係な動きから飛び移ってきた）ときは
    短い方を残す。短い軌道は点が少なく残差が小さく出るので、単純に残差を比べると長い軌道が負ける。
    """
    long_, short = (a, b) if len(a.t) >= len(b.t) else (b, a)
    step = float(np.linalg.norm(long_.xy[-1] - long_.xy[-2]))
    r = None if resid is None else resid.get(id(long_))
    if r is None:
        r = _recent_resid(long_)
        if resid is not None:
            resid[id(long_)] = r
    keep_long = r <= p.gate_px + 0.3 * step
    winner = long_ if keep_long else short
    return winner is a


def _drop_subsumed(tracks: list[_Track]) -> list[_Track]:
    """ほかの軌道の一部（同じ候補の並び）にすぎない軌道を除く。"""
    suffixes: set[tuple[int, ...]] = set()
    out = []
    for tr in sorted(tracks, key=lambda a: -len(a.ids)):
        key = tuple(tr.ids)
        if key in suffixes:
            continue
        out.append(tr)
        suffixes.update(key[k:] for k in range(len(key)))
    return out


def merge_tracks(tracks: list[_Track], p: BaselineParams) -> list[_Track]:
    """途切れた軌道をつなぐ：A の終わりから外挿した位置の近くで B が始まっていれば1本にする。

    B の候補は「A の終わりから max_gap_frames + 1 コマ以内に始まる軌道」だけを見る（全組み合わせを
    比べると、候補ごとに軌道を始める今の作り方では軌道の数が多く、遅すぎるため）。
    """
    tracks = sorted(tracks, key=lambda tr: tr.t[0])
    by_start: dict[int, list[_Track]] = {}
    for tr in tracks:
        by_start.setdefault(tr.frames[0], []).append(tr)
    # 始まりの速さは軌道ごとに 1 回だけ計算する（F3c）
    v_start = {id(tr): np.linalg.norm(tr.xy[1] - tr.xy[0]) / max(tr.t[1] - tr.t[0], 1e-9)
               for tr in tracks if len(tr.xy) >= 2}
    used: set[int] = set()
    out: list[_Track] = []
    for a in tracks:
        if id(a) in used:
            continue
        a = _Track(list(a.ids), list(a.frames), list(a.t), list(a.xy), a.misses, a.strength, list(a.strengths))
        while True:
            best, best_d = None, np.inf
            step = np.linalg.norm(a.xy[-1] - a.xy[-2]) if len(a.xy) >= 2 else p.gate_px
            va = step / max(a.t[-1] - a.t[-2], 1e-9) if len(a.xy) >= 2 else None
            preds: dict[float, np.ndarray] = {}   # 同じ時刻に始まる軌道には同じ予測を使う
            for gap in range(1, p.max_gap_frames + 2):
                for b in by_start.get(a.frames[-1] + gap, []):
                    if id(b) in used:
                        continue
                    if va is not None and len(b.xy) >= 2:
                        # つなぎ目の前後で速さが大きく変わるもの（ゆっくり動く人に、シャトルがつながるなど）はつながない
                        vb = v_start[id(b)]
                        if not 0.4 <= (vb + 1e-9) / (va + 1e-9) <= 2.5:
                            continue
                    pred = preds.get(b.t[0])
                    if pred is None:
                        pred = preds[b.t[0]] = a.predict(b.t[0])
                    d = float(np.linalg.norm(pred - b.xy[0]))
                    if d <= (p.gate_px + p.gate_step_ratio * step) * gap and d < best_d:
                        best, best_d = b, d
            if best is None:
                break
            used.add(id(best))
            a.ids += best.ids
            a.frames += best.frames
            a.t += best.t
            a.xy += best.xy
            a.strengths += best.strengths
        out.append(a)
    return out


def _local_resid(t: np.ndarray, xy: np.ndarray, w: int = 5) -> float:
    """連続する w 点ごとに 2 次式（5 点未満なら直線）を当てはめた残差 RMS の中央値 [px]。

    軌道全体に 1 本の 2 次式を当てはめると、長い軌道ほど（抵抗で形が 2 次式から外れて）残差が大きくなり、
    同じシャトルの短い一部分の方が高いスコアになってしまうため、局所的に測る。
    """
    if len(t) < w:
        fit = _polyfit_xy(t - t[0], xy, 1)
        return float(np.sqrt(np.mean(np.sum((fit - xy) ** 2, axis=1))))
    rs = []
    for k in range(len(t) - w + 1):
        tt, pp = t[k:k + w] - t[k], xy[k:k + w]
        fit = _polyfit_xy(tt, pp, 2)
        rs.append(np.sqrt(np.mean(np.sum((fit - pp) ** 2, axis=1))))
    return float(np.median(rs))


SPLIT_MIN_STEP_PX = 1.5   # 前後の 1 コマの移動がどちらもこれより小さい所は、数コマ離れた点で確かめる [px]（縮小後。0 で前のとおり）
SPLIT_MAX_SPAN = 8        # そのときに離す最大のコマ数（ここまで離しても動きが小さければ切らない）


def _span_change(t: np.ndarray, xy: np.ndarray, k: int, min_step: float, max_span: int, max_ratio: float) -> bool:
    """点 k の前後を、どちらの移動も ``min_step`` 以上になるまで離した点どうしで比べ、速さが ``max_ratio`` 倍を
    超えて変わるか向きが逆になるか。軌道の端に届いたら（確かめられないので）真、``max_span`` まで離しても
    動きが小さければ（止まっているのと見分けられないので）偽。"""
    for s in range(2, max_span + 1):
        if k - s < 0 or k + s >= len(t):
            return True
        a, b = xy[k] - xy[k - s], xy[k + s] - xy[k]
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if min(na, nb) >= min_step:
            va, vb = na / max(t[k] - t[k - s], 1e-9), nb / max(t[k + s] - t[k], 1e-9)
            ratio = (vb + 1e-6) / (va + 1e-6)
            cos = float(a @ b) / max(na * nb, 1e-9)
            return ratio > max_ratio or ratio < 1.0 / max_ratio or cos < -0.3
    return False


def split_at_jumps(tracks: list[_Track], min_len: int = 3, max_ratio: float = 3.0,
                   min_step_px: float | None = None) -> list[_Track]:
    """1 コマあたりの移動量が急に max_ratio 倍以上（または 1/max_ratio 以下）になる所や、向きが逆になる所で
    軌道を分ける（別の物に飛び移った部分を、シャトルの部分から切り離すため）。

    前後の 1 コマの移動がどちらも ``min_step_px`` より小さい所（速いコマの動画でゆっくり飛ぶシャトル）は、
    重心の揺れだけで 3 倍・逆向きに見えるので、数コマ離れた点どうしの動きでも変わっているときだけ切る（S25）。
    切る位置は今までと同じ（打った所のような本当の変わり目は、前と同じ所で切れる）。
    """
    min_step = SPLIT_MIN_STEP_PX if min_step_px is None else min_step_px
    out: list[_Track] = []
    for tr in tracks:
        t, xy = np.array(tr.t), np.array(tr.xy)
        if len(t) < 3:
            out.append(tr)
            continue
        step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        v = np.diff(xy, axis=0) / np.maximum(np.diff(t), 1e-9)[:, None]
        sp = np.linalg.norm(v, axis=1)
        cut = [0]
        for k in range(1, len(v)):
            ratio = (sp[k] + 1e-6) / (sp[k - 1] + 1e-6)
            cos = float(v[k] @ v[k - 1]) / max(sp[k] * sp[k - 1], 1e-9)
            if ratio > max_ratio or ratio < 1.0 / max_ratio or cos < -0.3:
                if max(step[k], step[k - 1]) < min_step and not _span_change(t, xy, k, min_step, SPLIT_MAX_SPAN, max_ratio):
                    continue
                cut.append(k)  # 点 k と k+1 の間で切る（点 k は前の区間の終わり）
        cut.append(len(t) - 1)
        if len(cut) == 2:
            out.append(tr)
            continue
        bounds = [0] + [c + 1 for c in cut[1:-1]] + [len(t)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a >= min_len:
                out.append(_Track(tr.ids[a:b], tr.frames[a:b], tr.t[a:b], tr.xy[a:b],
                                  strength=tr.strength, strengths=tr.strengths[a:b]))
    return out


GRAFT_MAX = 8    # 重なりで落とす軌道から、残す軌道の前後へ足す点の数の上限（0 で足さない。S27）
GRAFT_NEAR = 2   # 前後へ足すのは、落とす軌道が残す軌道の端から何コマ以内で重なり始める（終わる）とき


def _grafted(keep: _Track, keep_ids: set[int], others: list[_Track], covered: dict[int, int]) -> _Track:
    """重なりで落とした軌道（``others``）の点のうち、残す軌道 ``keep`` にないコマの点を足した軌道。

    速いコマの動画では、打った直後の速い所と遅い尾を両方持つ長い軌道が、速さの中央値が下がって、
    その一部だけの短い軌道に負け、打った直後のコマが抜ける。落とす軌道が残す軌道の端の近くで重なり始めていれば、
    その前（後）の点を ``GRAFT_MAX`` 個まで足す。重なる区間の中で残す軌道にないコマも埋める。
    ほかの残した軌道に点があるコマ（``covered``：コマ → 点のある残した軌道の数）には足さない（打った瞬間のコマを
    前の球の軌道と取り合うと、後の軌道の選び（``shot_list.shuttle_tracks``）で前の球の軌道が重なりで落ちる）。
    足した所で ``split_at_jumps`` が切るなら（打った瞬間のコマの、ほとんど動かない点など）、残す軌道を含む部分だけを使い、
    残す軌道の点まで切れてしまうなら足さない。足した点も、後の外れ値の除き（``remove_outliers``）で確かめる。
    """
    have = set(keep.frames)
    add: dict[int, tuple[int, float, np.ndarray, float]] = {}
    for o in others:
        shared = [j for j, i in enumerate(o.ids) if i in keep_ids]
        if not shared:
            continue
        j0, j1 = shared[0], shared[-1]
        so = o.strengths if len(o.strengths) == len(o.ids) else [o.strength] * len(o.ids)
        pick = []
        if o.frames[j0] - keep.frames[0] <= GRAFT_NEAR:
            pick += [j for j in range(j0) if o.frames[j] < keep.frames[0]][-GRAFT_MAX:]
        if keep.frames[-1] - o.frames[j1] <= GRAFT_NEAR:
            pick += [j for j in range(j1 + 1, len(o.ids)) if o.frames[j] > keep.frames[-1]][:GRAFT_MAX]
        pick += [j for j in range(j0 + 1, j1) if keep.frames[0] < o.frames[j] < keep.frames[-1]]
        for j in pick:
            f = o.frames[j]
            if f not in have and f not in add and not covered.get(f):   # 先に（スコアの高い順に）落とした軌道の点を使う
                add[f] = (o.ids[j], o.t[j], o.xy[j], so[j])
    if not add:
        return keep
    sk = keep.strengths if len(keep.strengths) == len(keep.ids) else [keep.strength] * len(keep.ids)
    rows = sorted([(f, i, t, xy, st) for f, i, t, xy, st in zip(keep.frames, keep.ids, keep.t, keep.xy, sk)]
                  + [(f, *v) for f, v in add.items()], key=lambda r: r[0])
    g = _Track([r[1] for r in rows], [r[0] for r in rows], [r[2] for r in rows], [r[3] for r in rows],
               strength=keep.strength, strengths=[r[4] for r in rows])
    # 足した所で動きが急に変わるなら（打った瞬間のコマの点・別の物）、そこで切って残す軌道を含む部分だけ使う
    parts = [pt for pt in split_at_jumps([g]) if keep_ids <= set(pt.ids)]
    return parts[0] if parts else keep


def _dedupe_overlapping(tracks: list[_Track], share: float = 0.5,
                        scores: dict[int, float] | None = None, graft: bool = False) -> list[_Track]:
    """候補の半分以上を共有する軌道は同じものとみなし、スコアの高い方だけを残す。

    長さで選ぶと、遠くの選手などのゆっくりした動きに、途中からシャトルがつながった軌道が残ってしまう。
    ``scores`` は軌道の ``id`` → ``track_score``（計算済みなら渡す）。
    ``graft`` が真なら、残す軌道に、落とした軌道の点を足す（``_grafted``。S27）。足した軌道のスコアは
    元の軌道のまま（並びを変えない）で、``scores`` を渡したときはそこにも書く。
    """
    def score(a: _Track) -> float:
        return scores[id(a)] if scores is not None else track_score(a)

    out: list[_Track] = []
    sets: list[set[int]] = []
    dropped: dict[int, list[_Track]] = {}   # 残した軌道の番号 → 重なりで落とした軌道（スコアの高い順）
    owners: dict[int, list[int]] = {}   # 候補の番号 → それを含む残した軌道（共有のない軌道とは比べない。F3c）
    for tr in sorted(tracks, key=lambda a: (-score(a), a.t[0])):
        ids = set(tr.ids)
        near = sorted({k for i in ids for k in owners.get(i, ())})
        dup = [k for k in near if len(ids & sets[k]) >= share * min(len(ids), len(sets[k]))]
        if dup:
            if graft:
                dropped.setdefault(max(dup, key=lambda k: len(ids & sets[k])), []).append(tr)
            continue
        for i in ids:
            owners.setdefault(i, []).append(len(sets))
        out.append(tr)
        sets.append(ids)
    if not graft:
        return out
    res = []
    count: dict[int, int] = {}   # コマ → そのコマに点がある残した軌道の数
    for tr in out:
        for f in set(tr.frames):
            count[f] = count.get(f, 0) + 1
    for k, tr in enumerate(out):
        g = _grafted(tr, sets[k], dropped[k], count) if GRAFT_MAX > 0 and k in dropped else tr
        if scores is not None and g is not tr:
            scores[id(g)] = scores[id(tr)]
        res.append(g)
    return res


def track_score(tr: _Track) -> float:
    """シャトルらしさのスコア：長さ^1.5 × 画像上の速さの中央値 ÷ (1 + 滑らかさの残差) × 向きのそろい方。

    3 点以下では 2 次式が必ずぴったり合ってしまうので、直線からのずれで滑らかさを測る。
    向きのそろい方は、1 コマごとの移動の向きが前のコマとどれだけ同じか（cos の平均、0〜1）の 2 乗。
    無関係な動き（選手の手足・ほかのコートの人）を飛び移る軌道は向きがばらばらになり、
    差分の強さ（写り方）もコマごとに大きく変わるので、強さの比のばらつきでも減点する。
    """
    t, xy = np.array(tr.t), np.array(tr.xy)
    if len(t) < 3:
        return 0.0
    speed = np.median(np.linalg.norm(np.diff(xy, axis=0), axis=1) / np.diff(t))
    resid = _local_resid(t, xy)
    v = np.diff(xy, axis=0)
    nv = np.linalg.norm(v, axis=1)
    ok = (nv[:-1] > 1e-6) & (nv[1:] > 1e-6)
    cos = np.sum(v[:-1] * v[1:], axis=1)[ok] / (nv[:-1] * nv[1:])[ok]
    coherence = float(np.clip(np.mean(cos), 0.0, 1.0)) ** 2 if ok.any() else 0.0
    # 1 コマあたりの移動量が急に何倍にもなる軌道は、別の物に飛び移っている（シャトルは減速だけで、1 コマで半分程度まで）
    sp = nv / np.maximum(np.diff(t), 1e-9)
    jump = np.abs(np.diff(np.log(np.maximum(sp, 1e-6)))) if len(sp) >= 2 else np.zeros(1)
    coherence *= float(np.exp(-max(0.0, float(jump.max()) - 0.9)))
    consistency = 1.0
    if len(tr.strengths) == len(t) and len(t) >= 2:
        jumps = np.abs(np.diff(np.log(np.maximum(tr.strengths, 1e-6))))
        consistency = float(np.exp(-max(0.0, np.median(jumps) - 0.3)))  # 隣のコマとの強さの比が 1.35 倍以内なら減点なし
    return float(len(t) ** 1.5 * speed / (1.0 + resid) * coherence * consistency)


def remove_outliers(t: np.ndarray, xy: np.ndarray, thr: float, n_neighbors: int = 4,
                    step_ratio: float = 0.25) -> np.ndarray:
    """近くの点に当てはめた 2 次式から大きく外れた点を、最も外れたものから 1 つずつ除く。

    許容するずれは ``thr`` [px] と「その点の前後の 1 コマあたりの移動量 × step_ratio」の大きい方
    （速いシャトルの残像は重心が数 px〜十数 px ぶれるため）。端の点は近い 4 点からの外挿で調べるが、
    外挿は誤差が大きいので許容を 2 倍にする。打った直後は画面上で急に減速する（遠ざかるシャトル）ので、
    近くの点の移動量の中央値ではなく、その点自身の移動量を使う（序盤の大事な点を外さないため）。
    """
    n = len(t)
    keep = np.ones(n, bool)
    for _ in range(n):
        idx = np.flatnonzero(keep)
        if len(idx) < n_neighbors + 1:
            break
        worst, worst_r = -1, 1.0
        for pos, i in enumerate(idx):
            others = np.delete(idx, pos)
            nb = others[np.argsort(np.abs(others - i), kind="stable")[:n_neighbors]]
            nb.sort()
            tt = t[nb] - t[i]
            pred = _polyfit_xy(tt, xy[nb], 2, at=0.0)
            near = [k for k in (pos - 1, pos + 1) if 0 <= k < len(idx)]
            step = max(np.linalg.norm(xy[i] - xy[idx[k]]) / max(abs(idx[k] - i), 1) for k in near)
            extrap = 2.0 if (tt.min() > 0 or tt.max() < 0) else 1.0
            r = np.linalg.norm(xy[i] - pred) / (extrap * max(thr, step_ratio * step))
            if r > worst_r:
                worst, worst_r = i, r
        if worst < 0:
            break
        keep[worst] = False
    return keep


def make_roi_mask(p: BaselineParams, shape: tuple[int, int], scale: float) -> np.ndarray | None:
    """検出する範囲（``roi`` の四角と ``roi_polygon`` の多角形の重なり）のマスク（縮小後の画像の大きさ）。

    範囲の指定がなければ None。
    """
    if p.roi is None and p.roi_polygon is None:
        return None
    mask = np.full(shape, 255, np.uint8)
    if p.roi is not None:
        rect = np.zeros(shape, np.uint8)
        x0, y0, x1, y1 = (np.array(p.roi) * scale).round().astype(int)
        rect[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = 255
        mask = cv2.bitwise_and(mask, rect)
    if p.roi_polygon is not None:
        poly = np.zeros(shape, np.uint8)
        cv2.fillPoly(poly, [(np.asarray(p.roi_polygon, float) * scale).round().astype(np.int32)], 255)
        mask = cv2.bitwise_and(mask, poly)
    return mask


def detect(meta: VideoMeta, start_s: float | None = None, end_s: float | None = None,
           params: BaselineParams | None = None, n_tracks: int = 1,
           return_candidates: bool = False, exclusive: bool = True) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """動画の区間 [start_s, end_s] [s] でシャトルを検出する。

    Args:
        meta: 動画のメタデータ
        start_s, end_s: 区間（実時間）[s]
        params: 設定
        n_tracks: 出力する軌道の数（スコアの高い順）
        return_candidates: 候補の一覧も返す
        exclusive: 真なら 1 フレーム 1 点（スコアの高い軌道を優先）。偽なら上位の軌道をすべて
            （同じフレームに複数行あってよい）出力する。解析では偽にして、打球音・打つ人の位置で軌道を選ぶ

    Returns:
        フレームごとの検出（列 ``frame, timestamp, x_px, y_px, visible, confidence`` と
        ``track_id, length_px, angle_deg, area_px``。座標は元の解像度）
    """
    p = params or BaselineParams()
    scale = min(1.0, p.process_width / meta.width)
    with VideoReader(meta, scale=scale) as reader:
        gray = ((i, t, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)) for i, t, img in reader.iter_range(start_s, end_s))
        return detect_frames(gray, scale, p, n_tracks, return_candidates, exclusive)


def detect_frames(frames: Iterable[tuple[int, float, np.ndarray]], scale: float, p: BaselineParams,
                  n_tracks: int = 1, return_candidates: bool = False, exclusive: bool = True
                  ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """縮小済みのグレースケール画像の並び（番号, 実時間 [s], 画像）からシャトルを検出する（``detect`` の本体）。

    ``scale`` は元の解像度に対する縮小率。出力の座標は元の解像度に戻す。動画全体を 1 回だけ読んで
    複数の区間を検出する一括処理（``batch``）からも使う。
    """
    roi_mask = None
    rows: list[dict[str, float]] = []
    frames_meta: list[tuple[int, float]] = []
    buf: list[tuple[int, float, np.ndarray]] = []
    # 差分の候補はコマごとに関係しないので、いくつかのスレッドで並べて求める（OpenCV の処理の間は
    # ほかのスレッドが動ける）。結果はコマの順に受け取るので、1 つずつ求めたときと同じ（F3c）
    pending: deque[tuple[int, float, Future]] = deque()

    def collect(n_left: int) -> None:
        while len(pending) > n_left:
            fi, ft, fut = pending.popleft()
            for cand in fut.result():
                rows.append({"frame": fi, "timestamp": ft, **cand})

    with ThreadPoolExecutor(max_workers=CANDIDATE_THREADS) as pool:
        for i, t, g in frames:
            g = cv2.GaussianBlur(g, (3, 3), 0)
            if roi_mask is None:
                roi_mask = make_roi_mask(p, g.shape[:2], scale)
            buf.append((i, t, g))
            frames_meta.append((i, t))
            if len(buf) < 3:
                continue
            (_, _, a), (fi, ft, b), (_, _, c) = buf[-3:]
            pending.append((fi, ft, pool.submit(candidates_from_frames, a, b, c, p, roi_mask)))
            collect(2 * CANDIDATE_THREADS)
            buf = buf[-2:]
        collect(0)
    return detections_from_candidates(pd.DataFrame(rows), frames_meta, scale, p, n_tracks, return_candidates, exclusive)


def detections_from_candidates(cands: pd.DataFrame, frames_meta: list[tuple[int, float]], scale: float,
                               p: BaselineParams, n_tracks: int = 1, return_candidates: bool = False,
                               exclusive: bool = True) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """差分の候補（縮小後の座標）から軌道を組み、上位の軌道をコマごとの検出にする（``detect_frames`` の後半）。

    ``frames_meta`` は読んだコマの（番号, 実時間 [s]）。候補を残しておけば、動画を読み直さずに軌道の組み方を比べられる。
    """
    out = pd.DataFrame({"frame": [f for f, _ in frames_meta], "timestamp": [t for _, t in frames_meta]})
    for col, val in (("x_px", np.nan), ("y_px", np.nan), ("visible", 0), ("confidence", 0.0),
                     ("track_id", -1), ("length_px", np.nan), ("angle_deg", np.nan), ("area_px", np.nan)):
        out[col] = val
    if cands.empty:
        return (out, cands) if return_candidates else out
    cands["cid"] = np.arange(len(cands))
    tracks = split_at_jumps(merge_tracks(link_tracks(cands, p), p))
    tracks = [tr for tr in tracks if len(tr.t) >= p.min_track_len]
    scores = {id(tr): track_score(tr) for tr in tracks}   # スコアは 1 本 1 回だけ計算する（F3c）
    tracks = _dedupe_overlapping(tracks, scores=scores, graft=True)
    tracks = sorted(tracks, key=lambda tr: scores[id(tr)], reverse=True)[:n_tracks]
    idx_of = {f: k for k, f in enumerate(out["frame"])}
    cand_vals = cands[["x", "y", "length", "angle", "area"]].to_numpy()
    extra_rows = []
    first: dict[int, list[float]] = {}   # コマの行 → そのコマのいちばんスコアの高い軌道の点（最後にまとめて書く。F3c）
    for tid, tr in enumerate(tracks):
        t, xy = np.array(tr.t), np.array(tr.xy)
        keep = remove_outliers(t, xy, p.outlier_px)
        score = scores[id(tr)]
        for k, cid in enumerate(tr.ids):
            if not keep[k]:
                continue
            cx, cy, clen, cang, carea = cand_vals[cid]
            vals = [cx / scale, cy / scale, 1, min(1.0, score / (score + 1000.0)), tid,
                    clen / scale, cang, carea / scale**2]
            r = idx_of[tr.frames[k]]
            if r in first:
                if not exclusive:
                    extra_rows.append([tr.frames[k], tr.t[k], *vals])
                continue
            first[r] = vals
    if first:
        rows_at = np.fromiter(first.keys(), int, len(first))
        vals_at = list(first.values())
        for j, col in enumerate(["x_px", "y_px", "visible", "confidence", "track_id", "length_px", "angle_deg", "area_px"]):
            col_vals = out[col].to_numpy().copy()
            col_vals[rows_at] = [v[j] for v in vals_at]
            out[col] = col_vals
    if extra_rows:
        out = pd.concat([out, pd.DataFrame(extra_rows, columns=out.columns)], ignore_index=True)
        out = out.sort_values(["frame", "track_id"], kind="stable").reset_index(drop=True)
    out["visible"] = out["visible"].astype(int)
    out["track_id"] = out["track_id"].astype(int)
    if return_candidates:
        cands[["x", "y", "length"]] /= scale
        return out, cands
    return out
