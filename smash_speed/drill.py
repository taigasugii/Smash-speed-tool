"""基礎打ちの解析（コート合わせなし）。

コート合わせがなくても、画像の上のシャトルの検出・打球音・（あれば）人の枠だけで、打球の時刻は出せる。
このモジュールは、動画 1 本の全コマの検出と打球（G2a）、画像の上の 2 人での打った側（G3）、続いた打ち合いの区切り（G4）。
続く課題で、まとめ（G5）を足す。

出力（``<出力先>/``）：``detections.csv``（1 コマ 1 点に絞った検出）・``onsets.csv``（打球音の候補）・``hits.csv``（打球）・
``drill_detect.json``（件数と所要時間）。``--people`` のとき ``people.csv``（人の枠）と ``drill_sides.json``（打った側。G3）。
``drill_segments.csv``（続いた打ち合いの区切り。G4）。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from smash_speed.errors import AnalysisError
from smash_speed.hits import Hit, find_hits, match_hits
from smash_speed.session_change import drill_change_words, drill_changes, streak_rows
from smash_speed.shot_list import (DETECTIONS_FILE, TRACKNET_THRESHOLD, TRY_BASELINE_HINT, ShotListOptions, TrackFilter,
                                   choose_tracknet, detect_all, hit_onsets, load_detections, one_per_frame,
                                   onset_sound, recorded_at, select_tracks, tracknet_detections, tracknet_hint)
from smash_speed.slow_motion import add_warning, slow_motion_warning
from smash_speed.synth_drill import DrillOptions
from smash_speed.video_io import check_video, probe

HITS_FILE = "hits.csv"
ONSETS_FILE = "onsets.csv"
DETECT_INFO_FILE = "drill_detect.json"
HITS_VERSION = 8    # 打球の見つけ方の版（``drill_detect.json`` の ``hits_version``）。本数・テンポが変わる直しをしたら上げる。違う版どうしは比べない
SEGMENTS_ONLY_SINCE = 5   # この版から ``HITS_VERSION`` までは、打球の見つけ方は同じで、続いた打ち合いの区切り・つなぎ方・数え方だけが違う


# =============================================================================
# 画像の上だけの軌道の絞り込み
# =============================================================================
def image_track_table(det: pd.DataFrame, width: int, flt: TrackFilter | None = None) -> pd.DataFrame:
    """``shot_list.track_table`` の、コートの空間を使わない版。点の数・長さ・画像の上の速さと広がりだけで残す軌道を決める。

    列は ``track_table`` と同じ（``inside`` は 1、``speed_max_mps`` は無限大にして、コートの条件は通す）。
    """
    flt = flt or TrackFilter()
    W = float(width)
    rows = []
    for tid, g in det[(det.visible > 0) & det.x_px.notna()].groupby("track_id"):
        g = g.sort_values("timestamp")
        t, uv = g.timestamp.to_numpy(float), g[["x_px", "y_px"]].to_numpy(float)
        speed = 0.0
        if len(t) >= 2:
            speed = float(np.median(np.linalg.norm(np.diff(uv, axis=0), axis=1) / np.maximum(np.diff(t), 1e-9))) / W
        u0 = float(uv[0, 0]) / W
        rows.append({"track_id": int(tid), "n": len(t), "t_start": float(t[0]), "t_end": float(t[-1]),
                     "duration_s": float(t[-1] - t[0]), "image_speed": speed,
                     "extent": float(np.linalg.norm(uv.max(0) - uv.min(0))) / W, "inside": 1.0,
                     "speed_max_mps": float("inf"), "edge_start": bool(min(u0, 1.0 - u0) < flt.edge_margin)})
    tab = pd.DataFrame(rows, columns=["track_id", "n", "t_start", "t_end", "duration_s", "image_speed", "extent",
                                      "inside", "speed_max_mps", "edge_start"])
    tab["keep"] = ((tab.n >= flt.min_points) & (tab.duration_s >= flt.min_duration_s)
                   & (tab.image_speed <= flt.max_image_speed) & (tab.image_speed >= flt.min_image_speed)
                   & (tab.extent >= flt.min_extent))
    return tab


def drill_tracks(det: pd.DataFrame, width: int, flt: TrackFilter | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """重なった軌道を含む検出から、シャトルらしい軌道を画像の上の条件で残し（``image_track_table``）、
    同じ時間に重なったものから選んで（``select_tracks``）1 コマ 1 点にする。``shot_list.shuttle_tracks`` の、コート合わせなし版。"""
    tab = image_track_table(det, width, flt)
    tab["selected"] = select_tracks(tab, flt)
    return one_per_frame(det, det.track_id.isin(tab.track_id[tab.selected])), tab


# =============================================================================
# 打球
# =============================================================================
# 練習の打球の見つけ方（``find_hits`` の既定からの変更。合成の斜めカメラの 30fps で、雑音なし 再現率 0.96・適合率 0.98、
# 既定の雑音 0.86・0.82。変える前は 0.79・0.84 と 0.72・0.70）
DRILL_HIT_KWARGS: dict[str, Any] = {
    "rally_both_sides": False,    # 続いた打ち合いの最初と最後の打球は、前か後ろのシャトルが見えない（サーブ・球出し、落ちる球）
    "min_track_score": 3.0,       # 音があるとき、音のない軌道の変化は、はっきりしたものだけ（斜めのカメラは向きの変化が小さく、偽の変化が多い）
    "min_audio_strength": 20.0,   # 軌道の変化が小さくても、音がはっきりしていれば打球にする
    # なめらかな飛行の途中の変化と音の組を除く決まり（S57）は使わない：``min_track_score`` が高いので音と組になる変化の多くに掛かり、
    # 練習の動画 4 本で打球の再現率 0.978 → 0.973・とぎれ 0.828 / 0.889 → 0.793 / 0.852 に下がった
    "smooth_noise": 0.0,
}


def drill_hits(det: pd.DataFrame, fps: float, onsets: list[tuple[float, float]] | None, frame_size: tuple[int, int],
               pick: bool = True, sound: tuple[np.ndarray, int] | None = None, **kw: Any) -> list[Hit]:
    """絞り込んだ検出と打球音から打球を見つける（``hits.find_hits``。コート合わせがないので、打った側は空欄）。

    練習は続けて打つので、``rally_gap_s`` は既定のまま。打った側をそろえる単位は G3 で決める。
    見つけた後に、``clean_drill_hits`` で弱い打球と重なった打球を、``drop_floor_bounces`` で床に落ちた音を、
    ``drop_weak_hits`` でシャトルの動きのない打球音と飛んでいる途中の弱い変化を外す。
    ふつうの見つけ方の検出は、先に ``drop_weak_tracks`` で確からしさの低い軌道の点を外しておく（S64）。
    最後に、この決まりの打球を手がかりの 1 つにして、候補の並びごと選び直す（``drill_pick``。G2f）。打球音がないとき・打球が
    少ないとき・``pick`` が偽のときは、決まりの打球をそのまま返す。``sound``（打球音を探した波形とサンプリング周波数）があれば、音色も使う（N20）。
    """
    det = drop_weak_tracks(det)
    rule = drill_rule_hits(det, fps, onsets, frame_size, **kw)
    if not (pick and onsets):
        return rule
    from smash_speed.drill_pick import pick_drill_hits

    picked = pick_drill_hits(det, fps, onsets, frame_size, rule, sound=sound)
    return rule if picked is None else picked


# ふつうの見つけ方（``detection.baseline``）の軌道の確からしさ（軌道の点 s を s / (s + 1000) にした値）の下限（S64）。
# 練習の動画 4 本の正解のある 20 区間で、とぎれの間の拾う・つく・手で持つ球の短く遅い軌道が打球になり、見つけすぎ 149 本の
# ほとんどが打ち合いの外にあった（まわりの点の確からしさの中央値 0.74、正しい打球は 0.96）。0.8 で打球 0.924 / 0.741 → 0.909 / 0.897、
# 区切りの打ち合い 0.232 / 0.259 → 0.389 / 0.446（0.85 では再現率が 0.890 に下がる）
WEAK_TRACK_CONF = 0.8


def drop_weak_tracks(det: pd.DataFrame, min_conf: float = WEAK_TRACK_CONF) -> pd.DataFrame:
    """ふつうの見つけ方の検出（``length_px`` の列がある）から、確からしさが ``min_conf`` より低い点を外す（見えないコマにする）。

    学習したモデル（TrackNet）の検出・合成の検出には ``length_px`` の列がないので、そのまま返す。外す点がなければ元の表を返す。
    """
    if min_conf <= 0 or "length_px" not in det.columns or "confidence" not in det.columns:
        return det
    low = (det.visible > 0) & (det.confidence.fillna(0.0) < min_conf)
    if not low.any():
        return det
    det = det.copy()
    det.loc[low, ["x_px", "y_px"]] = np.nan
    det.loc[low, "visible"] = 0
    det.loc[low, "track_id"] = -1
    return det


def drill_rule_hits(det: pd.DataFrame, fps: float, onsets: list[tuple[float, float]] | None, frame_size: tuple[int, int],
                    **kw: Any) -> list[Hit]:
    """決まりだけで見つけた打球（G2d まで）。"""
    base = dict(DRILL_HIT_KWARGS)
    if not onsets:
        del base["min_track_score"]   # 音がなければ軌道の変化だけが手がかりなので、しきい値を上げない
    hits = clean_drill_hits(find_hits(det, fps, onsets, camera=None, frame_size=frame_size, **{**base, **kw}))
    return drop_weak_hits(drop_floor_bounces(hits, det), det, frame_size)


# 練習の打球の後始末（G2b。練習の動画 2 本のコマで決めた正解 135 本で、再現率 0.985 のまま適合率 0.675 → 0.801。
# 合成の斜めのカメラ 4 種類 × 3 場面では、雑音なし 0.962・0.988 → 0.962・0.994、既定の雑音 0.781・0.754 → 0.766・0.807）
MIN_HIT_GAP_S = 0.25       # これより近い 2 本は同じ打球（正解の打球の間は、実動画で 0.44 秒、合成で 0.27 秒より長い）
MIN_MOVED_SCORE = 1.5      # 打球音と時刻が合わず軌道の時刻にした打球を残す、向きの変化の大きさ
LOUD_MOVED = 2.0           # ただし打球音の強さが、打球音の中央値のこの倍以上なら残す（0 なら使わない。G2d）


def clean_drill_hits(hits: list[Hit], min_gap_s: float = MIN_HIT_GAP_S,
                     min_moved_score: float = MIN_MOVED_SCORE, loud_moved: float = LOUD_MOVED) -> list[Hit]:
    """``find_hits`` の結果から、練習で多い見つけすぎを外す。

    - 打球音と組になったが時刻が合わず、軌道の時刻にした打球（``method`` が track で音の強さがある）は、向きの変化が
      ``min_moved_score`` より小さければ外す（音のない軌道の変化にかける ``min_track_score`` を通っていない弱いもの）。
      打球音が中央値の ``loud_moved`` 倍以上なら残す（強い音の球出し）。
    - ``min_gap_s`` より近い打球は 1 本にする。向きの変化と打球音がそろった方、次に音の強い方、変化の大きい方を残す。
    """
    heard = [h.audio_strength for h in hits if h.audio_strength > 0]
    loud = loud_moved * float(np.median(heard)) if loud_moved > 0 and heard else float("inf")
    cand = [h for h in hits if not (h.method == "track" and 0 < h.audio_strength < loud and h.score < min_moved_score)]
    keep: list[Hit] = []
    for h in sorted(cand, key=lambda h: (h.method == "audio+track" and h.score >= 1.0, h.audio_strength, h.score),
                    reverse=True):
        if all(abs(h.t - k.t) >= min_gap_s for k in keep):
            keep.append(h)
    return sorted(keep, key=lambda h: h.t)


# 床に落ちた音を外す（G4b。練習の動画 4 本の前半の区間で選んだ。外れたのは見つけすぎ 7 本と、数えない「つなぎ」1 本だけ。JOURNAL）
FLOOR_HIT_QUANTILE = 0.95      # 音のはっきりした打球で、シャトルがこの割合より下に写った打球は無い、とみなす高さ
FLOOR_HIT_AUDIO = 0.6          # 打球音の強さが、動画の中の中央値のこの倍より弱いものを「弱い」とする


def drop_floor_bounces(hits: list[Hit], det: pd.DataFrame, quantile: float = FLOOR_HIT_QUANTILE,
                       weak_audio: float = FLOOR_HIT_AUDIO, window_s: float = 0.1) -> list[Hit]:
    """シャトルが床の近くに写っていて、打球音が弱い打球（落ちたシャトルが床で跳ねる音・向きの変化）を外す。

    床の近さは動画ごとに決める：打球音が中央値以上の打球の瞬間（前後 ``window_s``）のシャトルの高さの ``quantile`` の位置より下。
    打球音のある打球かシャトルの見える打球が 10 本に満たなければ、何も外さない。
    """
    heard = [h.audio_strength for h in hits if h.audio_strength > 0]
    v = det[det.visible > 0].dropna(subset=["x_px", "y_px"]).sort_values("timestamp")
    if len(heard) < 10 or v.empty:
        return hits
    median = float(np.median(heard))
    t, y = v.timestamp.to_numpy(float), v.y_px.to_numpy(float)
    heights: list[float | None] = []
    for h in hits:
        tc = h.t if h.t_track is None else h.t_track
        i, j = np.searchsorted(t, [tc - window_s, tc + window_s])
        heights.append(float(np.median(y[i:j])) if j > i else None)
    strong = [q for h, q in zip(hits, heights) if q is not None and h.audio_strength >= median]
    if len(strong) < 10:
        return hits
    floor_y = float(np.quantile(strong, quantile))
    return [h for h, q in zip(hits, heights)
            if q is None or q <= floor_y or h.audio_strength >= weak_audio * median]


# シャトルの動きのない打球音・飛んでいる途中の弱い向きの変化を外す（G2d。練習の動画 4 本の前半の区間で選んだ。JOURNAL）
STILL_WINDOW_S = 1.0       # 打球音だけの打球の前後これだけの間の、シャトルの写る広がりを見る [s]
STILL_SPAN = 0.15          # その広がりが画像の幅のこの割合より狭ければ、シャトルが打ち合いで飛んでいない
STILL_AUDIO = 1.5          # ただし打球音の強さが動画の中の中央値のこの倍以上なら残す（打つ人が画面の外の打球）
WEAK_SCORE = 1.0           # 打球音の近くで、しきい値を下げて見つけた向きの変化（``find_hits`` の weak_scale）がこれより小さく、
WEAK_AUDIO = 1.0           # 打球音の強さも中央値のこの倍より弱ければ、飛んでいる途中の変化と隣のコートの音とみなす
AFTER_WINDOW_S = 0.5       # 打球音だけの打球の直後・直前これだけの間のシャトルの動きを見る [s]
AFTER_SPEED = 0.3          # 直後に写ったシャトルの速さ（画像の幅 / 秒）がこれより遅ければ、打たれて飛んだ球ではない（落ちる・拾い上げる）
LANDED_GAP_S = 0.3         # 直後に写らず、直前に写っていたシャトルが音よりこれだけ前に消えていれば、床に落ちた音
NEAR_S = 0.15              # 音のこれだけ前・後にシャトルが写っていて ``AFTER_SPEED`` より速ければ、飛んでいる球を打った音として残す [s]
ENTER_GAP_S = 0.4          # 画面に入ってきたばかりのシャトルの打球が、強い打球音のこれだけ後なら、その打球の球が写っただけ [s]
SPLIT_SCORE = 1.8          # 向きの変化がこれより小さく、
SPLIT_AUDIO = 0.5          # 打球音も中央値のこの倍より弱い打球で、
SPLIT_RATIO = 1.6          # 前後の打球の間がふだんの打球の間（近くの中央値）のこの倍より短ければ、1 つの間を割った偽の打球とみなす
ENTER_RATIO = 2.0          # 「強い」は、前の打球音がこの倍以上
EDGE_MARGIN = 0.05         # 音の前後で最も近く写ったシャトルが画像の端からこの割合（長い辺の）以内なら、画面の外で打った球として残す


def drop_weak_hits(hits: list[Hit], det: pd.DataFrame, frame_size: tuple[int, int], still_window_s: float = STILL_WINDOW_S,
                   still_span: float = STILL_SPAN, still_audio: float = STILL_AUDIO, weak_score: float = WEAK_SCORE,
                   weak_audio: float = WEAK_AUDIO, after_window_s: float = AFTER_WINDOW_S,
                   after_speed: float = AFTER_SPEED, landed_gap_s: float = LANDED_GAP_S,
                   near_s: float = NEAR_S, edge_margin: float = EDGE_MARGIN, enter_gap_s: float = ENTER_GAP_S,
                   enter_ratio: float = ENTER_RATIO, split_score: float = SPLIT_SCORE, split_audio: float = SPLIT_AUDIO,
                   split_ratio: float = SPLIT_RATIO) -> list[Hit]:
    """手がかりの弱い打球を外す。

    - 打球音だけの打球（``method`` が audio）で、前後 ``still_window_s`` にシャトルが画像の幅の ``still_span`` より広く動いていない
      もの（落ちた球・拾う所・隣のコートの音）。音の前後 ``near_s`` に速く飛ぶシャトルが写っていれば残す（直前・直後のほかの点が
      写っていない打球）。打球音が中央値の ``still_audio`` 倍以上なら残す。
    - 打球音だけの打球で、直後 ``after_window_s`` に写ったシャトル（3 点以上）が ``after_speed`` より遅いもの（落ちる球・拾い上げる球）。
      直後に写らず、直前に写っていたシャトルが音の ``landed_gap_s`` より前に消えたもの（床に落ちて止まった音）。
      打球音が中央値の ``still_audio`` 倍以上か、音の前後で最も近く写ったシャトルが画像の端から ``edge_margin`` 以内（打つ所が
      画面の外：高いクリア・画面の外の人）なら残す。
    - 打球音と組になった軌道の時刻の前 ``near_s`` にシャトルが写っていない（画面に入ってきたばかりの）打球で、前の打球が
      ``enter_gap_s`` 以内にあり、その打球音が ``enter_ratio`` 倍以上強いもの（画面の外で打った球が入ってきただけ。IMG_5289 の手前の人）。
    - 打球音と組になった向きの変化が ``weak_score`` より小さく（しきい値を下げて見つけたもの）、打球音も中央値の ``weak_audio`` 倍より弱いもの。

    - 最後に、直前にシャトルが写っている向きの変化で、変化が ``split_score`` より小さく打球音も中央値の ``split_audio`` 倍より弱く、
      前の打球から次の打球までが、近くの打球の間の中央値の ``split_ratio`` 倍より短いもの（打ち合いの 1 つの間を割った、飛んでいる途中の変化）。

    打球音のある打球が 10 本に満たなければ、何も外さない（中央値が決まらない）。``still_span``・``weak_score``・``after_speed``・
    ``landed_gap_s`` が 0 なら、その決まりは使わない。
    """
    heard = [h.audio_strength for h in hits if h.audio_strength > 0]
    if len(heard) < 10:
        return hits
    median = float(np.median(heard))
    v = det[(det.visible > 0) & det.x_px.notna()].sort_values("timestamp")
    t, uv = v.timestamp.to_numpy(float), v[["x_px", "y_px"]].to_numpy(float)
    width, height = float(frame_size[0]), float(frame_size[1])

    def off_view(tc: float) -> bool:
        """音の直前・直後に最も近く写ったシャトルが、画像の端の近く（画面の外から入った・外へ出た球）。"""
        if edge_margin <= 0:
            return False
        m = edge_margin * max(width, height)
        for k in (np.flatnonzero((t >= tc - still_window_s) & (t < tc))[-1:],
                  np.flatnonzero((t > tc) & (t <= tc + still_window_s))[:1]):
            for x, y in uv[k]:
                if min(x, width - x, y, height - y) < m:
                    return True
        return False

    def span(tc: float) -> float:
        i, j = np.searchsorted(t, [tc - still_window_s, tc + still_window_s])
        if j <= i:
            return 0.0
        p = uv[i:j]
        return float(np.linalg.norm(p.max(0) - p.min(0))) / width

    def speed(k: np.ndarray) -> float:
        if len(k) < 2 or len(np.unique(t[k])) < 2:
            return 0.0
        return float(np.linalg.norm(np.polyfit(t[k], uv[k], 1)[0])) / width

    def flying(tc: float) -> bool:
        """音の直前か直後に、速く飛ぶシャトルが写っている。"""
        b = np.flatnonzero((t >= tc - near_s) & (t < tc))
        a = np.flatnonzero((t > tc) & (t <= tc + near_s))
        return any(len(k) >= 2 and speed(k[-5:] if k is b else k[:5]) >= after_speed for k in (b, a))

    def not_struck(tc: float) -> bool:
        """直後のシャトルが遅い、または直前に写っていたシャトルが音より前に消えた（打たれて飛んでいない）。"""
        a = np.flatnonzero((t > tc) & (t <= tc + after_window_s))
        if len(a) >= 3:
            return after_speed > 0 and speed(a[:5]) < after_speed
        b = np.flatnonzero((t >= tc - after_window_s) & (t < tc))
        return len(b) >= 3 and len(a) == 0 and landed_gap_s > 0 and tc - float(t[b[-1]]) > landed_gap_s

    out: list[Hit] = []
    for h in sorted(hits, key=lambda h: h.t):
        if (enter_gap_s > 0 and h.method == "audio+track" and h.t_track is not None and out
                and h.t - out[-1].t < enter_gap_s and out[-1].audio_strength >= enter_ratio * h.audio_strength
                and not np.any((t >= h.t_track - near_s) & (t < h.t_track - 1e-6))):
            continue
        quiet = h.method == "audio" and h.audio_strength < still_audio * median and not off_view(h.t)
        if quiet and still_span > 0 and span(h.t) < still_span and not flying(h.t):
            continue
        if quiet and not_struck(h.t):
            continue
        if (weak_score > 0 and h.method == "audio+track" and h.score < weak_score
                and h.audio_strength < weak_audio * median):
            continue
        out.append(h)
    if split_ratio <= 0 or len(out) < 5:
        return out
    tt = np.array([h.t for h in out])
    gaps = np.diff(tt)
    keep = np.ones(len(out), bool)
    for k in range(1, len(out) - 1):
        h = out[k]
        if not (h.method != "audio" and h.score < split_score and h.audio_strength < split_audio * median
                and h.t_track is not None and np.any((t >= h.t_track - near_s) & (t < h.t_track - 1e-6))):
            continue
        near = gaps[max(0, k - 5):k + 5]
        near = near[near < 2.5]     # 打ち合いの中の間だけ
        if len(near) >= 3 and tt[k + 1] - tt[k - 1] < split_ratio * float(np.median(near)):
            keep[k] = False
    return [h for h, ok in zip(out, keep) if ok]


def hits_table(hits: list[Hit]) -> pd.DataFrame:
    cols = list(Hit(0.0).to_dict())
    return pd.DataFrame([h.to_dict() for h in hits], columns=cols)


# =============================================================================
# 動画 1 本
# =============================================================================
@dataclass
class DrillDetectOptions:
    video: Path
    out_dir: Path
    capture_fps: float | None = None
    start_s: float | None = None
    end_s: float | None = None
    audio: Path | None = None
    use_audio: bool = True
    tracknet: Path | None = None      # 学習したモデル（``shot_list.choose_tracknet`` で決める）
    detections: Path | None = None    # 自前の検出 CSV（あれば全コマの検出はしない）
    tracknet_threshold: float = TRACKNET_THRESHOLD
    tracknet_fallback: bool = False
    roi: list[float] | None = None
    # 人を何コマか探して、印のないスローモーションを人の大きさでも確かめる（S29。あとで打った側を決めるときは、そこで確かめるので要らない）
    people_check: bool = True


def detect(o: DrillDetectOptions, cfg: dict[str, Any], progress: Callable[[str], None] = print) -> dict[str, Any]:
    """動画の全コマのシャトルの検出と打球音から、打球を見つけて ``<出力先>/`` に書き、件数と所要時間を返す。"""
    t0 = time.time()
    timings: dict[str, float] = {}
    mark = [t0]

    def lap(name: str) -> None:
        now = time.time()
        timings[name] = round(now - mark[0], 2)
        mark[0] = now

    out = Path(o.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta = probe(o.video, o.capture_fps, cfg)
    check_video(meta, progress)
    lap("probe")
    onsets = hit_onsets(meta, cfg, out, o.audio, o.start_s, o.end_s) if o.use_audio else None
    if onsets is not None:
        pd.DataFrame(onsets, columns=["t", "strength"]).to_csv(out / ONSETS_FILE, index=False)
        progress(f"[進行] 打球音の候補 {len(onsets)} 個")
    lap("audio")

    # コート合わせがないので、ショットの一覧の検出の段階と同じ道具を、カメラなしで使う
    so = ShotListOptions(o.video, Path(), out, o.capture_fps, o.start_s, o.end_s, tracknet=o.tracknet,
                         tracknet_threshold=o.tracknet_threshold)
    tracknet, det_path, note = o.tracknet, o.detections, None
    if tracknet is not None:
        try:
            det_path = tracknet_detections(so, out, progress)
        except (OSError, RuntimeError, ValueError, AnalysisError) as e:
            if not o.tracknet_fallback:
                raise
            note = f"学習したモデルで検出できなかったので、今の検出で探した（{str(e).strip()[-300:]}）"
            progress(f"[進行] {note}")
            tracknet = None
    hint = None
    if det_path is not None:
        # 印のないスローモーションは、1 コマ 1 点に絞った後に人の大きさと合わせて確かめる（``check_slow_with_people``、
        # 打った側を決めるときは ``sides_for_dir``）。ここで画面の幅だけで知らせると、後で取り消せない（S32）
        det = load_detections(det_path, meta, o.start_s, o.end_s)
    else:
        # 既定のモデルのファイルはあるのに、この PC で動かせないとき（torch も .onnx もない）は、書き出し方を出す（K1）
        hint = tracknet_hint(cfg)
        if hint:
            progress(f"[進行] {hint}")
            progress("[進行] シャトルを探しています")          # 画面の下の帯には最後の行が出続ける
        det = detect_all(meta, cfg, o.start_s, o.end_s, o.roi, exclusive=False, progress=progress)
    lap("shuttle_detect")
    det, tab = drill_tracks(det, meta.width)
    det.to_csv(out / DETECTIONS_FILE, index=False)
    n_vis = int(det.visible.sum())
    if n_vis < 5:
        raise AnalysisError("シャトルがほとんど見つかりませんでした。", ["シャトルが写っている動画かを確かめてください。"]
                            + ([TRY_BASELINE_HINT] if tracknet is not None else []))
    progress(f"[進行] シャトルらしい軌道 {int(tab.selected.sum())} / {len(tab)} 本、見えたコマ {n_vis} / {len(det)}")
    lap("shuttle_tracks")
    if o.people_check and abs(meta.time_scale - 1.0) <= 0.01:
        check_slow_with_people(det, meta, o.start_s, o.end_s, progress)
        lap("slow_check")

    hits = drill_hits(det, meta.capture_fps, onsets, (meta.width, meta.height),
                      sound=onset_sound(meta, out, o.audio) if onsets else None)
    hits_table(hits).to_csv(out / HITS_FILE, index=False)
    lap("hits")
    t_lo = float(det.timestamp.min())
    minutes = max((float(det.timestamp.max()) - t_lo) / 60.0, 1e-9)
    info = {"video": str(o.video), "video_warnings": meta.warnings, "recorded_at": recorded_at(meta), "frame_size": [int(meta.width), int(meta.height)], "duration_s": round(minutes * 60.0, 2), "start_s": round(t_lo, 3), "n_frames": int(len(det)),
            "n_visible": n_vis, "n_tracks": int(tab.selected.sum()), "n_onsets": None if onsets is None else len(onsets),
            "n_hits": len(hits), "hits_version": HITS_VERSION, "hits_per_min": round(len(hits) / minutes, 2),
            "detector": "tracknet" if tracknet is not None else ("detections" if det_path is not None else "baseline"),
            "detector_note": note, "detector_hint": hint, "timings_s": timings, "elapsed_s": round(time.time() - t0, 2)}
    (out / DETECT_INFO_FILE).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    progress(f"[進行] 打球 {len(hits)} 本（1 分あたり {info['hits_per_min']}）")
    return info


SLOW_PEOPLE_FRAMES = 24    # 印のないスローモーションを確かめるために人を探すコマの数（合成で 24・48 と全コマは同じ割合。実動画 4K 1 本で 7〜12 秒）


def check_slow_with_people(det: pd.DataFrame, meta: Any, start_s: float | None = None, end_s: float | None = None,
                           progress: Callable[[str], None] = print) -> bool:
    """打った側を決めない解析で、印のないスローモーションを、1 コマ 1 点に絞った検出と、何コマかで探した人の枠の高さで確かめる（S29）。

    知らせたら ``meta.warnings`` に足して True。画面いっぱいの人で割っても遅いと言えないときは、人を探さない。
    画面の幅で割った速さだけで遅く見えるときも人を探し、人の大きさで決める（遠くから撮ったふつうの動画を知らせないため。S32）。
    人が見つからないときは、画面の幅だけで決める。
    """
    from smash_speed.slow_motion import is_slow, person_height_px

    width_only = slow_motion_warning(det, meta.width)
    if not width_only and not is_slow(det, meta.width, person_px=meta.height):
        return False
    people = sample_video_people(meta, start_s, end_s)
    h = person_height_px(people, meta.height) if people is not None else None
    w = width_only if h is None else slow_motion_warning(det, meta.width, person_px=h)
    return add_warning(w, meta.warnings, progress)


def sample_video_people(meta: Any, start_s: float | None = None, end_s: float | None = None,
                        n: int = SLOW_PEOPLE_FRAMES) -> pd.DataFrame | None:
    """動画から間を空けて ``n`` コマ取り、人の枠を探す（``players.detect_people`` の形）。

    人を探すモデルがこの PC にない・動かせないときは None（確かめるためだけに、モデルを落とすことはしない）。
    """
    import cv2

    from smash_speed.players import PersonDetector, PlayerOptions, detect_people, model_path
    from smash_speed.video_io import seek_read

    po = PlayerOptions()
    path = model_path(po.model)
    if not path.exists():
        return None
    ts = np.asarray(meta.timestamps, float)
    idx = np.flatnonzero((ts >= (start_s or 0.0)) & (ts <= (np.inf if end_s is None else end_s)))
    if len(idx) == 0:
        return None
    pick = np.unique(idx[np.linspace(0, len(idx) - 1, min(n, len(idx))).round().astype(int)])
    scale = min(1.0, po.process_width / meta.width)
    size = (int(round(meta.width * scale)), int(round(meta.height * scale)))
    try:
        detector = PersonDetector(path, po.min_score, po.nms_iou)
    except (ImportError, OSError, RuntimeError, ValueError):
        return None
    cap = cv2.VideoCapture(str(meta.path))

    def frames():
        for i in pick:
            img = seek_read(cap, meta, int(i))
            if img is not None:
                yield int(i), float(ts[i]), (cv2.resize(img, size, interpolation=cv2.INTER_AREA) if scale < 1.0 else img)

    try:
        return detect_people(frames(), detector, scale)
    except (cv2.error, OSError, RuntimeError, ValueError):
        return None
    finally:
        cap.release()


# =============================================================================
# 打った側（G3。画像の上の 2 人）
# =============================================================================
DRILL_PEOPLE_FILE = "people.csv"     # 検出したすべての人の枠（``players.detect_people`` の形。コートの位置はない）
SIDES_INFO_FILE = "drill_sides.json"


def detect_video_people(video: Path, out_dir: Path, cfg: dict[str, Any], stride: int = 3,
                        start_s: float | None = None, end_s: float | None = None, capture_fps: float | None = None,
                        progress: Callable[[str], None] = print) -> pd.DataFrame:
    """動画の ``stride`` コマごとに人を検出して ``<出力先>/people.csv`` に書く（コート合わせなし。``players.detect_people``）。"""
    from smash_speed.batch import stream_bgr
    from smash_speed.players import PersonDetector, PlayerOptions, _with_progress, detect_people, ensure_model

    po = PlayerOptions()
    meta = probe(video, capture_fps, cfg)
    detector = PersonDetector(ensure_model(po.model, progress=progress), po.min_score, po.nms_iou)
    scale = min(1.0, po.process_width / meta.width)
    ts = meta.timestamps
    lo = 0.0 if start_s is None else start_s
    hi = float(ts[-1]) if end_s is None else end_s
    n_total = max(1, int(np.sum((ts >= lo) & (ts <= hi))) // max(stride, 1))
    frames = ((i, t, img) for i, t, img in stream_bgr(meta, int(round(meta.width * scale)), cfg, start_s, end_s)
              if lo <= t <= hi and i % max(stride, 1) == 0)
    people = detect_people(_with_progress(frames, n_total, progress), detector, scale)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    people.to_csv(out / DRILL_PEOPLE_FILE, index=False, float_format="%.2f")
    return people


@dataclass
class SideOptions:
    """打った側（画像の上の 2 人）の決め方。"""

    min_score: float = 0.3          # 人の枠のスコアの下限
    min_height: float = 0.04        # 枠の高さの下限（画像の高さに対する割合。遠くの隣のコートの人・誤検出を落とす）
    n_groups: int = 5               # 枠の位置で分ける塊の数（この中から 2 人を組み立てる）
    reach_window_s: float = 0.1     # 打った時刻の前後、シャトルの点を見る幅 [s]
    box_window_s: float = 0.2       # 打った時刻に近い枠を探す幅 [s]
    reach_scale: float = 0.3        # 枠までの距離（枠の高さが単位）を票にする幅
    reach_at: float = 0.8           # 枠までの距離がこれより近ければ「打った」、遠ければ「打っていない」の票
    move_scale: float = 0.1         # 打った後のシャトルの動き（画像の幅が単位）を票にする幅
    p_alternate: float = 0.7        # 続いた打ち合いの中で、打つ人が交互になる確率（0.9 だと見落とし・見つけすぎの打球の前後で側がずれる。合成で 0.898 → 0.942）
    streak_gap_s: float = 3.0       # これより打球の間が空けば、別の続いた打ち合い（交互の決まりをそこで切る）
    min_hits: int = 3               # 人 2 とみなすのに要る、打った人らしさの回数の下限
    min_share: float = 0.2          # 人 2 の打った人らしさが、人 1 のこの割合に届かなければ、人 2 は画面の外とする
    min_together: float = 0.5       # 2 人が同じコマに写っている割合の下限（少ない方の人のコマに対して）
    edge_px: float = 4.0            # 画面の下の端に付いた枠（手前の人の足元が切れている）とみなす幅 [px]
    # 1 人しか写っていないとき、ふつうの見つけ方の検出（``length_px`` の列がある）は、確からしさがこれより低い点を外してから
    # 近さ・動きの票にする（S66。0 なら外さない）。写っている人の体・ラケットの上の弱い点が、打った瞬間のシャトルとして枠の中に入り、
    # 写っていない手前の人の打球が「奥の人」になっていた（IMG_5289 の間違い 61 本の多くが枠までの距離 0。1 人だけの票は 2 倍に数え、
    # 打ち消す相手の票もない）。練習の動画 4 本の正解のある 20 区間で、打った側の正しさ 0.823 → 0.881（IMG_5289 83 → 111 / 144 本）。
    # 2 人写る動画にも使うと 0.924 まで上がるが、新しい打ち合いの始めの側の間違いがたまたま区切りになっていた所（IMG_5286 253 秒・
    # IMG_5288 861 秒）が消え、``check_drill_segments_normal`` の打ち合いが 0.389 / 0.451 → 0.337 / 0.421 に下がるので使わない。
    # 下限は 0.8 → 0.899、0.85 → 0.905、0.9 → 0.924、0.95 → 0.910（いずれも全部の動画に使ったとき。0.95 は側が付く打球が減る）
    min_track_conf: float = 0.9


def _box_features(people: pd.DataFrame, width: int, height: int) -> np.ndarray:
    """枠の位置の特徴（横の中心・縦の中心・高さの対数。画像の大きさで割る）。手前の人は下の端で切れても、横の位置と上の辺で分かれる。"""
    u = (people.x0 + people.x1).to_numpy(float) / 2 / width
    top = people.y0.to_numpy(float) / height
    h = np.log(np.maximum((people.y1 - people.y0).to_numpy(float), 1.0) / height)
    return np.column_stack([u, top, 0.25 * h])


def _kmeans(x: np.ndarray, k: int, seed: int = 0, n_iter: int = 50) -> np.ndarray:
    """小さな k-means（k-means++ の初期値。決まった乱数で再現できる）。各点の塊の番号を返す。"""
    rng = np.random.default_rng(seed)
    k = max(1, min(k, len(x)))
    sub = x if len(x) <= 20000 else x[rng.choice(len(x), 20000, replace=False)]
    cent = [sub[rng.integers(len(sub))]]
    for _ in range(1, k):
        d = np.min(((sub[:, None, :] - np.array(cent)[None]) ** 2).sum(-1), axis=1)
        cent.append(sub[rng.choice(len(sub), p=d / d.sum())] if d.sum() > 0 else sub[rng.integers(len(sub))])
    c = np.array(cent)
    for _ in range(n_iter):
        lab = np.argmin(((sub[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
        new = np.array([sub[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return np.argmin(((x[:, None, :] - c[None]) ** 2).sum(-1), axis=1)


def _reach(p: np.ndarray, box: Any, hh: float) -> float:
    """シャトルの点 ``p``（(n, 2)）から枠までの、画像の上のいちばん近い距離（``hh`` が単位。枠の中なら 0）。"""
    du = np.maximum(0.0, np.maximum(box.x0 - p[:, 0], p[:, 0] - box.x1))
    dv = np.maximum(0.0, np.maximum(box.y0 - p[:, 1], p[:, 1] - box.y1))
    return float(np.min(np.hypot(du, dv))) / max(hh, 1.0)


def group_people(people: pd.DataFrame, hits: list[Hit], det: pd.DataFrame, width: int, height: int,
                 o: SideOptions | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """人の枠を画像の上で 2 人（``person`` 列 "h"・"o"。それ以外は ""）にまとめる。

    1. 枠の位置（``_box_features``）で ``n_groups`` の塊に分ける（1 人が動き回ると、いくつかの塊にまたがる）。
    2. 打った瞬間のシャトルに届く所（``reach_at``）にあった、いちばん近い枠の塊を数える（打った人らしさ）。
    3. 塊を「人 1・人 2・外す」に振り分ける組み合わせのうち、打った人らしさの合計から、同じ人の中で同じコマに 2 つの枠が出る割合
       （別の人をまとめた印）の罰と、打った人らしさのない塊を入れる小さな罰を引いたものが最も大きいものを選ぶ。
       球出しを待つ人・隣のコートの人・見ているだけの人は、打った瞬間にシャトルの近くにいないので外れる。
       人 2 は空でもよい（手前の人がほとんど画面の外にいるとき）。
    4. 1 コマに同じ人の枠が 2 つあれば、スコアの高い方を残す。
    5. 2 人とも写っていれば、枠の高さの中央値が大きい方（手前）を "h" にする。高さが同じくらい（比 1.3 未満）なら左の人を "h" にする。
       1 人しか写っていなければ、その人の枠がよく画面の端に付くなら手前（"h"）、付かなければ奥（"o"）とする。
    """
    o = o or SideOptions()
    p = people.copy()
    p["person"] = ""
    ok = (p.score >= o.min_score) & ((p.y1 - p.y0) >= o.min_height * height)
    info: dict[str, Any] = {"n_boxes": int(len(p)), "n_used": int(ok.sum())}
    if ok.sum() < 2:
        return p, {**info, "split": None}
    idx = np.flatnonzero(ok.to_numpy())
    lab = np.full(len(p), -1)
    lab[idx] = _kmeans(_box_features(p.iloc[idx], width, height), o.n_groups)
    k = int(lab.max()) + 1
    t, uv = det.timestamp.to_numpy(float), det[["x_px", "y_px"]].to_numpy(float)
    vis = (det.visible > 0).to_numpy() & np.isfinite(uv).all(1)
    t, uv = t[vis], uv[vis]
    pt = p.t.to_numpy(float)
    near_count = np.zeros(k)
    for h in hits:
        tc = h.t if h.t_track is None else h.t_track
        m = np.abs(t - tc) <= o.reach_window_s
        if not m.any():
            continue
        cand = np.flatnonzero((np.abs(pt - tc) <= o.box_window_s) & (lab >= 0))
        if not len(cand):
            continue
        d = np.array([_reach(uv[m], p.iloc[j], float(p.y1.iat[j] - p.y0.iat[j])) for j in cand])
        if d.min() <= o.reach_at:   # 届く所に誰もいなければ（打った人が画面の外）、どの塊にも数えない
            near_count[lab[cand[int(np.argmin(d))]]] += 1
    # 同じコマに出る塊の組（同じ人なら 1 コマに 1 つ）。割合は、少ない方の塊のコマの数で割る
    # （手前の人はよく画面の外に出て枠の出るコマが少ないので、全体のコマの数で割ると、別の人とまとめても罰が小さくなる）
    fr = p.frame.to_numpy()
    co = np.zeros((k, k))
    sub = pd.DataFrame({"f": fr[idx], "g": lab[idx]}).drop_duplicates()
    for _, g in sub.groupby("f"):
        gs = g.g.to_numpy()
        if len(gs) > 1:
            co[np.ix_(gs, gs)] += 1
    nf = np.array([sub.f[sub.g == j].nunique() for j in range(k)], float)
    total = max(near_count.sum(), 1.0)
    frames_by = [set(sub.f[sub.g == j]) for j in range(k)]

    def frames_of(mask: np.ndarray) -> set:
        return set().union(*(frames_by[j] for j in np.flatnonzero(mask)))

    best, best_score = None, -np.inf
    for assign in np.ndindex(*([3] * k)):
        a = np.array(assign)
        if not (a == 1).any() or ((a == 2).any() and not (a == 1).any()):
            continue
        if not (a == 2).any() and (a == 0).all():
            continue
        c1, c2 = near_count[a == 1].sum(), near_count[a == 2].sum()
        # 1 対 1 の練習では 2 人がほぼ同じだけ打つ。打った人らしさが相手の 2 割に届かない人 2 は、たまたまシャトルの近くにいた人
        if (a == 2).any():
            if min(c1, c2) < max(o.min_hits, o.min_share * max(c1, c2)):
                continue
            # 別の 2 人なら、少ない方の人が写っているコマの多くで、もう 1 人も写っている（同じ人を 2 つに分けると、同じコマに出ない）
            both = frames_of(a == 1) & frames_of(a == 2)
            if len(both) < o.min_together * min(len(frames_of(a == 1)), len(frames_of(a == 2))):
                continue
        score = c1 + c2 - 0.05 * total * float(np.sum((a > 0) & (near_count == 0)))
        for g in (1, 2):
            gi = np.flatnonzero(a == g)
            rate = sum(co[x, y] / max(min(nf[x], nf[y]), 1.0) for x in gi for y in gi if x < y)
            score -= rate * total
        if score > best_score + 1e-9:
            best, best_score = a, score
    if best is None or near_count[best > 0].sum() == 0:
        return p, {**info, "split": None}
    person = np.where(lab >= 0, best[np.maximum(lab, 0)], 0)
    p["_g"] = person
    keep = p[p._g > 0].sort_values("score", ascending=False).drop_duplicates(["frame", "_g"]).index
    p.loc[keep, "person"] = p.loc[keep, "_g"].map({1: "a", 2: "b"})
    present = [q for q in ("a", "b") if (p.person == q).any()]
    hgt = {q: float(np.median((p.y1 - p.y0)[p.person == q])) for q in present}
    cx = {q: float(np.median(((p.x0 + p.x1) / 2)[p.person == q])) for q in present}
    if len(present) == 2:
        ratio = max(hgt.values()) / max(min(hgt.values()), 1.0)
        if ratio >= 1.3:
            first, split = max(hgt, key=hgt.get), "near_far"
        else:
            first, split = min(cx, key=cx.get), "left_right"
        other = "b" if first == "a" else "a"
        mapping = {first: "h", other: "o"}
    else:
        q = present[0]
        g = p[p.person == q]
        ep = o.edge_px
        edge = float(((g.x0 <= ep) | (g.x1 >= width - ep) | (g.y1 >= height - ep)).mean())
        ratio = None
        split = "one_near" if edge >= 0.3 else "one_far"
        mapping = {q: "h" if split == "one_near" else "o"}
    p["person"] = p.person.map(mapping).fillna("")
    info.update({"split": split, "height_ratio": None if ratio is None else round(ratio, 3), "groups": int(k),
                 "near_counts": near_count.astype(int).tolist(), "assign": best.tolist(),
                 "median_height_px": {mapping[q]: round(v, 1) for q, v in hgt.items()},
                 "median_x_px": {mapping[q]: round(v, 1) for q, v in cx.items()}})
    return p.drop(columns=["_g"]), info


def side_evidence(hits: list[Hit], det: pd.DataFrame, people: pd.DataFrame, width: int, height: int,
                  o: SideOptions | None = None) -> pd.DataFrame:
    """打球ごとの「h の人が打った」票（+）・「o の人が打った」票（−）。``group_people`` の後の ``people``（``person`` 列）を使う。

    - 近さ（``reach``）：打った時刻の前後のシャトルの点から、それぞれの人の枠までの距離（``reach_at`` より近いか）。片方の人しか
      写っていなくても票になる。距離の単位はその人の枠の高さで、
      画面の下の端で切れた手前の人の枠は、その人のふだんの高さを使う（切れた枠の高さで割ると、遠くに出る）。
    - 動き（``move``）：打った後のシャトルが、打った人から相手の人の向きへ動いたか（打球から次の打球まで）。
    列は ``reach_h, reach_o, reach_vote, move_vote, vote``。
    """
    o = o or SideOptions()
    t, uv = det.timestamp.to_numpy(float), det[["x_px", "y_px"]].to_numpy(float)
    vis = (det.visible > 0).to_numpy() & np.isfinite(uv).all(1)
    t, uv = t[vis], uv[vis]
    groups = {q: g.sort_values("t") for q, g in people[people.person.isin(["h", "o"])].groupby("person")}
    typical = {}
    for q, g in groups.items():
        free = g[g.y1 < height - o.edge_px]
        typical[q] = float(np.median((free if len(free) >= 10 else g).eval("y1 - y0")))
    center = {q: np.array([float(np.median((g.x0 + g.x1) / 2)), float(np.median((g.y0 + g.y1) / 2))])
              for q, g in groups.items()}
    rows = []
    for i, h in enumerate(hits):
        tc = h.t if h.t_track is None else h.t_track
        boxes = {}
        for q, g in groups.items():
            gt = g.t.to_numpy(float)
            j = int(np.argmin(np.abs(gt - tc))) if len(gt) else -1
            if j >= 0 and abs(gt[j] - tc) <= o.box_window_s:
                boxes[q] = g.iloc[j]
        r: dict[str, float] = {}
        m = np.abs(t - tc) <= o.reach_window_s
        if m.any():
            for q, b in boxes.items():
                hh = float(b.y1 - b.y0)
                if b.y1 >= height - o.edge_px:
                    hh = max(hh, typical[q])
                r[q] = _reach(uv[m], b, hh)
        # 片方の人しか写っていなくても（手前の人はよく画面の外に出る）、その人がシャトルに届く・届かないで票にする
        near = {q: -float(np.tanh((d - o.reach_at) / o.reach_scale)) for q, d in r.items()}
        reach_vote = 0.5 * (near.get("h", 0.0) - near.get("o", 0.0)) * (2.0 if len(near) == 1 else 1.0)
        # 打った後のシャトルが、それぞれの人から離れていくか（離れていく方が打った。写っていない人は、ふだんの位置も分からないので使わない）
        move_vote = 0.0
        t_next = hits[i + 1].t if i + 1 < len(hits) else tc + 1.5
        mm = (t > tc + 0.01) & (t < t_next - 0.01)
        if mm.sum() >= 2 and groups:
            a0, a1 = uv[mm][0], uv[mm][-1]
            away = {}
            for q in groups:
                b = boxes.get(q)
                c = np.array([(b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2]) if b is not None else center[q]
                away[q] = float(np.tanh((np.linalg.norm(a1 - c) - np.linalg.norm(a0 - c)) / (o.move_scale * width)))
            move_vote = 0.5 * (away.get("h", 0.0) - away.get("o", 0.0)) * (2.0 if len(away) == 1 else 1.0)
        rows.append({"reach_h": r.get("h", np.nan), "reach_o": r.get("o", np.nan), "reach_vote": reach_vote,
                     "move_vote": move_vote, "vote": float(np.clip(reach_vote + move_vote, -1.0, 1.0))})
    return pd.DataFrame(rows, columns=["reach_h", "reach_o", "reach_vote", "move_vote", "vote"])


def assign_drill_sides(hits: list[Hit], det: pd.DataFrame, people: pd.DataFrame, width: int, height: int,
                       o: SideOptions | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """打球の打った側（"h"・"o"）を、画像の上の 2 人（``group_people``）と票（``side_evidence``）と、
    続いた打ち合いの中では交互に打つ決まり（``hits._most_likely_sides`` のビタビ）で決め、``Hit.side`` に入れる。

    Returns: 人の枠（``person`` 列つき）、打球ごとの票、まとめ（2 人の分け方・票の一致など）。
    """
    from smash_speed.hits import _most_likely_sides

    o = o or SideOptions()
    grouped, info = group_people(people, hits, det, width, height, o)
    if info.get("split") is None:
        for h in hits:
            h.side = ""
        return grouped, pd.DataFrame(), {**info, "n_hits": len(hits), "n_sided": 0}
    if info["split"] in ("one_near", "one_far"):
        det = drop_weak_tracks(det, o.min_track_conf)
    ev = side_evidence(hits, det, grouped, width, height, o)
    votes = ev.vote.tolist()
    start = 0
    for i in range(1, len(hits) + 1):
        if i < len(hits) and hits[i].t - hits[i - 1].t <= o.streak_gap_s:
            continue
        for k, side in zip(range(start, i), _most_likely_sides(votes[start:i], o.p_alternate)):
            hits[k].side = side
        start = i
    sides = [h.side for h in hits]
    pairs = [(a, b) for a, b, ha, hb in zip(sides[:-1], sides[1:], hits[:-1], hits[1:])
             if a and b and hb.t - ha.t <= o.streak_gap_s]
    both = (ev.reach_vote != 0) & (ev.move_vote != 0)
    info.update({
        "n_hits": len(hits), "n_sided": int(sum(bool(s) for s in sides)),
        "by_side": {s: int(sides.count(s)) for s in ("h", "o")},
        "alternate_rate": round(float(np.mean([a != b for a, b in pairs])), 4) if pairs else None,
        "with_reach": round(float((ev.reach_vote != 0).mean()), 4) if len(ev) else 0.0,
        "with_move": round(float((ev.move_vote != 0).mean()), 4) if len(ev) else 0.0,
        # 近さと動きの票の向きが合う割合（正解がないときの確かさの目安）
        "reach_move_agree": round(float((np.sign(ev.reach_vote[both]) == np.sign(ev.move_vote[both])).mean()), 4)
        if both.any() else None,
        "vote_agrees_with_side": round(float(np.mean([(v > 0) == (s == "h") for v, s in zip(votes, sides)
                                                      if v != 0 and s])), 4) if any(votes) else None,
    })
    return grouped, ev, info


def sides_for_dir(out_dir: Path, o: SideOptions | None = None, progress: Callable[[str], None] = print
                  ) -> dict[str, Any]:
    """``drill.detect`` の出力先（``detections.csv``・``hits.csv``・``people.csv``）から打った側を決め、
    ``hits.csv`` の ``side`` に書き戻し、``drill_sides.json`` にまとめを書く。"""
    out = Path(out_dir)
    det = pd.read_csv(out / DETECTIONS_FILE)
    hits = [Hit(**{k: (None if pd.isna(v) else v) for k, v in r.items() if k in Hit.__dataclass_fields__})
            for r in pd.read_csv(out / HITS_FILE).to_dict("records")]
    for h in hits:
        h.side = h.side or ""
    people = pd.read_csv(out / DRILL_PEOPLE_FILE)
    info = json.loads((out / DETECT_INFO_FILE).read_text(encoding="utf-8")) if (out / DETECT_INFO_FILE).exists() else {}
    size = info.get("frame_size") or _frame_size(info.get("video"))
    _, ev, s_info = assign_drill_sides(hits, det, people, int(size[0]), int(size[1]), o)
    hits_table(hits).to_csv(out / HITS_FILE, index=False)
    s_info["frame_size"] = list(size)
    (out / SIDES_INFO_FILE).write_text(json.dumps(s_info, ensure_ascii=False, indent=2), encoding="utf-8")
    # 印のないスローモーションを、人の枠の高さで割った速さでも確かめる（S26。カメラが近いと、画面の幅で割った速さだけでは分からない）
    heights = [float(h) for h in (s_info.get("median_height_px") or {}).values() if h]
    if not heights:
        # 打った側を決められなかったときも、分けていない人の枠で確かめる（S29）
        from smash_speed.slow_motion import person_height_px

        h = person_height_px(people, int(size[1]))
        heights = [h] if h else []
    if info:
        # 人が見つからなかったときは、画面の幅だけで決める（S32。検出のときには画面の幅だけでは知らせない）
        w = slow_motion_warning(det, int(size[0]), person_px=float(np.mean(heights)) if heights else None)
        if add_warning(w, info.setdefault("video_warnings", []), progress):
            (out / DETECT_INFO_FILE).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    progress(f"[進行] 打った側 {s_info['n_sided']} / {s_info['n_hits']} 本（分け方 {s_info.get('split')}、"
             f"交互 {s_info.get('alternate_rate')}）")
    return s_info


def _frame_size(video: str | None) -> tuple[int, int]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if w <= 0 or h <= 0:
        raise AnalysisError("動画の大きさが分かりませんでした。", [f"動画の場所を確かめてください：{video}"])
    return w, h


# =============================================================================
# 続いた打ち合いの区切り（G4）
# =============================================================================
SEGMENTS_FILE = "drill_segments.csv"
SEGMENT_COLUMNS = ["segment", "t_start", "t_end", "n_hits", "n_h", "n_o", "end", "reason", "maybe_miss"]
# とぎれ方（画像の上だけで分かる所）
END_IN_VIEW = "落ちた（画面の中）"    # 最後の打球の後、シャトルが画面の中で止まった・見えなくなった
END_OUT_OF_VIEW = "画面の外へ"        # 最後の打球の後、シャトルが画面の端から出ていった
END_UNKNOWN = ""                      # 最後の打球の後、シャトルが見えていない


@dataclass
class SegmentOptions:
    """続いた打ち合いの区切り方（``split_streaks``）。時間は秒。"""

    hard_gap_s: float = 6.0         # 打球の間がこれより空けば、シャトルが見えていても区切る
    max_gap_s: float = 2.2          # これより空き、その間シャトルがあまり見えていなければ（``flying_frac`` 未満）区切る
    flying_frac: float = 0.4
    blank_s: float = 1.5            # 打球の間で、シャトルが続けてこれより長く見えなければ区切る（落ちて拾い、球を出し直した）
    same_side_gap_s: float = 1.2    # 同じ人が続けて打ったと出て、間がこれより長ければ区切る（落ちた球を出し直した）
    # 練習ごとのテンポに合わせる：打球の間（``hard_gap_s`` 未満）の 75% 点を ``tempo`` として、``max_gap_s``・``blank_s``・
    # ``same_side_gap_s`` を、それぞれ ``tempo`` のこの倍より短くしない（クリアは 1 本の間が 2 秒ほどあり、高く上がって画面の外に出る）。
    # 合成（G1）の 4 種類 × 3 場面で選んだ（正解の打球の時刻で区切りの再現率・適合率 1.000。JOURNAL 2026-11-29）
    gap_factor: float = 2.2
    blank_factor: float = 1.3
    blank_gap_factor: float = 2.0  # 見えない間で区切るのは、打球の間も ``tempo`` のこの倍より長いときだけ（相手が画面の外で打つ間は見えない）
    same_side_factor: float = 1.0
    # 「同じ人が続けて打った」は、間の相手の打球を 1 本見落としただけのことが多い（合成のこの理由の余分な区切り 58 か所のうち 46 か所）。間が ``tempo`` の
    # この倍より短く、シャトルが床の近く（``floor`` の高さより画像の高さのこの割合だけ上）まで落ちていなければ、区切らずに見落としとみなす
    same_miss_factor: float = 2.5   # 0 なら、いつも区切る
    same_low_margin: float = 0.1
    # 逆に、同じ人が続けて打ったと出て、その間にシャトルが ``floor`` の高さより画像の高さのこの割合だけ下まで落ちていれば、間が短くても区切る
    # （ネットに掛けた球・落ちた球を拾ってすぐ出し直した。練習の動画 4 本で、正解で同じ打ち合いの所には当たらない。S56。None なら使わない）
    same_floor_margin: float | None = 0.0
    same_floor_min_hits: int = 2    # ただし、前と後の打ち合いがどちらもこの本数以上続くときだけ（とぎれの間の拾う音どうしを細かく区切らない）
    # 球を拾った音・打ち損ねの後の球出し（S51）：同じ人が続けて打ったと出て、間が ``tempo`` の ``serve_gap_factor`` 倍以下と短くても、
    # 後の打球音が前のこの倍以上強く、動画の中の打球音の中央値の ``serve_audio`` 倍以上なら、後の打球を新しい球出しとして区切る
    # （練習の動画 4 本の同じ側が続いた 18 か所のうち、これに当たる 5 か所はどれも前が拾った音などの偽の打球か、本当のとぎれ。0 なら使わない）
    serve_louder: float = 2.5
    serve_audio: float = 1.5
    serve_gap_factor: float = 1.2
    serve_span: float = 0.15        # ただし 2 本の間にシャトルが打ち合いのように大きく飛んで写っていれば（横 + 縦。画像の幅が単位）区切らない
    edge_frac: float = 0.03         # 画面の端とみなす幅（画像の幅・高さに対する割合）
    # シャトルが床の近くまで落ちた所で区切る：打球の間の中でいちばん下に写った高さが、短い間（``tempo`` 以下。ほぼ打ち合いの中）の
    # この割合の位置より下で、間が ``tempo`` の ``floor_gap_factor`` 倍より長いとき（0 なら使わない）
    floor_gap_factor: float = 1.4
    floor_quantile: float = 0.95
    # 区切った後、打球音だけで見つけた 1 本だけの打ち合いで、音が動画の中の打球音の中央値のこの倍より弱いものは消す（拾う音・隣のコートの音。
    # 練習の動画 4 本の正解の 1 本だけの打ち合いは、どれも軌道の向きの変化もある球出し・ネット。S59。0 なら消さない）
    lone_audio: float = 1.0
    # 打ち合いの端の「シャトルが動いていない打球」を外す（拾う所・隣のコートの音）：打球音だけで見つけた打球で、前も後も
    # ``silent_window_s`` の間にシャトルの写る広がり（横 + 縦。画像の幅が単位）が ``silent_span`` に満たないもの（0 なら使わない）。
    # 打つ人が画面の外にいる本当の打球が端で外れることもある（合成の区切りは少し下がる。JOURNAL 2026-11-29 G4b）
    silent_span: float = 0.05
    silent_window_s: float = 0.5
    # ただし、打ち合いの中の隣の打球と打った側が違い、間が ``tempo`` のこの倍以内なら、画面の外で打った球として残す（N21。0 なら残さない）
    silent_keep_factor: float = 1.5
    # 見落としらしい区切りの印（G5。区切り方は変えない）：同じ人が続けて打ったと出て区切った間（``same_side``。間の相手の打球を 1 本
    # 見落とすとこうなる）が ``tempo`` の ``join_max_factor`` 倍以下（ちょうど 1 本分なら約 2 倍）で、その間シャトルが
    # ``join_frac`` 以上の割合で見えているか、続けて見えなかった時間が ``tempo`` の ``join_blank_factor`` 倍以下で、いちばん下の
    # シャトルが ``floor`` の高さより画像の高さの ``join_low_margin`` 以上は下に落ちていなければ、間の打球を見落としただけかもしれない
    # として ``maybe_miss`` に印を付ける。まとめ（``summarize``）は、印の付いた区切りをつないで続いた本数を数える。
    # 実動画の練習はとぎれた後すぐ次の球を出す（間が短く、シャトルも見えている）ので、区切りそのものには使わない（JOURNAL 2026-12-23）。
    # ほかの理由の区切り・もっと長い間は、練習の動画 4 本で見た 14 か所が全部本当のとぎれだったので、印を付けない（N9）
    join_max_factor: float = 2.1
    join_frac: float = 0.3
    join_blank_factor: float = 1.0
    join_low_margin: float = 0.05


def _longest_blank(vis_t: np.ndarray, t0: float, t1: float) -> float:
    """``t0``〜``t1`` の間で、シャトルが続けて見えなかったいちばん長い時間 [s]。"""
    v = vis_t[(vis_t > t0) & (vis_t < t1)]
    edges = np.concatenate([[t0], v, [t1]])
    return float(np.max(np.diff(edges)))


def _lowest_between(vis_t: np.ndarray, vis_y: np.ndarray, t0: float, t1: float, pad_s: float = 0.05) -> float | None:
    """``t0``〜``t1`` の打球の間で、シャトルが画像のいちばん下に写った y [px]（打った瞬間の前後 ``pad_s`` は除く。見えなければ None）。"""
    i, j = np.searchsorted(vis_t, [t0 + pad_s, t1 - pad_s])
    return float(vis_y[i:j].max()) if j > i else None


def _span_between(vis_t: np.ndarray, vis_uv: np.ndarray, t0: float, t1: float, pad_s: float = 0.05) -> float:
    """``t0``〜``t1`` の間（前後 ``pad_s`` は除く）にシャトルの写った広がり（横 + 縦）[px]。写っていなければ 0。"""
    i, j = np.searchsorted(vis_t, [t0 + pad_s, t1 - pad_s])
    return float(np.sum(np.ptp(vis_uv[i:j], axis=0))) if j - i >= 2 else 0.0


def _silent_sound(h: Hit, vis_t: np.ndarray, vis_uv: np.ndarray, width: int, o: SegmentOptions) -> bool:
    """打球音だけで見つけた打球で、前にも後にもシャトルが動いて写っていないか。``vis_t``・``vis_uv`` はシャトルの見えた時刻と位置。"""
    if h.method != "audio":
        return False
    t = h.t if h.t_track is None else h.t_track
    for a, b in ((t - o.silent_window_s, t - 0.05), (t + 0.05, t + o.silent_window_s)):
        i, j = np.searchsorted(vis_t, [a, b])
        if j - i >= 2 and float(np.sum(np.ptp(vis_uv[i:j], axis=0))) >= o.silent_span * width:
            return False
    return True


def end_kind(last_t: float, next_t: float, det: pd.DataFrame, width: int, height: int,
             o: SegmentOptions | None = None) -> str:
    """続いた打ち合いの最後の打球（``last_t``）の後のシャトルの見え方から、とぎれ方を画像の上だけで決める。"""
    o = o or SegmentOptions()
    d = det[(det.visible > 0) & (det.timestamp > last_t + 0.02) & (det.timestamp < min(next_t, last_t + 3.0))]
    d = d.dropna(subset=["x_px", "y_px"])
    if len(d) < 2:
        return END_UNKNOWN
    x, y = float(d.x_px.iloc[-1]), float(d.y_px.iloc[-1])
    mx, my = o.edge_frac * width, o.edge_frac * height
    return END_OUT_OF_VIEW if (x < mx or x > width - mx or y < my) else END_IN_VIEW


def split_streaks(hits: list[Hit], det: pd.DataFrame | None, width: int, height: int,
                  o: SegmentOptions | None = None) -> pd.DataFrame:
    """打球の並びを「続いた打ち合い」（球出し〜とぎれ）に区切る（``rallies.judge_gap`` の考え方を、コート合わせなしで）。

    となり合う 2 本の打球の間で、次のどれかなら区切る：
    - 間が ``hard_gap_s`` より長い（``gap``）
    - 間が ``max_gap_s`` より長く、その間シャトルがあまり見えていない（``gap``）
    - 間がふだんより長く、その間シャトルが ``blank_s`` より長く続けて見えない（``blank``。落ちて拾い、球を出し直した）
    - 同じ人が続けて打ったと出て（G3 の打った側）、間が ``same_side_gap_s`` より長い（``same_side``。ただし間がふだんの 2 つ分ほどで、
      シャトルが高いままなら、相手の打球の見落としとみて区切らない。逆に床の高さまで落ちていれば、間が短くても区切る。
      ``SegmentOptions.same_floor_margin``）
    - 間がふだんより長く、その間シャトルがふだんより低い所（床の近く）まで落ちた（``floor``）
    試合のラリーと違い、とぎれた後すぐ次が始まるので、「床に着いたか」（当てはめた軌道）は使えない。
    区切った後、打ち合いの端にある「シャトルが動いていない打球音」（``_silent_sound``）は打ち合いに入れない（それだけの打ち合いは消える）。
    ただし、隣の打球と打った側が違い、間もふだんどおりなら、画面の外で打った球として残す（``SegmentOptions.silent_keep_factor``）。
    打球音だけで見つけた弱い 1 本だけの打ち合いも消す（``SegmentOptions.lone_audio``）。

    Returns: ``SEGMENT_COLUMNS`` の表（``reason`` は区切った理由：次の打ち合いとの間の判定。最後の行は ""。``maybe_miss`` は
    その区切りが打球の見落としだけかもしれない印。``SegmentOptions.join_max_factor``）。
    """
    from smash_speed.rallies import _frame_dt, _visible_times, visible_fraction

    o = o or SegmentOptions()
    if not hits:
        return pd.DataFrame(columns=SEGMENT_COLUMNS)
    if det is not None:
        det = drop_weak_tracks(det)     # 打球を探したのと同じ点で見る（手で持つ・拾う球の弱い点を「飛んでいる」としない。S68）
    vis_t, dt = _visible_times(det), _frame_dt(det)
    hs = sorted(hits, key=lambda h: h.t)
    gaps = np.diff([h.t for h in hs])
    gaps = gaps[gaps < o.hard_gap_s]
    tempo = float(np.percentile(gaps, 75)) if len(gaps) >= 5 else 0.0
    max_gap = max(o.max_gap_s, o.gap_factor * tempo)
    blank = max(o.blank_s, o.blank_factor * tempo)
    same_gap = max(o.same_side_gap_s, o.same_side_factor * tempo)
    sounds = [h.audio_strength for h in hs if h.audio_strength > 0]
    loud_med = float(np.median(sounds)) if sounds else np.inf
    lows: list[float | None] = [None] * (len(hs) - 1)
    floor_y = np.inf
    if det is not None:
        v = det[det.visible > 0].dropna(subset=["x_px", "y_px"]).sort_values("timestamp")
        t_v, uv_v = v.timestamp.to_numpy(float), v[["x_px", "y_px"]].to_numpy(float)
    if det is not None and tempo > 0 and o.floor_gap_factor > 0:
        y_v = uv_v[:, 1]
        lows = [_lowest_between(t_v, y_v, a.t, b.t) for a, b in zip(hs[:-1], hs[1:])]
        short = [y for y, a, b in zip(lows, hs[:-1], hs[1:]) if y is not None and b.t - a.t <= tempo]
        if len(short) >= 5:
            floor_y = float(np.quantile(short, o.floor_quantile))
    groups: list[list[Hit]] = [[hs[0]]]
    reasons: list[str] = []
    joins: list[bool] = []

    def _maybe_miss(a: Hit, b: Hit, low: float | None) -> bool:
        gap = b.t - a.t
        if not (o.join_max_factor > 0 and tempo > 0 and gap <= min(o.hard_gap_s, o.join_max_factor * tempo)
                and det is not None and len(vis_t)):
            return False
        if low is None or not np.isfinite(floor_y) or low > floor_y + o.join_low_margin * height:
            return False
        frac = visible_fraction(vis_t, dt, a.t, b.t)
        return bool((frac is not None and frac >= o.join_frac) or _longest_blank(vis_t, a.t, b.t) <= o.join_blank_factor * tempo)

    def _reason(a: Hit, b: Hit, low: float | None) -> str:
        gap = b.t - a.t
        reason = ""
        if gap > o.hard_gap_s:
            reason = "gap"
        elif det is not None and len(vis_t):
            frac = visible_fraction(vis_t, dt, a.t, b.t)
            if gap > max_gap and (frac is None or frac < o.flying_frac):
                reason = "gap"
            elif gap > o.blank_gap_factor * tempo and _longest_blank(vis_t, a.t, b.t) > blank:
                reason = "blank"
        elif gap > max_gap:
            reason = "gap"
        missed = (gap < o.same_miss_factor * tempo and low is not None and np.isfinite(floor_y)
                  and low < floor_y - o.same_low_margin * height)
        if not reason and a.side and a.side == b.side and gap > same_gap and not missed:
            reason = "same_side"
        if (not reason and a.side and a.side == b.side and o.serve_louder > 0 and gap <= o.serve_gap_factor * tempo
                and a.audio_strength > 0 and b.audio_strength >= o.serve_louder * a.audio_strength
                and b.audio_strength >= o.serve_audio * loud_med and det is not None
                and _span_between(t_v, uv_v, a.t, b.t) < o.serve_span * width):
            reason = "serve"
        if not reason and low is not None and low > floor_y and gap > o.floor_gap_factor * tempo:
            reason = "floor"
        return reason

    pair_reasons = [_reason(a, b, low) for a, b, low in zip(hs[:-1], hs[1:], lows)]
    if o.same_floor_margin is not None and np.isfinite(floor_y):
        # 同じ人が続けて打ち、間にシャトルが床の高さまで落ちた所は、前と後がどちらも ``same_floor_min_hits`` 本以上続く打ち合いなら区切る
        cut = [i for i, r in enumerate(pair_reasons) if r] + [len(hs) - 1]
        for i, (a, b, low) in enumerate(zip(hs[:-1], hs[1:], lows)):
            if pair_reasons[i] or not (a.side and a.side == b.side and low is not None
                                       and low > floor_y + o.same_floor_margin * height):
                continue
            k = int(np.searchsorted(cut, i))
            before = i + 1 - (cut[k - 1] + 1 if k > 0 else 0)
            after = cut[k] - i
            if before >= o.same_floor_min_hits and after >= o.same_floor_min_hits:
                pair_reasons[i] = "same_side"
    for a, b, low, reason in zip(hs[:-1], hs[1:], lows, pair_reasons):
        if reason == "serve":
            groups[-1].pop()        # 球出しの直前の弱い音は、拾った音などで打ち合いの打球ではない
            if len(groups[-1]) == 1:
                groups[-1].pop()    # その前の 1 本だけも、球出しの前の拾う動き（正解の 1 本だけの打ち合いは、後が長く空く）
        if reason:
            reasons.append(reason)
            joins.append(reason == "same_side" and _maybe_miss(a, b, low))
            groups.append([b])
        else:
            groups[-1].append(b)
    reasons.append("")
    joins.append(False)
    if det is not None and len(t_v) and o.silent_span > 0:
        def _in_rally(h: Hit, near: list[Hit]) -> bool:
            return any(h.side and n.side and h.side != n.side and abs(n.t - h.t) <= o.silent_keep_factor * tempo for n in near)

        for g in groups:
            while g and not _in_rally(g[0], g[1:2]) and _silent_sound(g[0], t_v, uv_v, width, o):
                del g[0]
            while g and not _in_rally(g[-1], g[-2:-1]) and _silent_sound(g[-1], t_v, uv_v, width, o):
                del g[-1]
    if o.lone_audio > 0:
        for g in groups:
            if len(g) == 1 and g[0].method == "audio" and g[0].audio_strength < o.lone_audio * loud_med:
                del g[0]
    if not all(groups):
        reasons = [r for g, r in zip(groups, reasons) if g]
        joins = [j for g, j in zip(groups, joins) if g]
        groups = [g for g in groups if g]
        if reasons:
            reasons[-1] = ""
            joins[-1] = False
        # 端の打球を外して間が長くなった所は、1 本の見落としではない
        joins = [j and b[0].t - a[-1].t <= o.join_max_factor * tempo for j, a, b in zip(joins, groups, groups[1:])] + joins[-1:]
    rows = []
    for k, (g, r, j) in enumerate(zip(groups, reasons, joins)):
        sides = [h.side for h in g]
        nxt = groups[k + 1][0].t if k + 1 < len(groups) else np.inf
        end = end_kind(g[-1].t, nxt, det, width, height, o) if det is not None else END_UNKNOWN
        rows.append((k, round(g[0].t, 3), round(g[-1].t, 3), len(g), sides.count("h"), sides.count("o"), end, r, j))
    return pd.DataFrame(rows, columns=SEGMENT_COLUMNS)


def match_segments(pred: pd.DataFrame, truth: pd.DataFrame, tol_s: float = 1.0) -> dict[str, Any]:
    """区切りの正しさ。始まりと終わりがどちらも ``tol_s`` 以内の打ち合いを 1 対 1 に組んで数える
    （``truth`` は列 ``t_start, t_end``。1 本だけの打ち合いも含む）。"""
    used: set[int] = set()
    tp = 0
    for _, p in pred.iterrows():
        cand = [(abs(p.t_start - t.t_start) + abs(p.t_end - t.t_end), j) for j, t in truth.iterrows()
                if j not in used and abs(p.t_start - t.t_start) <= tol_s and abs(p.t_end - t.t_end) <= tol_s]
        if cand:
            used.add(min(cand)[1])
            tp += 1
    return {"tp": tp, "fp": len(pred) - tp, "fn": len(truth) - tp,
            "recall": tp / len(truth) if len(truth) else 1.0, "precision": tp / len(pred) if len(pred) else 1.0}


def match_breaks(pred: pd.DataFrame, truth: pd.DataFrame) -> dict[str, Any]:
    """とぎれの位置の正しさ。となり合う打ち合いの間（前の終わり〜次の始まり）を「とぎれ」とし、見つけたとぎれと正解のとぎれが
    時間で重なれば組む。打ち合いの最初・最後の打球の見落とし（始まり・終わりの時刻のずれ）に左右されない。"""
    def gaps(df: pd.DataFrame) -> list[tuple[float, float]]:
        d = df.sort_values("t_start")
        return list(zip(d.t_end.to_numpy(float)[:-1], d.t_start.to_numpy(float)[1:]))

    gp, gt = gaps(pred), gaps(truth)
    used: set[int] = set()
    tp = 0
    for a, b in gp:
        for j, (c, d) in enumerate(gt):
            if j not in used and a < d and c < b:
                used.add(j)
                tp += 1
                break
    return {"tp": tp, "fp": len(gp) - tp, "fn": len(gt) - tp,
            "recall": tp / len(gt) if gt else 1.0, "precision": tp / len(gp) if gp else 1.0}


def truth_streaks(truth: pd.DataFrame, window: list[float]) -> pd.DataFrame:
    """打球の正解（列 ``t_s, rally``）の、区間 ``window`` の中の打ち合い（``match_segments`` の形）。つなぎ（``rally`` が空）は入れない。"""
    tr = truth[(truth.t_s >= window[0]) & (truth.t_s <= window[1]) & truth.rally.notna()]
    g = tr.groupby("rally").t_s
    return pd.DataFrame({"t_start": g.min(), "t_end": g.max(), "n_hits": g.size()}).reset_index(drop=True)


def clip_streaks(hits: list[Hit], segments: pd.DataFrame, truth: pd.DataFrame, window: list[float],
                 tol_s: float = 0.3) -> pd.DataFrame:
    """見つけた打球の打ち合い ``segments`` を、正解の区間の中の打球だけに切り詰める。打球の比べ方と同じく、正解の「つなぎ」に当たる打球は
    数えない（それだけの打ち合いは消える）。区間の端は ``tol_s`` だけはみ出してよい。"""
    notes = truth.note.fillna("").astype(str)
    skip = truth[notes.str.startswith(IGNORE_NOTE)].t_s.to_numpy(float)
    main = truth[~notes.str.startswith(IGNORE_NOTE)].t_s.to_numpy(float)

    def counted(t: float) -> bool:
        if not window[0] - tol_s <= t <= window[1] + tol_s:
            return False
        near_skip = len(skip) and np.min(np.abs(skip - t)) <= tol_s
        return not near_skip or bool(len(main) and np.min(np.abs(main - t)) <= tol_s)

    rows = []
    for s in segments.itertuples():
        ts = [h.t for h in hits if s.t_start - 1e-3 <= h.t <= s.t_end + 1e-3 and counted(h.t)]
        if ts:
            rows.append((min(ts), max(ts), len(ts)))
    return pd.DataFrame(rows, columns=["t_start", "t_end", "n_hits"])


def segments_for_dir(out_dir: Path, o: SegmentOptions | None = None, progress: Callable[[str], None] = print
                     ) -> pd.DataFrame:
    """出力先の ``hits.csv``（打った側があればそれも）と ``detections.csv`` から ``drill_segments.csv`` を書く。"""
    out = Path(out_dir)
    det = pd.read_csv(out / DETECTIONS_FILE)
    hits = _read_hits(out / HITS_FILE)
    info = json.loads((out / DETECT_INFO_FILE).read_text(encoding="utf-8")) if (out / DETECT_INFO_FILE).exists() else {}
    size = info.get("frame_size") or _frame_size(info.get("video"))
    seg = split_streaks(hits, det, int(size[0]), int(size[1]), o)
    seg.to_csv(out / SEGMENTS_FILE, index=False)
    if SEGMENTS_ONLY_SINCE <= int(info.get("hits_version") or 1) < HITS_VERSION:
        # 区切りを今の決まりで作り直したので、今の版の出力と同じになった。解析した日時（ファイルの更新日時）は変えない
        path = out / DETECT_INFO_FILE
        st = path.stat()
        path.write_text(json.dumps({**info, "hits_version": HITS_VERSION}, ensure_ascii=False, indent=2), encoding="utf-8")
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    if len(seg):
        progress(f"[進行] 続いた打ち合い {len(seg)} 回（本数のまん中の値 {float(seg.n_hits.median()):.0f}・最長 {int(seg.n_hits.max())}）")
    return seg


# =============================================================================
# 練習のまとめと時間の中の変化（G5）
# =============================================================================
STATS_FILE = "drill_stats.json"
DRILL_TYPES_FILE = Path(__file__).resolve().parents[1] / "agent" / "truth" / "drill_types.json"
# 画面で選べる練習の種類（G6）。``other`` は合成の練習にない「そのほか」
DRILL_KINDS: dict[str, str] = {"drive": "ドライブ", "push_receive": "プッシュとレシーブ", "smash": "スマッシュ",
                               "smash_receive": "スマッシュレシーブ", "clear": "クリアの打ち合い", "other": "そのほか"}
LONG_STREAK = 10          # 「長く続いた」とみなす本数
MIN_STREAK_HITS = 2       # 続いた打ち合いとして数える、いちばん少ない本数。1 本だけのものは、練習の動画 4 本では 34 か所のうち 28 か所が
                          # 打ち合いではなかった（球拾い・歩いている所・打ち出しだけの練習など。N11）
TREND_BIN_S = 120.0       # 時間の中の変化をまとめる幅 [s]
MIN_BIN_INTERVALS = 5     # 1 つの幅の中で、テンポを出すのに要る打球の間の数


def _streak_intervals(hits: pd.DataFrame, segments: pd.DataFrame) -> pd.DataFrame:
    """続いた打ち合いの中の打球の間（とぎれをまたがない）。列 ``t``（前の打球の時刻）・``dt``・``side``（前の打球を打った側）・
    ``side_b``（後の打球を打った側）。"""
    rows = []
    t_all, s_all = hits.t.to_numpy(float), hits.side.fillna("").astype(str).to_numpy()
    for _, g in segments.iterrows():
        # ``drill_segments.csv`` の時刻は小数 3 桁に丸めてあるので、端の打球を落とさないよう 2 ms の余裕をみる
        # （G5 まではここが 1 µs で、丸めで繰り上がった最初の打球が落ち、打ち合いの最初の間が数えられていなかった）
        m = (t_all >= g.t_start - 2e-3) & (t_all <= g.t_end + 2e-3)
        t, s = t_all[m], s_all[m]
        for k in range(len(t) - 1):
            rows.append((t[k], t[k + 1] - t[k], s[k], s[k + 1]))
    return pd.DataFrame(rows, columns=["t", "dt", "side", "side_b"])


@dataclass
class TempoRepair:
    """打球の見落とし・見つけすぎに強いテンポと続いた本数（G5、``repair_intervals``）。倍はふつうの間 ``m`` に対するもの。

    既定値は合成（G1）の 4 種類 × 2 場面 × 乱数 0・1・2 で選び、乱数 3・4・7 で確かめた。実動画 4 本の正解の区間のまとめが
    悪くならないものだけから選んだ（打った側の誤りが多い実動画では、``same_side_factor`` 1.6 や ``miss_factor_alt`` 2.1 は
    テンポの差を広げた。1.8 と 2.0 は合成で同じだったので、実動画の前半の区間で差の小さい 2.0 にした）。JOURNAL 2026-12-23。
    打球の見つけ方（G2f）と区切り方（N3）を直して側の誤りが減ったので、``same_side_factor`` は 1.6 に戻した（JOURNAL 2026-12-25）。
    """

    enabled: bool = True
    miss_factor: float = 0.0        # 間が ``m`` のこの倍以上なら、見落とした打球があるとみなし、``round(dt / m)`` 個の間に分ける（0 なら使わない）
    miss_factor_alt: float = 2.3    # 短い間と長い間が交互の練習（長い間は ``m`` の 2 倍近くある）で使う倍
    same_side_factor: float = 1.6   # 間の両端が同じ側の打球で、間が ``m`` のこの倍以上なら、見落としとみなして 2 つ以上に分ける（0 なら使わない）
    extra_factor: float = 0.4       # 間が ``m`` のこの倍より短く、
    extra_sum: float = 1.2          # となりの間との和が ``m`` のこの倍以下なら、間の打球は見つけすぎとみなし、1 つの間にまとめる（0 なら使わない）
    n_iter: int = 3
    count_streaks: bool = True      # 続いた本数も、直した間の数 + 1 にする（見落とした打球を数に入れ、見つけすぎを数えない）


NO_REPAIR = TempoRepair(enabled=False)   # 正解の打球など、直さないとき


def _repair_chain(chain: list[tuple[float, float, str, str]], m: float, alternating: bool, o: TempoRepair
                  ) -> list[tuple[float, float]]:
    """続いた 1 つの打ち合いの間の並び（``(t, dt, 前の側, 後の側)``）を直して ``(t, dt)`` の並びにする。"""
    items = [list(r) for r in chain]
    if o.extra_factor > 0:
        # 短すぎる間を、和がふつうの間に近い方のとなりとまとめる（短いものから順に）
        while True:
            done = False
            for k in sorted((k for k, r in enumerate(items) if r[1] < o.extra_factor * m), key=lambda k: items[k][1]):
                nb = [j for j in (k - 1, k + 1) if 0 <= j < len(items) and items[k][1] + items[j][1] <= o.extra_sum * m]
                if nb:
                    j = min(nb, key=lambda j: abs(items[k][1] + items[j][1] - m))
                    lo = min(j, k)
                    items[lo:lo + 2] = [[items[lo][0], items[lo][1] + items[lo + 1][1], items[lo][2], items[lo + 1][3]]]
                    done = True
                    break
            if not done:
                break
    miss = o.miss_factor_alt if alternating else o.miss_factor
    out: list[tuple[float, float]] = []
    for t, dt, sa, sb in items:
        k = 1
        if (miss > 0 and dt >= miss * m) or (o.same_side_factor > 0 and sa and sa == sb and dt >= o.same_side_factor * m):
            k = max(2, int(round(dt / m)))
        out += [(t + j * dt / k, dt / k) for j in range(k)]
    return out


def repair_intervals(iv: pd.DataFrame, alternating: bool, o: TempoRepair | None = None) -> pd.DataFrame:
    """続いた打ち合いの中の打球の間（``_streak_intervals``）を、打球の見落とし・見つけすぎに合わせて直す。

    見落としがあると間が 2 倍・3 倍になり（両端の打った側が同じになりやすい）、見つけすぎがあると 1 つの間が 2 つに割れる。
    ふつうの間 ``m``（交互の練習では平均、ふつうは中央値）を、直した間から求め直しながら、短すぎる間をとなりとまとめ、
    長すぎる間を等しく分ける。打ち合いをまたいでは直さない（``t`` が前の間の ``t + dt`` と続くものを 1 つの打ち合いとみなす）。
    Returns: 列 ``t, dt, side`` の表（分けた間の ``side`` は元の間のもの、作った間は ""）。
    """
    o = o or TempoRepair()
    if not o.enabled or len(iv) < 5:
        return iv[["t", "dt", "side"]]
    has_b = "side_b" in iv
    chains: list[list[tuple[float, float, str, str]]] = []
    for r in iv.itertuples(index=False):
        row = (float(r.t), float(r.dt), str(r.side), str(r.side_b) if has_b else "")
        if chains and abs(chains[-1][-1][0] + chains[-1][-1][1] - row[0]) < 1e-6:
            chains[-1].append(row)
        else:
            chains.append([row])
    dt0 = iv.dt.to_numpy(float)
    m = float(np.mean(dt0) if alternating else np.median(dt0))
    out: list[tuple[float, float]] = []
    for _ in range(max(o.n_iter, 1)):
        out = [r for c in chains for r in _repair_chain(c, m, alternating, o)]
        d = np.array([r[1] for r in out])
        m_new = float(np.mean(d) if alternating else np.median(d))
        if abs(m_new - m) < 1e-6:
            break
        m = m_new
    side = {round(float(t), 6): str(sd) for t, sd in zip(iv.t, iv.side)}
    return pd.DataFrame([(t, dt, side.get(round(t, 6), "")) for t, dt in out], columns=["t", "dt", "side"])


ALTERNATING_RATIO = 1.4    # 打った側ごとの間の中央値がこの倍以上違えば、短い間と長い間が交互の練習（スマッシュなど）とみなす
ALTERNATING_MIN_N = 5      # 側ごとにこの数以上の間があるときだけ見分ける


def _is_alternating(by_side: dict[str, dict[str, Any]]) -> bool:
    """打った側ごとの間が大きく違う（打った後は短く、レシーブの後は長い）練習か。中央値が片方の山に寄るので平均を使う目安にする。"""
    m = [v["median_s"] for v in by_side.values() if v["n"] >= ALTERNATING_MIN_N and v["median_s"]]
    return len(m) == 2 and max(m) >= ALTERNATING_RATIO * min(m)


def _tempo(dt: np.ndarray) -> dict[str, Any]:
    """打球の間の並びのテンポ（中央値・平均）とばらつき（四分位の幅・変動係数）。"""
    if not len(dt):
        return {"n": 0, "median_s": None, "mean_s": None, "iqr_s": None, "cv": None}
    q1, q3 = np.percentile(dt, [25, 75])
    mean = float(np.mean(dt))
    return {"n": int(len(dt)), "median_s": round(float(np.median(dt)), 3), "mean_s": round(mean, 3),
            "iqr_s": round(float(q3 - q1), 3), "cv": round(float(np.std(dt) / mean), 3) if mean > 0 else None}


def tempo_headline(tempo: dict[str, Any]) -> str:
    """レポート・画面と同じテンポの代表値の文（例「テンポ 0.62 秒」、交互の練習は「テンポ 1.00 秒（平均）」）。
    進行の表示と CLI の最後の行に使い、同じ動画で違う数字が出ないようにする（S42。``rally_report.drill_section`` と同じ選び方・桁）。"""
    alt = bool(tempo.get("alternating")) and tempo.get("mean_s") is not None
    v = tempo.get("mean_s" if alt else "median_s")
    return f"テンポ {'—' if v is None else f'{v:.2f}'} 秒" + ("（平均）" if alt else "")


def join_maybe_miss(segments: pd.DataFrame) -> pd.DataFrame:
    """``drill_segments.csv`` の、打球の見落としだけかもしれない区切り（``maybe_miss``）をつないだ表（列は同じ）。"""
    seg = segments.sort_values("t_start").reset_index(drop=True)
    if "maybe_miss" not in seg or not len(seg):
        return seg
    flag = seg.maybe_miss.fillna(False).astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy()
    rows: list[dict[str, Any]] = []
    for k, r in enumerate(seg.to_dict("records")):
        if rows and flag[k - 1]:
            p = rows[-1]
            for c in ("n_hits", "n_h", "n_o"):
                if c in r:
                    p[c] = int(p[c]) + int(r[c])
            p.update({c: r[c] for c in ("t_end", "end", "reason", "maybe_miss") if c in r})
        else:
            rows.append(dict(r))
    out = pd.DataFrame(rows, columns=seg.columns)
    if "segment" in out:
        out["segment"] = range(len(out))
    return out


def summarize(hits: pd.DataFrame, segments: pd.DataFrame, duration_s: float | None = None, kind: str | None = None,
              bin_s: float = TREND_BIN_S, repair: TempoRepair | None = None, join_misses: bool = True,
              start_s: float | None = None) -> dict[str, Any]:
    """動画 1 本の練習のまとめ（``drill_stats.json`` の中身）。

    ``hits`` は ``hits.csv``（列 ``t, side``）、``segments`` は ``drill_segments.csv``（G4）。
    テンポは続いた打ち合いの中の打球の間（秒。小さいほど速い）の中央値。スマッシュのように短い間と長い間が交互になる練習は、
    中央値が片方の山に寄るので平均も出し、打った側ごとの間が大きく違うとき（``tempo.alternating``）は、レポートの代表値と
    ``trend`` のテンポを平均にする。``bin_s`` ごとの変化（``trend``）と、はじめと終わりの比べの言葉（``trend_words``）も入れる。

    見つけた打球には見落としと見つけすぎがあるので（G5）、``join_misses`` なら打球の見落としだけかもしれない区切り（``maybe_miss``）を
    つないで数え（``n_streaks_joined``）、1 本だけのもの（``MIN_STREAK_HITS`` 本未満）は続いた打ち合いに数えず（``n_single``）、``repair``（既定は ``TempoRepair()``）で打球の間を直してからテンポと続いた本数を出す。
    正解の打球から出すときは ``repair=NO_REPAIR`` にする。

    ``trend`` の時刻は、長さ ``duration_s`` の解析した所の始まり ``start_s``（動画の先頭からなら 0）から数える。
    """
    hits = hits.sort_values("t").reset_index(drop=True)
    seg = segments.sort_values("t_start").reset_index(drop=True)
    n_split = len(seg)
    if join_misses:
        seg = join_maybe_miss(seg)
    n_joined = n_split - len(seg)
    single = seg.n_hits.to_numpy(int) < MIN_STREAK_HITS if len(seg) else np.zeros(0, bool)
    seg = seg[~single].reset_index(drop=True)
    iv = _streak_intervals(hits, seg)
    t0 = float(hits.t.min()) if len(hits) else 0.0
    dur = float(duration_s) if duration_s else (float(hits.t.max()) - t0 if len(hits) else 0.0)
    # 打ち合っていた時間：続いた打ち合いの最初の打球から最後の打球の後、ふつうの間 1 つ分まで
    typical = float(np.median(iv.dt)) if len(iv) else 0.0
    active = float(((seg.t_end - seg.t_start) + typical).sum()) if len(seg) else 0.0
    n = seg.n_hits.to_numpy(int) if len(seg) else np.zeros(0, int)
    by_side = {s: _tempo(iv.dt[iv.side == s].to_numpy(float)) for s in ("h", "o")}
    alternating = _is_alternating(by_side)
    repair = repair or TempoRepair()
    iv = repair_intervals(iv, alternating, repair)
    if repair.enabled and repair.count_streaks and len(seg) and len(iv):
        ti = iv.t.to_numpy(float)
        n = np.array([1 + int(((ti >= a - 2e-3) & (ti < b - 2e-3)).sum()) for a, b in zip(seg.t_start, seg.t_end)], int)
    ends = (seg.end.astype(object).where(seg.end.notna(), "").astype(str).replace("", "分からない").value_counts()
            if len(seg) else pd.Series(dtype=int))
    stats: dict[str, Any] = {
        "kind": kind, "duration_s": round(dur, 1), "n_hits": int(len(hits)),
        "hits_per_min": round(len(hits) / (dur / 60.0), 2) if dur > 0 else None,
        "active_s": round(min(active, dur) if dur > 0 else active, 1),
        "active_share": round(min(active / dur, 1.0), 3) if dur > 0 else None,
        "n_streaks": int(len(seg)), "n_streaks_joined": int(n_joined), "n_single": int(single.sum()),
        "streak_hits": {"median": float(np.median(n)) if len(n) else None, "max": int(n.max()) if len(n) else None,
                        "mean": round(float(np.mean(n)), 2) if len(n) else None,
                        f"share_{LONG_STREAK}_plus": round(float(np.mean(n >= LONG_STREAK)), 3) if len(n) else None},
        "tempo": {**_tempo(iv.dt.to_numpy(float)), "alternating": alternating},
        "tempo_by_side": by_side,
        "ends": {k: {"n": int(v), "share": round(float(v / len(seg)), 3)} for k, v in ends.items()},
    }
    # 時間の中の変化（bin_s ごと。動画の始まりから。長さが分からないときは最初の打球から）
    trend = []
    if duration_s and len(hits):
        begin = float(start_s or 0.0)
        # 始まりを書いていない前の結果で、途中から解析したものは、最初の打球から数える
        t0 = begin if begin - 1.0 <= t0 and float(hits.t.max()) <= begin + dur + 1.0 else t0
    if len(hits) and dur > 0:
        edges = np.arange(t0, t0 + dur + bin_s, bin_s)
        for a, b in zip(edges[:-1], edges[1:]):
            dt = iv.dt[(iv.t >= a) & (iv.t < b)].to_numpy(float)
            in_bin = ((seg.t_start >= a) & (seg.t_start < b)).to_numpy(bool)
            sg = seg[in_bin]
            trend.append({"t_start": round(float(a - t0), 1), "t_end": round(float(min(b, t0 + dur) - t0), 1),
                          "n_hits": int(((hits.t >= a) & (hits.t < b)).sum()),
                          "tempo_s": (round(float(np.mean(dt) if alternating else np.median(dt)), 3)
                                      if len(dt) >= MIN_BIN_INTERVALS else None),
                          "n_streaks": int(len(sg)),
                          "streak_hits_median": float(np.median(n[in_bin])) if len(sg) else None,
                          # とぎれる割合：打球 1 本あたりのとぎれの数（続いた打ち合いの数 / 打球の数）
                          "break_rate": round(len(sg) / max(int(((hits.t >= a) & (hits.t < b)).sum()), 1), 3)
                          if len(sg) else None})
    stats["trend"] = trend
    # はじめと終わりの比べは、打ち合いごとの揺れより大きい変化だけを「変わった」と言う（session_change）
    stats["change"] = drill_changes(iv, seg.t_start, n)
    stats["trend_words"] = drill_change_words(stats["change"])
    stats["streaks"] = streak_rows(iv, seg.t_start, n)          # 前回の同じ練習との比べに使う（session_compare）
    return stats


def load_drill_kind(video_stem: str, path: Path = DRILL_TYPES_FILE) -> str | None:
    """練習の種類の弱いラベル（``agent/truth/drill_types.json``）。なければ None。"""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")).get(video_stem)
    except (OSError, ValueError):
        return None


def drill_kind_for(video: Path, out_dir: Path) -> str | None:
    """ショットの一覧を作る動画が基礎打ちなら、練習の種類。画面で選んだ種類（一覧の出力先のとなりの ``drills/<動画>/`` の
    ``drill_stats.json``）、なければ弱いラベル。どちらもなければ None（試合かもしれない）。"""
    p = Path(out_dir).parent / "drills" / Path(video).stem / STATS_FILE
    try:
        kind = json.loads(p.read_text(encoding="utf-8")).get("kind")
    except (OSError, ValueError, AttributeError):
        kind = None
    return kind if kind in DRILL_KINDS else load_drill_kind(Path(video).stem)


def summarize_dir(out_dir: Path, kind: str | None = None, progress: Callable[[str], None] = print) -> dict[str, Any]:
    """出力先の ``hits.csv``・``drill_segments.csv``（なければ作る）から ``drill_stats.json`` と ``report.html`` を書く。"""
    from smash_speed.rally_report import write_drill_report

    out = Path(out_dir)
    info_path = out / DETECT_INFO_FILE
    version = int((json.loads(info_path.read_text(encoding="utf-8")).get("hits_version") if info_path.exists() else None) or 1)
    old = SEGMENTS_ONLY_SINCE <= version < HITS_VERSION and (out / DETECTIONS_FILE).exists()
    if old or not (out / SEGMENTS_FILE).exists():     # 区切り方だけが古い出力は、区切りから作り直して今の版にそろえる
        segments_for_dir(out, progress=progress)
    hits = pd.read_csv(out / HITS_FILE)
    seg = pd.read_csv(out / SEGMENTS_FILE)
    info = json.loads((out / DETECT_INFO_FILE).read_text(encoding="utf-8")) if (out / DETECT_INFO_FILE).exists() else {}
    if kind is None and info.get("video"):
        kind = load_drill_kind(Path(info["video"]).stem)
    stats = summarize(hits, seg, info.get("duration_s"), kind, start_s=info.get("start_s"))
    stats["video"] = info.get("video")
    sides_path = out / SIDES_INFO_FILE
    if sides_path.exists():
        s_info = json.loads(sides_path.read_text(encoding="utf-8"))
        stats["sides_split"] = s_info.get("split")
    (out / STATS_FILE).write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    write_drill_report(out, stats)
    progress(f"[進行] 練習のまとめ：打球 {stats['n_hits']} 本・続いた打ち合い {stats['n_streaks']} 回・"
             f"{tempo_headline(stats['tempo'])}")
    return stats


def _read_hits(path: Path) -> list[Hit]:
    hits = [Hit(**{k: (None if pd.isna(v) else v) for k, v in r.items() if k in Hit.__dataclass_fields__})
            for r in pd.read_csv(path).to_dict("records")]
    for h in hits:
        h.side = h.side or ""
        h.method = h.method or ""
    return hits


# =============================================================================
# 実動画の正解との比べ方（G2b）
# =============================================================================
TRUTH_DIR = Path(__file__).resolve().parents[1] / "agent" / "truth"
TRUTH_WINDOWS_FILE = TRUTH_DIR / "drill_windows.json"   # 正解を付けた区間 {動画の名前: [[始まり, 終わり], ...]} [s]
TRUTH_TOL_S = 0.3              # 正解と組にする時刻の差 [s]（``agent/truth/README.md``）
IGNORE_NOTE = "つなぎ"         # 正解の ``note`` がこれで始まる打球は、見つけても見つけなくても数えない
OFFSCREEN_NOTE = "画面の外"    # 正解の ``note`` にこれがある打球（打つ所が画面に写らない）は、再現率を分けて数える


def score_drill_hits(hits: list[Hit], truth: pd.DataFrame, windows: list[list[float]],
                     tol_s: float = TRUTH_TOL_S) -> dict[str, Any]:
    """打球を、区間 ``windows`` の中の正解（列 ``t_s, side, note``）と比べる。

    時刻の差 ``tol_s`` 以内で近い順に 1 対 1 に組む。``IGNORE_NOTE`` の打球（拾った球をすくい上げるなど、打ち合いではない当たり）は
    正解に数えず、組めずに残った打球がその近くにあれば、見つけすぎにも数えない。区間の外にはみ出した打球は、組めたものだけ数える。

    ``OFFSCREEN_NOTE`` の打球（打つ所が画面の外。IMG_5289 の手前の人）は、``n_true``・``tp``・``recall``・``missed`` に入れず、
    ``off_true``・``off_tp`` に数える。組めた打球は正しいので、適合率には入れる（``precision`` = (``tp`` + ``off_tp``) / ``n_found``）。

    Returns: ``n_true, n_found, tp, off_true, off_tp, recall, precision, dt_median_s``（見つけた時刻 − 正解の中央値）``,
    dt_abs_median_s, side_n, side_correct``（両方に打った側がある組の数と合った数）``, ignored,
    missed``（見つからなかった正解の時刻）``, extra``（組めなかった打球の時刻）。
    """
    def inside(t: float, pad: float = 0.0) -> bool:
        return any(a - pad <= t <= b + pad for a, b in windows)

    tr = truth[truth.t_s.map(inside)].reset_index(drop=True)
    notes = tr.note.fillna("").astype(str) if "note" in tr else pd.Series("", tr.index)
    skip = notes.str.startswith(IGNORE_NOTE)
    off = notes[~skip].str.contains(OFFSCREEN_NOTE, regex=False).to_numpy(bool)
    main_t, extra_t = tr[~skip].reset_index(drop=True), tr[skip].t_s.to_numpy(float)
    pred = sorted((h for h in hits if inside(h.t, tol_s)), key=lambda h: h.t)

    def pair(t_true: np.ndarray, cand: list[int]) -> list[tuple[int, int]]:
        near = sorted((abs(pred[i].t - t), i, j) for i in cand for j, t in enumerate(t_true)
                      if abs(pred[i].t - t) <= tol_s)
        used_p: set[int] = set()
        used_t: set[int] = set()
        out = []
        for _, i, j in near:
            if i not in used_p and j not in used_t:
                used_p.add(i)
                used_t.add(j)
                out.append((i, j))
        return out

    t_main = main_t.t_s.to_numpy(float)
    matched = pair(t_main, list(range(len(pred))))
    used = {i for i, _ in matched}
    ignored = {i for i, _ in pair(extra_t, [i for i in range(len(pred)) if i not in used])}
    extra = [i for i in range(len(pred)) if i not in used and i not in ignored and inside(pred[i].t)]
    dts = np.array([pred[i].t - t_main[j] for i, j in matched])
    sides = main_t.side.fillna("").astype(str).to_numpy()
    both = [(pred[i].side, sides[j]) for i, j in matched if pred[i].side and sides[j]]
    hit_j = {j for _, j in matched}
    n_matched, n_found = len(matched), len(matched) + len(extra)
    off_tp = sum(bool(off[j]) for _, j in matched)
    n_true, tp = int((~off).sum()), n_matched - off_tp
    return {"n_true": n_true, "n_found": n_found, "tp": tp, "off_true": int(off.sum()), "off_tp": off_tp,
            "recall": tp / n_true if n_true else 1.0, "precision": n_matched / n_found if n_found else 1.0,
            "dt_median_s": round(float(np.median(dts)), 3) if n_matched else None,
            "dt_abs_median_s": round(float(np.median(np.abs(dts))), 3) if n_matched else None,
            "side_n": len(both), "side_correct": sum(a == b for a, b in both), "ignored": len(ignored),
            "missed": [float(t) for j, t in enumerate(t_main) if j not in hit_j and not off[j]],
            "extra": [round(float(pred[i].t), 2) for i in extra]}


def score_drill_segments(hits: list[Hit], det: pd.DataFrame, truth: pd.DataFrame, windows: list[list[float]],
                         width: int, height: int, o: SegmentOptions | None = None) -> dict[str, dict[str, int]]:
    """区間 ``windows`` の中の打ち合いの区切りを、打球の正解の ``rally`` の列と比べて数える（G4）。

    打球は見つけたもの（``found``。``hits`` は動画全体、打った側があればそれも使う）と、正解の時刻と打った側（``truth_hits``。区切り方だけの
    数字）の 2 通り。``segments`` は始まりと終わりが ±1 秒の打ち合い、``breaks`` はとぎれの位置が重なるか。区間の端で切れる打ち合いは、
    正解も見つけた方も区間の中の打球だけで比べる。

    Returns: ``{"found/segments": {"tp", "fp", "fn"}, "found/breaks": …, "truth_hits/segments": …, "truth_hits/breaks": …}``
    """
    out = {f"{m}/{w}": {"tp": 0, "fp": 0, "fn": 0} for m in ("found", "truth_hits") for w in ("segments", "breaks")}
    seg = split_streaks(hits, det, width, height, o)
    for w in windows:
        ref = truth_streaks(truth, w)
        tr = truth[(truth.t_s >= w[0]) & (truth.t_s <= w[1]) & truth.rally.notna()]
        exact = [Hit(float(r.t_s), t_track=float(r.t_s), side=r.side) for r in tr.itertuples()]
        for mode, pred in (("found", clip_streaks(hits, seg, truth, w)),
                           ("truth_hits", split_streaks(exact, det, width, height, o))):
            for what, m in (("segments", match_segments(pred, ref)), ("breaks", match_breaks(pred, ref))):
                for c in ("tp", "fp", "fn"):
                    out[f"{mode}/{what}"][c] += m[c]
    return out


def load_drill_truth(windows_file: Path = TRUTH_WINDOWS_FILE) -> dict[str, tuple[pd.DataFrame, list[list[float]]]]:
    """正解のある練習の動画ごとの（正解の表, 区間）。"""
    windows = json.loads(Path(windows_file).read_text(encoding="utf-8"))
    return {name: (pd.read_csv(Path(windows_file).parent / f"{name}_hits.csv"), w) for name, w in windows.items()}


def print_scores(drills_dir: Path, tol_s: float = TRUTH_TOL_S) -> None:
    """``<drills_dir>/<動画>/hits.csv`` を正解と比べて、区間ごとと合計の数字を出す。検出（``detections.csv``）もあれば、
    続いた打ち合いの区切りの合計も出す。"""
    tot = {"n_true": 0, "n_found": 0, "tp": 0, "off_true": 0, "off_tp": 0}
    seg_tot: dict[str, dict[str, int]] = {}
    for name, (truth, windows) in load_drill_truth().items():
        path = Path(drills_dir) / name / HITS_FILE
        if not path.exists():
            print(f"{name}：{path} がないので飛ばしました")
            continue
        hits = _read_hits(path)
        for w in windows:
            r = score_drill_hits(hits, truth, [w], tol_s)
            for k in tot:
                tot[k] += r[k]
            side = f"・打った側 {r['side_correct']}/{r['side_n']}" if r["side_n"] else ""
            off = f"・画面の外 {r['off_tp']}/{r['off_true']}" if r["off_true"] else ""
            print(f"{name} {w[0]:.0f}〜{w[1]:.0f} 秒：再現率 {r['recall']:.3f}（{r['tp']}/{r['n_true']}）{off}・適合率 "
                  f"{r['precision']:.3f}（{r['tp'] + r['off_tp']}/{r['n_found']}）・時刻のずれ 中央値 {r['dt_median_s']}"
                  f"（大きさ {r['dt_abs_median_s']}）秒{side}")
            print(f"  見落とし {r['missed']}\n  見つけすぎ {r['extra']}")
        det_path = path.with_name(DETECTIONS_FILE)
        if det_path.exists():
            info_path = path.with_name(DETECT_INFO_FILE)
            info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
            size = info.get("frame_size") or (3840, 2160)    # 練習の動画は 4K
            counts = score_drill_segments(hits, pd.read_csv(det_path), truth, windows, int(size[0]), int(size[1]))
            for key, c in counts.items():
                t = seg_tot.setdefault(key, dict.fromkeys(c, 0))
                for k in c:
                    t[k] += c[k]
    if tot["n_true"]:
        off = f"・画面の外 {tot['off_tp']}/{tot['off_true']}" if tot["off_true"] else ""
        ok = tot["tp"] + tot["off_tp"]
        print(f"合計：再現率 {tot['tp'] / tot['n_true']:.3f}（{tot['tp']}/{tot['n_true']}）{off}・適合率 "
              f"{ok / max(tot['n_found'], 1):.3f}（{ok}/{tot['n_found']}）")
    names = {"found": "見つけた打球", "truth_hits": "正解の打球",
             "segments": "打ち合い（始まりと終わりが ±1 秒）", "breaks": "とぎれの位置"}
    for key, c in seg_tot.items():
        mode, what = key.split("/")
        r = _rp(c)
        print(f"区切り・{names[mode]}・{names[what]}：再現率 {r['recall']:.3f}（{c['tp']}/{c['tp'] + c['fn']}）・"
              f"適合率 {r['precision']:.3f}（{c['tp']}/{c['tp'] + c['fp']}）")


# =============================================================================
# 合成での測り方
# =============================================================================
def synthetic_hits_benchmark(kinds: tuple[str, ...] | None = None, n_scenes: int = 1, fps: float = 30.0,
                             camera_name: str = "oblique", seed: int = 0, use_audio: tuple[bool, ...] = (True, False),
                             opts: DrillOptions | None = None, cfg: dict[str, Any] | None = None
                             ) -> dict[bool, dict[str, Any]]:
    """合成の基礎打ち（``synth_drill``）で、絞り込みと打球の見つけ方を測る。音あり・なしごとに、
    再現率・適合率・正しく見つけた打球の時刻のずれの平均 [s]（``mean_abs_dt_s``）と、練習の種類ごとの数字（``by_kind``）を返す。

    場面を作るのが遅い（1 場面 1 分ほど）ので、既定は短い打ち合い 3 回。同じ場面を音あり・なしで使い回す。
    """
    from smash_speed.config import load_config
    from smash_speed.physics import PhysicsParams
    from smash_speed.synth_drill import MAIN_DRILLS, make_drill_scene, observe_drill
    from smash_speed.synth_rally import named_rally_camera

    cfg = cfg or load_config()
    phys = PhysicsParams.from_config(cfg)
    cam = named_rally_camera(camera_name, cfg)
    opts = opts or DrillOptions(n_streaks=3, streak_hits=(4, 14), pause_s=(3.0, 6.0))
    acc = {a: {"tot": {"tp": 0, "fp": 0, "fn": 0}, "dts": [], "per": {}} for a in use_audio}
    for kind in kinds or MAIN_DRILLS:
        k_tot = {a: {"tp": 0, "fp": 0, "fn": 0} for a in use_audio}
        for i in range(n_scenes):
            rng = np.random.default_rng([seed, len(kind), i])
            ob = observe_drill(make_drill_scene(rng, phys, kind, opts), cam, fps, np.random.default_rng([seed, 5, i]),
                               opts)
            det, _ = drill_tracks(ob.det.drop(columns=["source"], errors="ignore"), cam.width)
            for a in use_audio:
                hits = drill_hits(det, fps, ob.onsets if a else None, (cam.width, cam.height))
                m = match_hits(hits, ob.truth.hits.t.to_numpy())
                for key in k_tot[a]:
                    k_tot[a][key] += m[key]
                    acc[a]["tot"][key] += m[key]
                if m["mean_abs_dt_s"] is not None:
                    acc[a]["dts"].append(m["mean_abs_dt_s"])
        for a in use_audio:
            k = k_tot[a]
            acc[a]["per"][kind] = {**k, "recall": k["tp"] / max(k["tp"] + k["fn"], 1),
                                   "precision": k["tp"] / max(k["tp"] + k["fp"], 1)}
    out = {}
    for a, v in acc.items():
        t = v["tot"]
        out[a] = {"camera": camera_name, "fps": fps, **t, "recall": t["tp"] / max(t["tp"] + t["fn"], 1),
                  "precision": t["tp"] / max(t["tp"] + t["fp"], 1),
                  "mean_abs_dt_s": float(np.mean(v["dts"])) if v["dts"] else None, "by_kind": v["per"]}
    return out


# 合成の打つ 2 人のほかの人（``synthetic_people``）。止まっている人の足元 [m]
EXTRA_STILL_AT = {"off_court": (7.5, -4.2),   # 奥のコートの角の外で待っている人
                  "net": (0.5, 3.6)}          # ネットの支柱の横（シャトルの通り道に重なる。画面の外の人の打球を取りやすい）


def synthetic_people(ob: Any, camera: Any, rng: np.random.Generator, extra: str | None = "off_court") -> pd.DataFrame:
    """合成の観測（``synth_drill.observe_drill``）の人の枠から、側の分からない ``people.csv`` の形を作る。

    ``extra``（``EXTRA_STILL_AT`` のキー）なら、打つ 2 人のほかに、その場所で止まっている人と、隣のコートで動く人を足す。
    """
    from smash_speed.synth_drill import clip_boxes
    from smash_speed.synth_players import observe_players

    cols = ["frame", "t", "x0", "y0", "x1", "y1", "score"]
    out = [ob.players[cols]]
    if extra:
        t = ob.frames.timestamp.to_numpy()
        n = len(t)
        walk = np.cumsum(rng.normal(0, 0.01, (n, 2)), axis=0)
        feet = {"h": np.array(EXTRA_STILL_AT[extra]) + 0.1 * np.tanh(walk),
                "o": np.array([4.0, 8.5]) + np.column_stack([2.0 * np.sin(t / 3.0), 0.5 * np.cos(t / 2.0)])}  # 隣のコート
        extra_p = clip_boxes(observe_players(t, feet, camera, rng), camera.width, camera.height)
        extra_p["score"] = 0.8
        out.append(extra_p[cols])
    return pd.concat(out, ignore_index=True).sort_values(["frame"]).reset_index(drop=True)


def synthetic_sides_benchmark(kinds: tuple[str, ...] | None = None, n_scenes: int = 1, fps: float = 30.0,
                              camera_name: str = "oblique", seed: int = 0, extra_people: str | None = "off_court",
                              use_audio: bool = True, opts: DrillOptions | None = None,
                              cfg: dict[str, Any] | None = None, side_opts: SideOptions | None = None
                              ) -> dict[str, Any]:
    """合成の基礎打ちで、打った側（G3）の正しさを測る。打球は ``drill_hits`` で見つけたもの（正解の時刻と 0.05 秒以内で組んだもの）を
    数える。``truth_hits`` は、正解の打球の時刻をそのまま使ったときの正しさ（打球の見つけ方の誤りを除いた、側の決め方だけの数字）。"""
    from smash_speed.config import load_config
    from smash_speed.physics import PhysicsParams
    from smash_speed.synth_drill import MAIN_DRILLS, make_drill_scene, observe_drill
    from smash_speed.synth_rally import named_rally_camera

    cfg = cfg or load_config()
    phys = PhysicsParams.from_config(cfg)
    cam = named_rally_camera(camera_name, cfg)
    opts = opts or DrillOptions(n_streaks=3, streak_hits=(4, 14), pause_s=(3.0, 6.0))
    tot = {"found": [0, 0], "truth_hits": [0, 0]}
    per: dict[str, Any] = {}
    for kind in kinds or MAIN_DRILLS:
        k_tot = {"found": [0, 0], "truth_hits": [0, 0]}
        for i in range(n_scenes):
            rng = np.random.default_rng([seed, len(kind), i])
            ob = observe_drill(make_drill_scene(rng, phys, kind, opts), cam, fps, np.random.default_rng([seed, 5, i]),
                               opts)
            people = synthetic_people(ob, cam, np.random.default_rng([seed, 7, i]), extra_people)
            det, _ = drill_tracks(ob.det.drop(columns=["source"], errors="ignore"), cam.width)
            true_t, true_side = ob.truth.hits.t.to_numpy(), ob.truth.hits.side.tolist()
            found = drill_hits(det, fps, ob.onsets if use_audio else None, (cam.width, cam.height))
            exact = [Hit(float(tt), t_track=float(tt)) for tt in true_t]
            for name, hs in (("found", found), ("truth_hits", exact)):
                assign_drill_sides(hs, det, people, cam.width, cam.height, side_opts)
                m = match_hits(hs, true_t, true_side)
                for acc in (k_tot[name], tot[name]):
                    acc[0] += m["side_correct"]
                    acc[1] += m["tp"]
        per[kind] = {n: round(c / max(t, 1), 4) for n, (c, t) in k_tot.items()}
    return {"camera": camera_name, "fps": fps, "extra_people": extra_people,
            **{n: round(c / max(t, 1), 4) for n, (c, t) in tot.items()},
            "n_found": tot["found"][1], "n_truth": tot["truth_hits"][1], "by_kind": per}


def synthetic_segments_benchmark(kinds: tuple[str, ...] | None = None, n_scenes: int = 2, fps: float = 30.0,
                                 camera_name: str = "oblique", seed: int = 1, opts: DrillOptions | None = None,
                                 cfg: dict[str, Any] | None = None, seg_opts: SegmentOptions | None = None
                                 ) -> dict[str, Any]:
    """合成の基礎打ちで、続いた打ち合いの区切り（G4）を測る。打球は正解の時刻（``truth_hits``。区切り方だけの数字）と、
    ``drill_hits`` で見つけたもの（``found``。打球の見落とし・見つけすぎも入る）の 2 通り。打った側は G3 で決めたもの。
    ``segments`` は始まりと終わりが ±1 秒（完了の条件）、``breaks`` はとぎれの位置が正解のとぎれと重なるか（``match_breaks``）。"""
    from smash_speed.config import load_config
    from smash_speed.physics import PhysicsParams
    from smash_speed.synth_drill import MAIN_DRILLS, make_drill_scene, observe_drill
    from smash_speed.synth_rally import named_rally_camera

    cfg = cfg or load_config()
    phys = PhysicsParams.from_config(cfg)
    cam = named_rally_camera(camera_name, cfg)
    opts = opts or DrillOptions(n_streaks=4, streak_hits=(3, 14), pause_s=(3.0, 8.0))
    keys = [(m, w) for m in ("truth_hits", "found") for w in ("segments", "breaks")]
    tot = {k: {"tp": 0, "fp": 0, "fn": 0} for k in keys}
    per: dict[str, Any] = {}
    for kind in kinds or MAIN_DRILLS:
        k_tot = {k: {"tp": 0, "fp": 0, "fn": 0} for k in keys}
        for i in range(n_scenes):
            ob = observe_drill(make_drill_scene(np.random.default_rng([seed, len(kind), i]), phys, kind, opts), cam, fps,
                               np.random.default_rng([seed, 5, i]), opts)
            det, _ = drill_tracks(ob.det.drop(columns=["source"], errors="ignore"), cam.width)
            people = synthetic_people(ob, cam, np.random.default_rng([seed, 7, i]))
            for mode in ("truth_hits", "found"):
                hs = ([Hit(float(t), t_track=float(t)) for t in ob.truth.hits.t] if mode == "truth_hits"
                      else drill_hits(det, fps, ob.onsets, (cam.width, cam.height)))
                assign_drill_sides(hs, det, people, cam.width, cam.height)
                seg = split_streaks(hs, det, cam.width, cam.height, seg_opts)
                for w, m in (("segments", match_segments(seg, ob.truth.streaks)),
                             ("breaks", match_breaks(seg, ob.truth.streaks))):
                    for c in ("tp", "fp", "fn"):
                        k_tot[(mode, w)][c] += m[c]
                        tot[(mode, w)][c] += m[c]
        per[kind] = {f"{m}/{w}": _rp(v) for (m, w), v in k_tot.items()}
    return {"camera": camera_name, "fps": fps, **{f"{m}/{w}": _rp(v) for (m, w), v in tot.items()}, "by_kind": per}


def synthetic_summary_benchmark(kinds: tuple[str, ...] | None = None, n_scenes: int = 2, fps: float = 30.0,
                                camera_name: str = "oblique", seed: int = 2, opts: DrillOptions | None = None,
                                cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """合成の基礎打ちで、まとめ（G5）を正解から出したまとめと比べる。場面ごとに、テンポ（打つ間隔の中央値・平均）の差 [%] と、
    続いた本数の中央値の差 [本]。``truth_hits`` は正解の打球の時刻から（打った側は G3、区切りは G4）、``found`` は ``drill_hits`` から。"""
    from smash_speed.config import load_config
    from smash_speed.physics import PhysicsParams
    from smash_speed.synth_drill import MAIN_DRILLS, make_drill_scene, observe_drill
    from smash_speed.synth_rally import named_rally_camera

    cfg = cfg or load_config()
    phys = PhysicsParams.from_config(cfg)
    cam = named_rally_camera(camera_name, cfg)
    opts = opts or DrillOptions(n_streaks=6, streak_hits=(3, 20), pause_s=(3.0, 8.0))
    rows = []
    for kind in kinds or MAIN_DRILLS:
        for i in range(n_scenes):
            ob = observe_drill(make_drill_scene(np.random.default_rng([seed, len(kind), i]), phys, kind, opts), cam, fps,
                               np.random.default_rng([seed, 5, i]), opts)
            det, _ = drill_tracks(ob.det.drop(columns=["source"], errors="ignore"), cam.width)
            people = synthetic_people(ob, cam, np.random.default_rng([seed, 7, i]))
            ref = summarize(ob.truth.hits, ob.truth.streaks, repair=NO_REPAIR, join_misses=False)
            for mode in ("truth_hits", "found"):
                hs = ([Hit(float(t), t_track=float(t)) for t in ob.truth.hits.t] if mode == "truth_hits"
                      else drill_hits(det, fps, ob.onsets, (cam.width, cam.height)))
                assign_drill_sides(hs, det, people, cam.width, cam.height)
                seg = split_streaks(hs, det, cam.width, cam.height)
                st = summarize(hits_table(hs), seg)

                def pct(key: str) -> float:
                    return round(100.0 * (st["tempo"][key] - ref["tempo"][key]) / ref["tempo"][key], 2)

                # レポートの代表値（打った側ごとの間が大きく違うときは平均、ふつうは中央値）の差
                head = "mean_s" if st["tempo"]["alternating"] else "median_s"
                rows.append({"kind": kind, "scene": i, "mode": mode, "tempo_median_pct": pct("median_s"),
                             "tempo_mean_pct": pct("mean_s"), "tempo_headline_pct": pct(head),
                             "streak_median_diff": st["streak_hits"]["median"] - ref["streak_hits"]["median"],
                             "n_streaks": st["n_streaks"], "n_streaks_truth": ref["n_streaks"]})
    df = pd.DataFrame(rows)
    out: dict[str, Any] = {"camera": camera_name, "rows": rows}
    for mode, g in df.groupby("mode"):
        out[mode] = {"tempo_median_within_3pct": round(float((g.tempo_median_pct.abs() <= 3).mean()), 3),
                     "tempo_mean_within_3pct": round(float((g.tempo_mean_pct.abs() <= 3).mean()), 3),
                     "tempo_headline_within_3pct": round(float((g.tempo_headline_pct.abs() <= 3).mean()), 3),
                     "streak_median_within_1": round(float((g.streak_median_diff.abs() <= 1).mean()), 3),
                     "max_abs_tempo_median_pct": float(g.tempo_median_pct.abs().max()),
                     "max_abs_streak_median_diff": float(g.streak_median_diff.abs().max())}
    return out


def _rp(c: dict[str, int]) -> dict[str, Any]:
    return {**c, "recall": round(c["tp"] / max(c["tp"] + c["fn"], 1), 4),
            "precision": round(c["tp"] / max(c["tp"] + c["fp"], 1), 4)}


def main(argv: list[str] | None = None) -> None:
    from smash_speed.config import load_config

    ap = argparse.ArgumentParser(description="基礎打ちの動画の検出と打球（コート合わせなし）")
    ap.add_argument("video", type=Path, nargs="?")
    ap.add_argument("--out", type=Path, default=None, help="出力先のフォルダ（既定：outputs/drills/<動画の名前>）")
    ap.add_argument("--capture-fps", type=float, default=None)
    ap.add_argument("--start", type=float, default=None, help="解析する区間の始まり [s]")
    ap.add_argument("--end", type=float, default=None, help="解析する区間の終わり [s]")
    ap.add_argument("--audio", type=Path, default=None, help="別の音声ファイル（WAV）")
    ap.add_argument("--no-audio", action="store_true", help="打球音を使わない")
    ap.add_argument("--detections", type=Path, default=None, help="自前の検出 CSV")
    ap.add_argument("--tracknet", type=Path, default=None, help="学習したモデル（model.pt）で全コマを検出して使う")
    ap.add_argument("--tracknet-threshold", type=float, default=TRACKNET_THRESHOLD)
    ap.add_argument("--baseline-detector", action="store_true", help="学習したモデルを使わず、今の検出で探す")
    ap.add_argument("--people", action="store_true",
                    help="人も検出して、打った側（画像の上の 2 人）を決める（hits.csv の side・drill_sides.json）")
    ap.add_argument("--people-stride", type=int, default=3, help="人を検出するコマの間隔（既定 3）")
    ap.add_argument("--sides-only", action="store_true",
                    help="シャトルの検出はせず、出力先にある hits.csv から打った側だけ決め直す（people.csv がなければ人を検出する）")
    ap.add_argument("--kind", default=None, choices=list(DRILL_KINDS),
                    help="練習の種類（drive・push_receive・smash・smash_receive・clear・other。既定は agent/truth/drill_types.json）")
    ap.add_argument("--bench", action="store_true", help="動画のかわりに、合成の基礎打ちで打球の見つけ方を測る")
    ap.add_argument("--scenes", type=int, default=1)
    ap.add_argument("--score", type=Path, nargs="?", const=Path("outputs") / "drills", default=None,
                    help="解析のかわりに、出力先のフォルダ（既定 outputs/drills）の打球を、練習の動画の正解と比べる")
    ap.add_argument("--config", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.score is not None:
        print_scores(a.score)
        return
    cfg = load_config(a.config)
    if a.bench:
        for audio, r in synthetic_hits_benchmark(n_scenes=a.scenes, cfg=cfg).items():
            print(f"{'音あり' if audio else '音なし'}：再現率 {r['recall']:.3f}・適合率 {r['precision']:.3f}"
                  f"・時刻のずれ {r['mean_abs_dt_s']:.3f} 秒（{', '.join(f'{k} {v['recall']:.2f}/{v['precision']:.2f}' for k, v in r['by_kind'].items())}）")
        return
    if a.video is None:
        ap.error("動画か --bench を指定してください")
    out = a.out or Path("outputs") / "drills" / a.video.stem
    if not a.sides_only:
        tracknet, fallback = choose_tracknet(a.tracknet, a.detections, a.baseline_detector, cfg)
        info = detect(DrillDetectOptions(a.video, out, a.capture_fps, a.start, a.end, a.audio, not a.no_audio,
                                         tracknet, a.detections, a.tracknet_threshold, fallback, people_check=not a.people), cfg)
        print(f"打球 {info['n_hits']} 本（1 分あたり {info['hits_per_min']}）、{info['elapsed_s']:.0f} 秒")
    if a.people or a.sides_only:
        if a.people or not (out / DRILL_PEOPLE_FILE).exists():
            detect_video_people(a.video, out, cfg, a.people_stride, a.start, a.end, a.capture_fps)
        s_info = sides_for_dir(out)
        print(f"打った側 {s_info['n_sided']} / {s_info['n_hits']} 本（手前・左 {s_info.get('by_side', {}).get('h', 0)}・"
              f"奥・右 {s_info.get('by_side', {}).get('o', 0)}）")
    seg = segments_for_dir(out)
    from smash_speed import drill_user
    if drill_user.apply(out):
        seg = pd.read_csv(out / SEGMENTS_FILE)
        print("前に画面で直した所（打った側・打った球）は、直したとおりにしました")
    print(f"続いた打ち合い {len(seg)} 回" + (f"（本数のまん中の値 {float(seg.n_hits.median()):.0f}・最長 {int(seg.n_hits.max())}）" if len(seg) else ""))
    stats = summarize_dir(out, a.kind, progress=lambda m: None)
    print(f"練習のまとめ：{out / STATS_FILE}・{out / 'report.html'}（{tempo_headline(stats['tempo'])}）"
          + ("。" + "。".join(stats["trend_words"]) if stats["trend_words"] else ""))


if __name__ == "__main__":
    import sys

    if (sys.stdout.encoding or "").lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    main()
