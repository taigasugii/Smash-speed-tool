"""基礎打ちの解析（コート合わせなし）。

コート合わせがなくても、画像の上のシャトルの検出・打球音・（あれば）人の枠だけで、打球の時刻は出せる。
このモジュールは、動画 1 本の全コマの検出と打球（G2a）。続く課題で、打った側（G3）・続いた打ち合いの区切り（G4）・
まとめ（G5）を足す。

出力（``<出力先>/``）：``detections.csv``（1 コマ 1 点に絞った検出）・``onsets.csv``（打球音の候補）・``hits.csv``（打球）・
``drill_detect.json``（件数と所要時間）。
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from smash_speed.errors import AnalysisError
from smash_speed.hits import Hit, find_hits, match_hits
from smash_speed.shot_list import (DETECTIONS_FILE, TRACKNET_THRESHOLD, ShotListOptions, TrackFilter, choose_tracknet,
                                   detect_all, hit_onsets, load_detections, one_per_frame, select_tracks,
                                   tracknet_detections, tracknet_hint)
from smash_speed.synth_drill import DrillOptions
from smash_speed.video_io import probe

HITS_FILE = "hits.csv"
ONSETS_FILE = "onsets.csv"
DETECT_INFO_FILE = "drill_detect.json"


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
}


def drill_hits(det: pd.DataFrame, fps: float, onsets: list[tuple[float, float]] | None, frame_size: tuple[int, int],
               **kw: Any) -> list[Hit]:
    """絞り込んだ検出と打球音から打球を見つける（``hits.find_hits``。コート合わせがないので、打った側は空欄）。

    練習は続けて打つので、``rally_gap_s`` は既定のまま。打った側をそろえる単位は G3 で決める。
    """
    base = dict(DRILL_HIT_KWARGS)
    if not onsets:
        del base["min_track_score"]   # 音がなければ軌道の変化だけが手がかりなので、しきい値を上げない
    return find_hits(det, fps, onsets, camera=None, frame_size=frame_size, **{**base, **kw})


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
        det = load_detections(det_path, meta, o.start_s, o.end_s)
    else:
        # 既定のモデルのファイルはあるのに、この PC で動かせないとき（torch も .onnx もない）は、書き出し方を出す（K1）
        hint = tracknet_hint(cfg)
        if hint:
            progress(f"[進行] {hint}")
        det = detect_all(meta, cfg, o.start_s, o.end_s, o.roi, exclusive=False, progress=progress)
    lap("shuttle_detect")
    det, tab = drill_tracks(det, meta.width)
    det.to_csv(out / DETECTIONS_FILE, index=False)
    n_vis = int(det.visible.sum())
    if n_vis < 5:
        raise AnalysisError("シャトルがほとんど見つかりませんでした。", ["シャトルが写っている動画かを確かめてください。"])
    progress(f"[進行] シャトルらしい軌道 {int(tab.selected.sum())} / {len(tab)} 本、見えたコマ {n_vis} / {len(det)}")
    lap("shuttle_tracks")

    hits = drill_hits(det, meta.capture_fps, onsets, (meta.width, meta.height))
    hits_table(hits).to_csv(out / HITS_FILE, index=False)
    lap("hits")
    t_lo = float(det.timestamp.min())
    minutes = max((float(det.timestamp.max()) - t_lo) / 60.0, 1e-9)
    info = {"video": str(o.video), "frame_size": [int(meta.width), int(meta.height)], "duration_s": round(minutes * 60.0, 2), "n_frames": int(len(det)),
            "n_visible": n_vis, "n_tracks": int(tab.selected.sum()), "n_onsets": None if onsets is None else len(onsets),
            "n_hits": len(hits), "hits_per_min": round(len(hits) / minutes, 2),
            "detector": "tracknet" if tracknet is not None else ("detections" if det_path is not None else "baseline"),
            "detector_note": note, "detector_hint": hint, "timings_s": timings, "elapsed_s": round(time.time() - t0, 2)}
    (out / DETECT_INFO_FILE).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    progress(f"[進行] 打球 {len(hits)} 本（1 分あたり {info['hits_per_min']}）")
    return info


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
    ap.add_argument("--bench", action="store_true", help="動画のかわりに、合成の基礎打ちで打球の見つけ方を測る")
    ap.add_argument("--scenes", type=int, default=1)
    ap.add_argument("--config", type=Path, default=None)
    a = ap.parse_args(argv)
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
                                         tracknet, a.detections, a.tracknet_threshold, fallback), cfg)
        print(f"打球 {info['n_hits']} 本（1 分あたり {info['hits_per_min']}）、{info['elapsed_s']:.0f} 秒")
    if a.people or a.sides_only:
        if a.people or not (out / DRILL_PEOPLE_FILE).exists():
            detect_video_people(a.video, out, cfg, a.people_stride, a.start, a.end, a.capture_fps)
        s_info = sides_for_dir(out)
        print(f"打った側 {s_info['n_sided']} / {s_info['n_hits']} 本（手前・左 {s_info.get('by_side', {}).get('h', 0)}・"
              f"奥・右 {s_info.get('by_side', {}).get('o', 0)}）")


if __name__ == "__main__":
    import sys

    if (sys.stdout.encoding or "").lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    main()
