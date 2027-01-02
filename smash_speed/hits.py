"""動画の中のすべての打球（打った時刻と打った側）を見つける。

2 つの手がかりを組み合わせる。

- 軌道の向きが変わる所（``track_breaks``）：シャトルの検出結果の点の列で、ある時刻の前の数点と後の数点に
  それぞれ 2 次式を当てはめ、その時刻での速度（画像上 [px/s]）の差が、検出位置のばらつきと速さから見て
  大きすぎる所を打球とする。打球のあと止まった（床に落ちた）所は除く。検出が長く途切れた所の前後で
  向きが変わっていれば、その間にも打球を置く。検出が始まった所（サーブ・画面に入った所）と、画面の端から
  出て戻ってきた所は弱い手がかり（音で確かめられたときだけ打球にする。音のない動画では検出の始まりだけ使う）。
- 打球音（``events.audio_onsets``）：時刻は正確だが、隣のコートの音・足音も拾う。

組み合わせ方（``find_hits``）：

- 軌道の変化の近く（``match_s`` 以内）に打球音があれば、時刻は打球音にする（いちばん確か）。
  音が届くまでの遅れは、音と軌道の両方がある打球の時刻の差の中央値から見積もって引く。
- 打球音のない軌道の変化は、変化が十分大きければ打球にする（音のない動画・音が埋もれた打球）。
- 軌道の変化と組にならなかった打球音は、近くにしきい値を 0.8 倍にして探した小さな変化があれば打球にする
  （遅いネット前の打ち合い）。それもなく、前後でシャトルが見えていて向きが変わっていなければ捨てる
  （隣のコートの音など）。シャトルが見えていなければ、ラリーの途中（前後 1 秒以内にシャトルが見えている）の
  強い音だけ打球にする（信頼度は低い）。

打った側は、打球から次の打球までにシャトルが画像上で動いた向きを、コートの x 軸（キャリブレーションの
カメラで投影した向き）と比べた票と、「1 ラリーの中ではふつう交互」という決まりから、いちばんありそうな並びを選ぶ。
カメラがなければ打った側は空欄。

選手の位置（``players.csv``。D1）があれば、打った時刻のシャトルから各側の選手の枠までの距離（``player_reach``）を使う。

- どちらの選手にも届かない所（枠の高さの ``max_reach`` 倍より遠い）の打球は捨てる（飛んでいる途中の向きの変化・
  ラリーの間に転がるシャトル・隣のコートのシャトルなど）。
- 片方の選手だけが届く所に ``same_reach_s`` より短い間に続けて出た 2 本は、同じ打球として 1 本にする。
- 近い方の選手を打った側の票に足す。
- 側を決めた後、同じ側が ``same_side_s`` より短い間に続けて打ったと出た 2 本は、確かでない方を捨てる
  （相手が打ち返す間がない。選手の位置がなくても行う）。

練習の動画 3 本と IMG_4397 80〜100 s（コマで決めた正解 70 本）で、再現率 0.943 → 0.929・適合率 0.611 → 0.833・
打った側 57/66 → 63/65（``agent/checks/check_real_hits.py``）。

``python -m smash_speed.hits --bench`` で、合成ラリー（``synth_rally``）での再現率・適合率を出す。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from smash_speed.camera import Camera
from smash_speed.shots import Shot, make_rallies


@dataclass
class Hit:
    """見つけた打球 1 つ。

    Attributes:
        t: 打った時刻 [s]（映像の時刻）
        side: 打った側 h | o | ""（分からない）
        method: 手がかり audio+track | track | track_gap | track_start | audio（``TrackBreak.kind`` を参照）
        score: 軌道の変化の大きさ（しきい値の何倍か。軌道の手がかりがなければ 0）
        audio_strength: 打球音の強さ（雑音比。音がなければ 0）
        confidence: 信頼度 0〜1
        t_track: 軌道から求めた時刻 [s]（なければ None）
        t_audio: 打球音の時刻 [s]（映像の時刻。音が届くまでの遅れを引く前。打球音を使っていなければ None）
    """

    t: float
    side: str = ""
    method: str = ""
    score: float = 0.0
    audio_strength: float = 0.0
    confidence: float = 0.0
    t_track: float | None = None
    t_audio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrackBreak:
    """軌道の向きが変わった所（打球の候補）。"""

    t: float            # 前後の 2 次式が最も近づく時刻 [s]
    score: float        # 速度の差 ÷ しきい値
    kind: str           # track（見えている所）| track_gap（途切れた所）| track_start（検出の始まり）
                        # | track_edge（画面の端から出入りした所）
    v_before: np.ndarray | None = None
    v_after: np.ndarray | None = None
    gap: tuple[float, float] | None = None   # track_gap：前の軌道の最後と次の軌道の最初に見えた時刻 [s]
    apex: bool = False   # track_gap：上がって下りる向きの変わり方で、前後が 1 本の 2 次式に乗る（打球のない頂点の見落としかもしれない）


# =============================================================================
# 軌道の向きが変わる所
# =============================================================================
def _visible_points(det: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    d = det[(det["visible"] > 0) & det["x_px"].notna() & det["y_px"].notna()]
    return d["timestamp"].to_numpy(float), d[["x_px", "y_px"]].to_numpy(float)


def _split_tracklets(t: np.ndarray, max_gap_s: float) -> list[np.ndarray]:
    """検出が ``max_gap_s`` より長く途切れた所で分けた、点の番号の列。"""
    if not len(t):
        return []
    cuts = np.flatnonzero(np.diff(t) > max_gap_s) + 1
    return np.split(np.arange(len(t)), cuts)


def _fit(t: np.ndarray, uv: np.ndarray, t_ref: float) -> np.ndarray:
    """``t - t_ref`` の多項式（4 点以上で 2 次、それより少なければ 1 次）の係数 (2, deg+1)。"""
    n = len(t)
    deg = 2 if n >= 4 else 1
    b = _time_basis(t, t_ref)
    if b is None:   # 同じ時刻の点が多く、式が 1 つに決まらない
        return np.array([np.polyfit(t - t_ref, uv[:, j], deg) for j in range(2)])
    m, s, s11, beta, gamma, p2, s22 = b
    c0, c1 = uv.sum(axis=0) / n, s @ uv / s11
    if deg == 1:
        return np.stack([c1, c0 - c1 * m], axis=1)
    c2 = p2 @ uv / s22
    # c0 + c1·s + c2·(s² - beta·s - gamma)、s = x - m を、x のべきに直す
    d1 = c1 - c2 * beta
    return np.stack([c2, d1 - 2.0 * c2 * m, c0 - c2 * gamma - d1 * m + c2 * m * m], axis=1)


def _time_basis(t: np.ndarray, t_ref: float) -> tuple | None:
    """``_fit`` の直交する多項式：1、``s``、``p2 = s² - beta·s - gamma``（``s = t - t_ref - m``、``m`` は平均）と、それぞれの 2 乗和。

    点は 3〜30 個ほどで何万回も呼ばれるので、汎用の最小二乗（``np.polyfit``）の代わりに使う（答えは丸めの誤差の範囲で同じ）。
    4 点より少なければ 1 次までで、``p2`` は None。式が 1 つに決まらなければ None。
    """
    n = len(t)
    x = t - t_ref
    m = float(x.sum()) / n
    s = x - m
    ss = s * s
    s11 = float(ss.sum())
    if not s11 > 1e-12:
        return None
    if n < 4:
        return m, s, s11, 0.0, 0.0, None, 0.0
    beta, gamma = float(ss @ s) / s11, s11 / n
    p2 = ss - beta * s - gamma
    s22 = float(p2 @ p2)
    if not s22 > 1e-10 * s11 * s11:
        return None
    return m, s, s11, beta, gamma, p2, s22


def _pos(c: np.ndarray, dt: float | np.ndarray) -> np.ndarray:
    dt = np.asarray(dt, float)[..., None]
    y = c[:, 0]
    for j in range(1, c.shape[1]):
        y = y * dt + c[:, j]
    return y


def _vel(c: np.ndarray, dt: float) -> np.ndarray:
    return c[:, 0].copy() if c.shape[1] == 2 else 2.0 * c[:, 0] * dt + c[:, 1]


def _vel_sigma(t: np.ndarray, t_eval: float, noise_px: float) -> float:
    """``_fit`` で求めた速度の、``t_eval`` での標準偏差 [px/s]（位置の誤差 ``noise_px`` の白色雑音として）。"""
    b = _time_basis(t, t_eval)
    if b is not None:
        m, _, s11, beta, _, p2, s22 = b
        var = 1.0 / s11 + (0.0 if p2 is None else (2.0 * m + beta) ** 2 / s22)   # 時刻 t_eval（s = -m）での p2 の傾きは -(2m + beta)
        return float(noise_px * np.sqrt(var))
    deg = 2 if len(t) >= 4 else 1
    A = np.vander(t - t_eval, deg + 1, increasing=True)
    cov = np.linalg.pinv(A.T @ A)
    return float(noise_px * np.sqrt(max(cov[1, 1], 0.0)))


def _crossing_time(cb: np.ndarray, ca: np.ndarray, ref_b: float, ref_a: float, lo: float, hi: float) -> float:
    """前の式（時刻の原点 ``ref_b``）と後の式（``ref_a``）が最も近づく時刻 [s]（``lo``〜``hi`` の間）。"""
    tt = np.linspace(lo, hi, 101)
    gap = np.linalg.norm(_pos(cb, tt - ref_b) - _pos(ca, tt - ref_a), axis=1)
    return float(tt[int(np.argmin(gap))])


def _intruder_mask(t: np.ndarray, uv: np.ndarray, fps: float, max_gap_s: float, k: int, thr_px: float,
                   max_run: int, min_points: int = 3, passes: int = 3, detour: float = 1.5) -> np.ndarray:
    """シャトルの軌道に紛れ込んだ別の物の点（打つ瞬間にシャトルが隠れ、振ったラケットの点が続きになった所など）を除く印
    （残す点が真）。

    ``max_run`` 点までの続いた点の前後 ``k`` 点ずつ（``min_points`` 点以上）に式を当てる。続いた点のどれもが前の式を延ばした所・
    後の式を延ばした所の両方から ``thr_px`` より離れ（片方に乗る点は、打つ前・打った後のシャトル）、前後の式もそれぞれの点に
    ``thr_px`` の半分以内で合い、前後の式が交わる所で ``thr_px`` の 2 倍以内に近づく（シャトルは続いて飛ぶ）なら、別の物の点として除く。
    ただし、前の最後の点から続いた点を通って後の最初の点まで行く道のりが、まっすぐ行く長さ（+ ``thr_px``）の ``detour`` 倍より
    短ければ残す（回り道をしていない。実動画の、打った直後に急に遅くなるスマッシュの点を除いてしまった）。
    """
    keep = np.ones(len(t), bool)
    for _ in range(passes):
        idx = np.flatnonzero(keep)
        tt, pp = t[idx], uv[idx]
        cands: list[tuple[float, int, int]] = []
        for tr in _split_tracklets(tt, max_gap_s):
            n = len(tr)
            for i in range(min_points, n - min_points):
                for m in range(1, max_run + 1):
                    if i + m > n - min_points:
                        break
                    i0, i1 = tr[i - 1], tr[i + m]
                    if tt[i1] - tt[i0] > (m + 2.5) / fps:
                        break   # 途切れを含む
                    b = tr[max(0, i - k):i]
                    a = tr[i + m:min(n, i + m + k)]
                    cb, ca = _fit(tt[b], pp[b], tt[i0]), _fit(tt[a], pp[a], tt[i1])
                    if (np.max(np.linalg.norm(_pos(cb, tt[b] - tt[i0]) - pp[b], axis=1)) > 0.5 * thr_px
                            or np.max(np.linalg.norm(_pos(ca, tt[a] - tt[i1]) - pp[a], axis=1)) > 0.5 * thr_px):
                        continue
                    tc = _crossing_time(cb, ca, tt[i0], tt[i1], tt[i0], tt[i1])
                    if np.linalg.norm(_pos(cb, tc - tt[i0]) - _pos(ca, tc - tt[i1])) > 2.0 * thr_px:
                        continue
                    run = tr[i:i + m]
                    path = pp[np.r_[i0, run, i1]]
                    if (np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))
                            < detour * (np.linalg.norm(pp[i1] - pp[i0]) + thr_px)):
                        continue   # 前後の点をほぼまっすぐにつなぐ（打った直後に急に遅くなるシャトルなど。式を延ばした所から離れても、シャトル）
                    d = float(np.min(np.minimum(np.linalg.norm(_pos(cb, tt[run] - tt[i0]) - pp[run], axis=1),
                                                np.linalg.norm(_pos(ca, tt[run] - tt[i1]) - pp[run], axis=1))))
                    if d > thr_px:
                        cands.append((d, int(run[0]), m))
        if not cands:
            break
        taken = np.zeros(len(tt), bool)
        for d, r0, m in sorted(cands, reverse=True):
            # 重なる候補は、離れ方の大きいものだけ（除いた点の前後は、次の回で当て直す）
            lo, hi = max(0, r0 - k), min(len(tt), r0 + m + k)
            if taken[lo:hi].any():
                continue
            taken[lo:hi] = True
            keep[idx[r0:r0 + m]] = False
    return keep


def estimate_noise_px(t: np.ndarray, uv: np.ndarray, floor_px: float = 0.5) -> float:
    """検出位置のばらつき [px]：連続する点の 2 階差分の大きさの中央値から（打球の所の外れ値に強い）。"""
    if len(t) < 5:
        return 2.0
    # 検出漏れで間隔が違う所も混ぜてしまうが、中央値なのでほとんど影響しない
    d2 = uv[2:] - 2 * uv[1:-1] + uv[:-2]
    # 2 階差分の各成分の標準偏差は sqrt(6)·σ。中央値 / 0.6745 で標準偏差にする
    s = np.median(np.abs(d2), axis=0) / 0.6745 / np.sqrt(6)
    return float(max(floor_px, np.mean(s)))


def track_breaks(det: pd.DataFrame, fps: float, window_s: float = 0.1, min_points: int = 3,
                 min_window_points: int = 3, max_points: int = 30, max_gap_s: float = 0.25,
                 k_sigma: float = 4.0, rel: float = 0.5, still_px_s: float = 60.0, min_interval_s: float = 0.25,
                 noise_px: float | None = None, frame_size: tuple[int, int] | None = None,
                 edge_margin: float = 0.02, threshold_scale: float = 1.0, apex_rms_px: float = 3.0,
                 intruder_px: float = 0.0, intruder_sigma: float = 8.0, intruder_run: int = 4,
                 intruder_points: int = 4, gap_windows_s: tuple[float, ...] = ()) -> list[TrackBreak]:
    """シャトルの検出結果から、軌道の向きが変わった所（打球の候補）を見つける。

    Args:
        det: 検出結果（列 ``timestamp, x_px, y_px, visible``）
        fps: フレームレート [Hz]
        window_s: 前後それぞれに使う時間の長さ [s]（点の数は ``min_window_points``〜``max_points``）
        min_points: 打球の前後それぞれに要る点の数
        max_gap_s: 検出がこれより長く途切れたら、軌道を分ける [s]
        k_sigma: しきい値（速度の差が、速度の誤差の何倍を超えたら打球か）
        rel: しきい値（速度の差が、前後の速さの大きい方の何倍を超えたら打球か）
        still_px_s: 打球のあとの速さがこれより遅ければ、止まった（床に落ちた）とみなして除く [px/s]
        min_interval_s: これより近い候補は、変化の大きい方だけ残す [s]
        noise_px: 検出位置のばらつき [px]（省略時は検出結果から見積もる）
        frame_size: 画像の大きさ (幅, 高さ) [px]。与えると、画面の端から出入りした所（高いロブなど）は
            打球ではなく ``track_edge``（音で確かめられたときだけ打球にする弱い手がかり）にする
        edge_margin: 画面の端とみなす幅（画像の長い辺に対する割合）
        threshold_scale: しきい値に掛ける値（打球音の近くで小さな変化を探すときは 1 より小さくする）
        apex_rms_px: 途切れた所の前後を 1 本の 2 次式で当てた残差がこれ（か位置のばらつきの 6 倍）以下なら、
            ``apex``（頂点の見落としかもしれない）の印を付ける [px]
        intruder_px: 0 より大きければ、先に軌道に紛れ込んだ別の物の点を除く（``_intruder_mask``。しきい値はこれと
            位置のばらつきの ``intruder_sigma`` 倍の大きい方 [px]、続いた点は ``intruder_run`` 点まで、前後の式は ``intruder_points`` 点ずつ）
        gap_windows_s: 途切れた所の打球の時刻を、前後それぞれこれだけの時間の点（fps を掛けた数）の式でも求め、交わる時刻で前後の式が
            いちばん近づくものにする [s]（``_closest_crossing``）。空なら前後 ``window_s`` の点の式だけ

    Returns:
        時刻の順の ``TrackBreak``。score はしきい値の何倍か（1 以上）
    """
    t, uv = _visible_points(det)
    if noise_px is None:
        noise_px = estimate_noise_px(t, uv)
    if intruder_px > 0 and len(t):
        keep = _intruder_mask(t, uv, fps, max_gap_s, max(intruder_points, min_points),
                              max(intruder_px, intruder_sigma * noise_px), intruder_run, min_points)
        t, uv = t[keep], uv[keep]
    # 低 fps でも前後それぞれ ``min_window_points`` 点以上（2 次式）。1 次式にすると、減速の速い打球の直後を
    # 打球と間違える。点が少ない 2 次式は速度のばらつきが大きく、遅いネットの打球を見落とす
    k = int(np.clip(round(window_s * fps), max(min_points, min_window_points), max_points))
    out: list[TrackBreak] = []
    tracks = _split_tracklets(t, max_gap_s)

    def at_edge(idx: np.ndarray, forward: bool) -> bool:
        """軌道の終わり（forward）・始まりを 2 コマ先（前）まで延ばすと、画面の端に掛かるか。"""
        if frame_size is None:
            return False
        sel = idx[-k:] if forward else idx[:k]
        t_ref = t[sel[-1]] if forward else t[sel[0]]
        c = _fit(t[sel], uv[sel], t_ref)
        p = _pos(c, (2.0 if forward else -2.0) / fps)
        m = edge_margin * max(frame_size)
        return bool(p[0] < m or p[0] > frame_size[0] - m or p[1] < m or p[1] > frame_size[1] - m)

    for n_tr, idx in enumerate(tracks):
        tt, pp = t[idx], uv[idx]
        if len(tt) < min_points:
            continue
        # 検出の始まり（前の軌道から長く途切れたか、最初の軌道）
        if n_tr == 0 or tt[0] - t[tracks[n_tr - 1][-1]] > max_gap_s:
            ca = _fit(tt[:k], pp[:k], tt[0])
            kind = "track_edge" if at_edge(idx, forward=False) else "track_start"
            out.append(TrackBreak(float(tt[0]), 1.0, kind, None, _vel(ca, 0.0)))
        cand: list[tuple[TrackBreak, int]] = []
        for j in range(min_points - 1, len(tt) - min_points):
            b = slice(max(0, j + 1 - k), j + 1)
            a = slice(j + 1, min(len(tt), j + 1 + k))
            tm = 0.5 * (tt[j] + tt[j + 1])
            cb, ca = _fit(tt[b], pp[b], tm), _fit(tt[a], pp[a], tm)
            vb, va = _vel(cb, 0.0), _vel(ca, 0.0)
            jump = float(np.linalg.norm(va - vb))
            sig = np.hypot(_vel_sigma(tt[b], tm, noise_px), _vel_sigma(tt[a], tm, noise_px))
            thr = threshold_scale * max(k_sigma * sig, rel * max(np.linalg.norm(va), np.linalg.norm(vb)))
            if jump <= thr or np.linalg.norm(va) < still_px_s:
                continue
            cand.append((TrackBreak(float(tm), jump / thr, "track", vb, va), j))
        kept = _keep_strongest([c for c, _ in cand], min_interval_s)
        for c, j in cand:
            if any(c is kc for kc in kept):
                c.t = _refine_split(tt, pp, j, k, min_points)
        # 時刻を決め直すと近づくことがあるので、もう一度間引く
        out += _keep_strongest(kept, min_interval_s)
    # 途切れた所：前の軌道の終わりと次の軌道の始まりで向きが変わっていれば、その間に打球があった
    for prev, nxt in zip(tracks[:-1], tracks[1:]):
        if len(prev) < min_points or len(nxt) < min_points:
            continue
        t0, t1 = t[prev[-1]], t[nxt[0]]
        if t1 - t0 > 4 * max_gap_s:
            continue
        pb, pa = prev[-k:], nxt[:k]
        cb, ca = _fit(t[pb], uv[pb], t0), _fit(t[pa], uv[pa], t1)
        vb, va = _vel(cb, 0.0), _vel(ca, 0.0)
        cos = float(vb @ va / (np.linalg.norm(vb) * np.linalg.norm(va) + 1e-9))
        # 画面の外に出て戻ってきた所は、向きが変わって見えても打球とは限らない（弱い手がかりにする）
        edge = at_edge(prev, forward=True) and at_edge(nxt, forward=False)
        if (cos < 0.0 or edge) and np.linalg.norm(va) >= still_px_s:
            tc = _crossing_time(cb, ca, t0, t1, t0, t1)
            if gap_windows_s:
                tc = _closest_crossing(t, uv, prev, nxt, cb, ca, tc,
                                       [max(k + 1, int(round(w * fps))) for w in gap_windows_s], 2.0 * max(gap_windows_s))
            # 「検出の始まり」として入れた所を、途切れた所の打球に置き換える
            out = [b for b in out if not (b.kind in ("track_start", "track_edge") and abs(b.t - t1) < 1e-9)]
            # 頂点の近くで遅くなったシャトルを見落とすと、上がる所と下りる所で向きが逆に見える（ネット・高いロブ）
            apex = False
            if vb[1] < 0.0 < va[1] and vb[0] * va[0] > 0.0:
                both = np.concatenate([pb, pa])
                c1 = _fit(t[both], uv[both], t0)
                rms = float(np.sqrt(np.mean(np.sum((_pos(c1, t[both] - t0) - uv[both]) ** 2, axis=1))))
                apex = rms <= max(apex_rms_px, 6.0 * noise_px)
            out.append(TrackBreak(tc, 1.0 - cos, "track_edge" if edge else "track_gap", vb, va, (float(t0), float(t1)),
                                  apex))
    return sorted(out, key=lambda b: b.t)


def _closest_crossing(t: np.ndarray, uv: np.ndarray, prev: np.ndarray, nxt: np.ndarray, cb: np.ndarray, ca: np.ndarray,
                      tc: float, gap_points: list[int], window_s: float) -> float:
    """途切れた所の前後の式を、点の数 ``gap_points`` でも当て直し、交わる時刻で前後の式がいちばん近づくものの交わる時刻 [s]。

    前後 ``k`` 点ずつの式（``cb``・``ca``、交わる時刻 ``tc``）と比べる。点は途切れの前後 ``window_s`` 以内だけ使い、足りなければその数は使わない。
    打った直後のシャトルは空気で急に遅くなるので、後の少ない点の式（30 fps では 3 点の 1 次式）を前へ延ばすと打った所まで届かず、
    前後の式が交わらないまま、見えない間の始めがいちばん近い時刻になる（雑音を足した合成の角の低いカメラで、正解より 0.08 秒早い。S75）。
    """
    t0, t1 = t[prev[-1]], t[nxt[0]]

    def dist(c1: np.ndarray, c2: np.ndarray, x: float) -> float:
        return float(np.linalg.norm(_pos(c1, x - t0) - _pos(c2, x - t1)))

    best_d, best_t = dist(cb, ca, tc), tc
    pb_all = prev[t[prev] >= t0 - window_s]
    pa_all = nxt[t[nxt] <= t1 + window_s]
    for n in gap_points:
        pb, pa = pb_all[-n:], pa_all[:n]
        if len(pb) < n or len(pa) < n:
            continue
        c1, c2 = _fit(t[pb], uv[pb], t0), _fit(t[pa], uv[pa], t1)
        x = _crossing_time(c1, c2, t0, t1, t0, t1)
        d = dist(c1, c2, x)
        if d < best_d:
            best_d, best_t = d, x
    return best_t


def _refine_split(tt: np.ndarray, pp: np.ndarray, j: int, k: int, min_points: int, extra: int = 3) -> float:
    """候補 ``j``（点 j と j+1 の間）の前後 ``k + extra`` 点の範囲を 2 つに分けて 2 次式を当てはめ、
    残差がいちばん小さい分け目の間で、前後の式が最も近づく時刻を打球の時刻にする
    （速度の差が最大の所は、窓が長いと打球から少しずれる）。"""
    lo, hi = max(0, j - k - extra), min(len(tt), j + k + extra + 2)
    best, best_s = np.inf, j
    for s in range(lo + min_points - 1, hi - min_points):
        sse, dof = 0.0, 0
        for sl in (slice(lo, s + 1), slice(s + 1, hi)):
            c = _fit(tt[sl], pp[sl], tt[s])
            sse += float(np.sum((_pos(c, tt[sl] - tt[s]) - pp[sl]) ** 2))
            dof += 2 * (sl.stop - sl.start - c.shape[1])
        sse /= max(dof, 1)  # 自由度で割った残差の分散（式の次数が違う分け目どうしを比べる）
        if sse < best:
            best, best_s = sse, s
    s = best_s
    b, a = slice(max(lo, s + 1 - k), s + 1), slice(s + 1, min(hi, s + 1 + k))
    cb, ca = _fit(tt[b], pp[b], tt[s]), _fit(tt[a], pp[a], tt[s])
    return _crossing_time(cb, ca, tt[s], tt[s], tt[s], tt[s + 1])


def _apex_turn(b: TrackBreak) -> bool:
    """向きの変化の前は上がり・後は下がり、横の向きは変わっていない（上げた球の頂点の形）か。"""
    if b.v_before is None or b.v_after is None:
        return False
    return bool(b.v_before[1] < 0 < b.v_after[1] and b.v_before[0] * b.v_after[0] > 0)


def _fall_turn(b: TrackBreak) -> bool:
    """向きの変化が、重さと空気で落ちていくだけの曲がり方か：頂点の形（``_apex_turn``）か、横の向きは変わらずに横の速さが
    増えず、画面の下向きの速さが増える（遠くへ飛んだ球が落ちていく所。S79）。"""
    if b.v_before is None or b.v_after is None:
        return False
    (xa, ya), (xb, yb) = b.v_before, b.v_after
    return _apex_turn(b) or bool(xa * xb > 0 and abs(xb) <= abs(xa) and yb > ya)


def _speedup(b: TrackBreak) -> float:
    """向きの変化の後の画面の上の速さが、前の何倍か（速さがなければ 0）。"""
    if b.v_before is None or b.v_after is None:
        return 0.0
    n = float(np.linalg.norm(b.v_before))
    return float(np.linalg.norm(b.v_after)) / n if n > 0 else 0.0


def _turn_deg(b: TrackBreak) -> float:
    """向きの変化の前後の速さの向きのなす角 [度]（速さがなければ 0）。"""
    if b.v_before is None or b.v_after is None:
        return 0.0
    va, vb = np.asarray(b.v_before, float), np.asarray(b.v_after, float)
    n = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.degrees(np.arccos(np.clip(va @ vb / n, -1.0, 1.0)))) if n > 0 else 0.0


def _smooth_through(t: np.ndarray, uv: np.ndarray, t0: float, k: int, fps: float, max_rms_px: float) -> bool:
    """``t0`` の前後 ``k`` 点ずつ（途切れのない所だけ）を 1 本の 2 次式で当てたずれ（RMS）が ``max_rms_px`` 以下か
    （向きが変わらず、なめらかに飛んでいる途中。上がって下りる頂点など）。点が足りない・途切れを含むなら偽。"""
    i = int(np.searchsorted(t, t0))
    if i - k < 0 or i + k > len(t):
        return False
    tt, pp = t[i - k:i + k], uv[i - k:i + k]
    if tt[-1] - tt[0] > (2 * k + 2) / fps:
        return False
    c = _fit(tt, pp, t0)
    return float(np.sqrt(np.mean(np.sum((_pos(c, tt - t0) - pp) ** 2, axis=1)))) <= max_rms_px


def _keep_strongest(cands: list[TrackBreak], min_interval_s: float) -> list[TrackBreak]:
    """``min_interval_s`` 以内に並んだ候補から、変化の大きいものだけを残す。"""
    keep: list[TrackBreak] = []
    for c in sorted(cands, key=lambda c: -c.score):
        if all(abs(c.t - k.t) >= min_interval_s for k in keep):
            keep.append(c)
    return sorted(keep, key=lambda c: c.t)


# =============================================================================
# 打球音と組み合わせる
# =============================================================================
def _audio_lag(hits: list[Hit], match_s: float, min_pairs: int, skip: set[int]) -> float | None:
    """音と軌道の両方がある打球の時刻の差の中央値（音の遅れ）[s]。``min_pairs`` 本より少なければ None。``skip``：使わない打球（id）。"""
    pairs = [h.t - h.t_track for h in hits if h.method == "audio+track" and h.t_track is not None
             and h.score >= 1.0 and abs(h.t - h.t_track) <= match_s and id(h) not in skip]
    return float(np.median(pairs)) if len(pairs) >= min_pairs else None


def find_hits(det: pd.DataFrame | None, fps: float, onsets: list[tuple[float, float]] | None = None,
              camera: Camera | None = None, av_offset_s: float = 0.0, match_s: float = 0.08,
              min_track_score: float = 1.2, min_audio_strength: float = 30.0, quiet_window_s: float = 0.1,
              rally_window_s: float = 1.0,
              rally_gap_s: float = 3.0, min_lag_pairs: int = 3, lag_tol_s: float = 0.03, weak_scale: float = 0.8,
              audio_before_start: bool = True,
              players: pd.DataFrame | None = None, max_reach: float = 0.8, reach_window_s: float = 0.1,
              same_side_s: float = 0.6, same_reach_s: float = 0.3, unseen_score: float = 1.0, far_score: float = 2.0, rally_both_sides: bool = True,
              wide_match_s: float = 0.2, weak_min_ratio: float = 0.9, smooth_noise: float = 1.0,
              landed_gap_s: float = 0.3, landed_after_s: float = 0.5, landed_audio: float = 1.5,
              landed_edge: float = 0.05, end_audio_s: float = 0.8, intruder_px: float = 20.0,
              start_match_s: float = 0.15, quiet_smooth_score: float = 2.0, end_gap_s: float = 0.3,
              weak_time_tol_s: float = 0.02, weak_time_min_fps: float = 50.0, weak_interval_s: float = 0.1,
              wide_smooth: float = 2.0, gap_click_s: float = 0.15, wide_min_ratio: float = 0.9,
              gap_windows_s: tuple[float, ...] = (0.133, 0.167, 0.2, 0.267), smooth_turn_deg: float = 45.0,
              quiet_serve_max_s: float = 1.0, quiet_serve_min_s: float = 0.35, quiet_serve_prev_s: float = 1.5,
              quiet_serve_up: float = 0.0, quiet_serve_lead_s: float = 0.05, quiet_fall_score: float = 2.0,
              quiet_fall_speedup: float = 2.8, edge_apex: bool = True,
              **break_kw) -> list[Hit]:
    """打球の時刻と打った側を出す。

    Args:
        det: シャトルの検出結果（列 ``timestamp, x_px, y_px, visible``）。なければ打球音だけで決める
        fps: フレームレート [Hz]
        onsets: ``audio_onsets`` の結果（音声の時刻 [s]、強さ）。なければ軌道だけで決める
        camera: キャリブレーションのカメラ（打った側を決めるのに使う。なければ側は空欄）
        av_offset_s: 映像の時刻 = 音声の時刻 + av_offset_s
        match_s: 打球音と軌道の変化を同じ打球とみなす時刻の差 [s]（音が届くまでの遅れを含む）
        min_track_score: 打球音のない軌道の変化を打球にする、変化の大きさ（しきい値の何倍か）。
            途切れた所（track_gap）は大きさによらず打球にするが、音のある動画で、見えない間（前後 ``match_s``）に打球音がなく、
            ``TrackBreak.apex``（上がって下りる 1 本の軌道に乗る）なら打球にしない
        min_audio_strength: シャトルが見えていない所の打球音を打球にする、音の強さ（雑音比）
        quiet_window_s: 打球音の前後これだけの間シャトルが見えていて変化がなければ、その音を捨てる [s]
        rally_window_s: 軌道の変化のない打球音は、前後それぞれこれだけの間にシャトルが見えていなければ捨てる [s]
        rally_gap_s: 打球の間がこれより空いたら別のラリー（打った側を交互にそろえる単位）[s]
        min_lag_pairs: 音の遅れを見積もるのに要る、音と軌道の両方がある打球の数（足りなければ遅れは 0）
        lag_tol_s: 遅れを引いた音の時刻と軌道の時刻がこれより離れていたら、軌道の時刻を使う [s]
        weak_scale: 軌道の変化と組にならなかった打球音の近くでは、しきい値をこの倍まで下げて変化を探す
        audio_before_start: 検出の始まり（打つ前の軌道が見えていない打球。サーブ・画面の外から入ってきた打球）と組になった
            打球音は、軌道の時刻より前なら、離れていても音の時刻のままにし、音の遅れの見積もりにも使わない
            （始まりの時刻は最初に見えたコマで、打った時刻より遅い。偽なら、ほかの打球と同じに軌道の時刻にする）
        players: 選手の位置（``players.csv`` の形。列 ``t, side, x0, y0, x1, y1``）。あれば、打った時刻にシャトルが
            どちらの選手の枠からも ``max_reach`` より離れている打球を捨て、近い方の選手を打った側の票に足す
        max_reach: 選手の枠からシャトルまでの距離の上限（枠の高さを単位。ラケットを伸ばして届く所）
        reach_window_s: 打った時刻の前後これだけの間のシャトルの点で、選手の枠までの距離を測る [s]
        same_side_s: 同じ側が続けて打ったと出た 2 本の間がこれより短ければ（相手が打ち返す間がない）、
            確かでない方を捨てる [s]。0 なら捨てない
        same_reach_s: 片方の側の選手だけが届く所に続けて出た 2 本の間がこれより短ければ、同じ打球として
            確かでない方を捨てる [s]（相手の打球なら、シャトルがネットを越えるのに最短でもこれくらいかかる。
            選手の近くの別の物の軌道で届く側を間違えることがあるので、``same_side_s`` より短くする）
        unseen_score: 片方の側の選手しか枠がないとき（打つ所が画面の外・追跡の見落とし）は、打球音とそろった軌道の変化が
            これ以上の打球を、``max_reach`` より離れていても残す（枠のない側の人が打ったかもしれない）
        far_score: 両側の枠があっても、打球音とそろった軌道の変化がこれ以上の打球は残す（選手の追跡の方が別の人・別の場所を
            指していることがある）
        rally_both_sides: 偽なら、軌道の変化のない打球音は、前後どちらかにシャトルが見えていれば打球にする
            （基礎打ちの、続いた打ち合いの最初と最後の打球は、片側にシャトルが見えない）
        wide_match_s: 組にならなかった強い打球音（``min_audio_strength`` 以上）のこれだけ以内に、音のない向きの変化の打球があれば、
            同じ打球として音の時刻にする [s]（振ったラケットの点が軌道につながって、向きの変化がずれた所）。``match_s`` 以下なら使わない
        weak_min_ratio: 軌道の変化と組にならなかった打球音の近くの小さな向きの変化（``weak_scale``）を打球にするのは、音の強さが
            軌道の変化と組になった打球音の強さの中央値のこの倍以上のときだけ（隣のコートの音・足音などの弱い音と、飛んでいる途中の
            小さな揺れが組になるのを除く。組になった打球音が ``min_lag_pairs`` 本より少なければ使わない）。0 なら強さによらない
        weak_time_tol_s: それより弱い音でも、音の遅れを引いた時刻がその向きの変化とこれだけしか離れていなければ打球にする [s]
            （ネット前などの柔らかい打球）。``weak_time_min_fps`` 以上の動画だけ。0 なら使わない
        weak_time_min_fps: ``weak_time_tol_s`` を使う、いちばん低い撮影 fps。30 fps では、飛んでいる途中の揺れの時刻もたまたま合う
        smooth_noise: 打球音があるから打球にする小さな向きの変化（``min_track_score`` 未満・``weak_scale`` の変化）は、前後の点
            （``track_breaks`` の窓と同じ数ずつ）を 1 本の 2 次式で当てたずれが、検出位置のばらつきのこの倍以下なら打球にしない
            （なめらかに飛んでいる途中の頂点と、そのとき鳴った別の音の組。S57）。0 なら使わない
        landed_gap_s: 軌道の変化のない打球音のうち、直前に落ちながら写っていたシャトルが音のこれだけ前に消え、直後
            ``landed_after_s`` の間も写らないものは、床に落ちた後の音（拾う・相手に球を渡す）として打球にしない [s]。
            音が軌道の変化と組になった打球音の強さの中央値の ``landed_audio`` 倍以上のときと、最後に写った所が画像の端から
            ``landed_edge``（長い辺の割合）以内のとき（画面の外で打った球）は打球にする。組になった打球音が ``min_lag_pairs`` 本より
            少ないか、0 なら使わない。``rally_both_sides`` が偽（基礎打ち）でも使わない（基礎打ちは ``drill.drop_weak_hits`` に
            同じ決まりがあり、ここで外すと打ち合いの終わりの打球が減った）（S61。IMG_5109_1 の 9.53 秒）
        end_audio_s: シャトルが見えない間の音だけの打球は、その前 ``end_audio_s`` 以内に、シャトルが（画像の端でない所で）
            消えたコマと ``match_s`` 以内で重なる組になっていない音があり、次に写った所が画像の端から ``landed_edge`` 以内（画面の外から
            入ってきた）なら、その音の時刻にする [s]（打ってすぐ画面の外へ出た球で、打った所の音が ``min_audio_strength`` より弱く、
            見えない間の別の音で打球が出ていた。S62。IMG_5109_2 の 0.34 秒）。画面の中ほどでまた写ったときは、見落とし・隠れただけで
            後の音が打球のことがある（雑音を足した合成）ので使わない。``rally_both_sides`` が偽（基礎打ち）でも使わない
            （``check_drill_segments_normal`` のとぎれの適合率が 0.662 → 0.627 に下がった）。0 なら使わない
        intruder_px: 向きの変化を探す前に、軌道に紛れ込んだ別の物の点（前後どちらの式からもこれ [px]（か位置のばらつきの 8 倍）より
            離れて回り道をする 4 点まで。打つ瞬間にシャトルが隠れ、振ったラケットの点が続きになった所）を除く（``track_breaks`` の
            同じ名前の引数）。雑音を足した合成の角の低いカメラで、向きの変化が打球から 0.05〜0.14 秒ずれた打球が多かった（S63）。
            ``rally_both_sides`` が偽（基礎打ち）では使わない（``check_drill_segments_normal`` の打ち合いが 0.232 / 0.259 → 0.211 / 0.238 に下がった）。0 なら除かない
        start_match_s: 検出の始まり・画面の端から入った所（``audio_before_start`` が真のとき）は、``min_audio_strength`` 以上の打球音なら
            始まりのこれだけ前まで組にする [s]（サーブで打った直後のシャトルが体に隠れ、始まりが音より 0.085 秒遅れて組にならず、
            音も「前の 1 秒にシャトルが見えていない」で捨てられていた。S65。IMG_5109_1 の 1.28 秒）。弱い音は ``match_s`` のまま
            （画面の上から落ちてきた球の始まりと、その前の別の音が組になる。IMG_5109 の 6.77 秒）
        quiet_smooth_score: 音のない向きの変化でこれより小さいもの（しきい値の何倍か）は、上がって下がる頂点の形（横の向きはそのまま）で、
            ``smooth_noise`` と同じに前後の点が 1 本の 2 次式に乗れば打球にしない（高く上げた球の頂点。S65。IMG_5109_1 の 17.53 秒）。0 なら使わない
        end_gap_s: 軌道の変化のない打球音のうち、動いていたシャトルが音の ``match_s`` 以内に画像の端でない所で消え、その後これだけの間
            写らないもの（軌道の終わりと重なる音。打った直後に隠れた・画面の外へ出た球）は、``min_audio_strength`` 以上なら後にシャトルが
            写らなくても、それより弱くても後 ``rally_window_s`` 以内に画面の中ほどでまた写れば（端から入ってきたときは ``end_audio_s`` の決まり）打球にする [s]（S69。IMG_4397 の 87.58 秒、IMG_5109 の 6.43 秒。
            床に落ちた音は弱く、その後しばらく写らない）。``rally_both_sides`` が偽（基礎打ち）では使わない。0 なら使わない
        weak_interval_s: 組にならなかった打球音の近くで小さな向きの変化を探し直すときは、これより近い候補まで残す [s]
            （``track_breaks`` の ``min_interval_s`` 0.25 のままだと、打ち返した 0.2 秒ほど後に、次の打球やラケットの点でもっと大きな変化があると
            消えていた。S70。雑音を足した合成の角の低いカメラのスマッシュ）。``rally_both_sides`` が偽（基礎打ち）では使わない。0 なら前と同じ
        wide_smooth: ``wide_match_s`` で音のない向きの変化を音の時刻へ動かすのは、音の時刻（音の遅れを引く）の前後の点が、1 本の 2 次式から
            位置のばらつきのこの倍より外れるときだけ（シャトルがなめらかに飛んでいる所で鳴った足音などに、打球が 0.2 秒近く前へずれていた。
            S70）。``rally_both_sides`` が偽（基礎打ち）では使わない。0 なら使わない
        wide_min_ratio: ``wide_match_s`` で音の時刻にする音は、``min_audio_strength`` より弱くても、軌道の変化と組になった打球音の強さの
            中央値のこの倍以上ならよい（打球音が全体に弱い動画で、ラケットの点でずれた向きの変化が、雑音比 20〜30 の打球音と組にならず
            外れていた。S76。雑音を足した合成の乱数 0〜3 で 7 本。組になった打球音が ``min_lag_pairs`` 本より少なければ使わない）。0 なら強い音だけ
        gap_click_s: 頂点に見えない途切れた所の打球も、見えない間の強い打球音（``min_audio_strength`` 以上）が前後の式の交わる時刻から
            これだけ以内にあれば、同じ打球として音の時刻にする [s]（交わる時刻が ``match_s`` より離れて組にならず、途切れの打球と音だけの
            打球の 2 本になっていた。S73。雑音を足した合成の角の低いカメラ）。0 なら頂点に見える途切れだけ（S44）
        gap_windows_s: 途切れた所の打球の時刻を、前後それぞれこれだけの時間の点の式でも求め、前後の式がいちばん近づくものにする [s]
            （``track_breaks`` の同じ名前の引数。打った直後に急に遅くなるシャトルを 3 点の 1 次式で延ばすと打った所に届かず、時刻が見えない間の
            始めに寄って正解より 0.07〜0.1 秒早かった。S75。雑音を足した合成の角の低いカメラ）。``rally_both_sides`` が偽（基礎打ち）では
            使わない（``check_drill_segments_normal`` の打ち合いが 0.389 / 0.487 → 0.379 / 0.474 に下がった）。空なら前と同じ
        smooth_turn_deg: 組にならなかった打球音が ``weak_min_ratio`` の強さ以上なら、その近くの小さな向きの変化は、前後の速さの向きが
            これ [度] 以上変わり、落ちていくだけの曲がり方（``_fall_turn``。頂点の形か、横の向きは同じで横の速さが増えず下向きが増える）で
            なければ、``smooth_noise`` の 2 次式に乗っても打球にする（後ろの高いカメラで、
            遅く来た球をカメラの向きに打ち返した所は、画面の上の動きが小さく 1 本の 2 次式に乗り、強い打球音が捨てられていた。S77。
            実動画の頂点 IMG_5109_1 の 14.62 秒は 25 度。``check_hits`` の 30 fps 音ありの、遠くへ飛んだ球が落ちていく所の 47 度は
            落ちていく曲がり方で外す。S79）。0 なら使わない
        quiet_serve_max_s: 音のある動画で打球音と組にならなかった検出の始まり（``track_start``）は、シャトルが上へ（画面の上向きに
            速さの ``quiet_serve_up`` 倍より速く）飛び出し、前 ``quiet_serve_prev_s`` 秒に打球がなく、``quiet_serve_min_s``〜これ [s] 後に
            次の打球（相手の返球）があれば、最初に見えた時刻の ``quiet_serve_lead_s`` 前を打球にする（打球音の拾えなかったショートサーブ。
            雑音を足した合成の 4 つのカメラ × 乱数 0〜3 で 20 本。S78）。動画の最初のコマから写っていた始まり（撮り始める前から飛んでいた）と、
            ``rally_both_sides`` が偽（基礎打ち）では使わない。0 なら使わない
        quiet_serve_min_s: 同じ（次の打球までのいちばん短い間。サーブがネットを越えて相手が打つまで）[s]
        quiet_serve_prev_s: 同じ（ラリーの始まりとみなす、前に打球のない間）[s]
        quiet_serve_up: 同じ（上向きの速さの、速さに対する割合の下限）
        quiet_serve_lead_s: 同じ（打ってから最初に見えるまでの遅れ。合成で 0.03〜0.1 秒）[s]
        quiet_fall_score: 音のある動画で、音のない向きの変化でこれより小さいもの（しきい値の何倍か）は、落ちていくだけの曲がり方
            （``_fall_turn``）で、画面の上の速さが ``quiet_fall_speedup`` 倍以下（頂点の形なら速さによらない）なら打球にしない
            （上げた球が重さで曲がっていく所。雑音を足した合成の 4 つのカメラ × 乱数 0〜3 で、音のない向きの変化の打球のうちこの形は
            見つけすぎ 25 本・正しい打球 1 本で、後ろの高いカメラが 15 本。S80）。0 なら使わない
        quiet_fall_speedup: 同じ（打ち返した球は速さが 3〜4 倍になる。重さで曲がる所は 2.6 倍まで）
        edge_apex: 真なら、画面の外へ出て戻ってきた所（``track_edge``）で、前後が上がって下りる 1 本の軌道に乗るもの（``TrackBreak.apex``）は、
            近くに音があっても打球にしない（高く上げた球の頂点が画面の外に出ただけで、音は隣のコート・足音。雑音を足した合成の
            4 つのカメラ × 乱数 0〜3 で、この形の音と組になった打球は見つけすぎ 14 本・正しい打球 0 本。S81）
        **break_kw: ``track_breaks`` に渡す

    Returns:
        時刻の順の ``Hit``
    """
    if camera is not None:
        break_kw.setdefault("frame_size", (camera.width, camera.height))
    break_kw.setdefault("intruder_px", intruder_px if rally_both_sides else 0.0)
    break_kw.setdefault("gap_windows_s", gap_windows_s if rally_both_sides else ())
    if not rally_both_sides:
        weak_interval_s, wide_smooth = 0.0, 0.0
    breaks = track_breaks(det, fps, **break_kw) if det is not None else []
    audio = [(t + av_offset_s, s) for t, s in (onsets or [])]
    t_vis, uv_vis = _visible_points(det) if det is not None else (np.zeros(0), np.zeros((0, 2)))
    smooth_px = 0.0
    if smooth_noise > 0 and len(t_vis):
        nz = break_kw.get("noise_px")
        smooth_px = smooth_noise * (estimate_noise_px(t_vis, uv_vis) if nz is None else nz)
        k_win = int(np.clip(round(break_kw.get("window_s", 0.1) * fps),
                            max(break_kw.get("min_points", 3), break_kw.get("min_window_points", 3)),
                            break_kw.get("max_points", 30)))

    def smooth(b: TrackBreak) -> bool:
        """音がなければ打球にしない小さな向きの変化が、なめらかな飛行の途中か（``smooth_noise``）。"""
        return smooth_px > 0 and b.kind == "track" and _smooth_through(t_vis, uv_vis, b.t, k_win, fps, smooth_px)

    used: set[int] = set()
    hits: list[Hit] = []
    starts: set[int] = set()  # 検出の始まりと組になった打球（id）
    gaps: dict[int, tuple[float, float]] = {}  # 途切れた所と組になった打球（id）の、見えなかった間
    lone_gaps: dict[int, tuple[float, float]] = {}  # 打球音と組にならなかった、頂点に見える途切れた所の打球（id）の、見えなかった間
    gap_audio: set[int] = set()  # 途切れた所の打球で、見えない間の打球音の時刻にしたもの（id）
    near_gaps: set[int] = set()  # lone_gaps のうち頂点に見えないもの（交わる時刻の ``gap_click_s`` 以内の音とだけ組にする）
    quiet_starts: list[TrackBreak] = []  # 打球音と組にならなかった検出の始まり（音のないサーブの候補）
    for b in breaks:
        lo = start_match_s if b.kind in ("track_start", "track_edge") and audio_before_start else match_s
        near = [i for i, (ta, s) in enumerate(audio) if i not in used and -match_s <= ta - b.t <= match_s
                or (i not in used and s >= min_audio_strength and -lo <= ta - b.t < -match_s)]
        if near and b.score < min_track_score and smooth(b):
            continue   # 頂点などなめらかな飛行の途中で、近くで鳴った別の音と組になっただけ（IMG_5109_1 の 14.59 秒）
        if edge_apex and b.kind == "track_edge" and b.apex:
            continue   # 高く上げた球の頂点が画面の外に出ただけ（S81）
        if near:
            i = max(near, key=lambda i: (audio[i][1], -abs(audio[i][0] - b.t)))
            used.add(i)
            ta, s = audio[i]
            conf = 0.95 if b.kind in ("track", "track_gap") else 0.8
            hits.append(Hit(ta, method="audio+track", score=b.score, audio_strength=s, confidence=conf, t_track=b.t,
                            t_audio=ta))
            if b.kind in ("track_start", "track_edge"):
                starts.add(id(hits[-1]))
            if b.kind == "track_gap" and b.gap is not None:
                gaps[id(hits[-1])] = b.gap
            continue
        if b.kind == "track_edge":
            continue  # 画面の端から出入りしただけかもしれないので、音で確かめられたときだけ
        if b.kind == "track_start":
            # 音で確かめられない検出の始まりは、音のない動画のときだけ打球にする（画面に入っただけかもしれない）
            if not audio:
                hits.append(Hit(b.t, method=b.kind, score=b.score, confidence=0.4, t_track=b.t))
            elif quiet_serve_max_s > 0 and rally_both_sides:
                quiet_starts.append(b)   # 音のないサーブかもしれない（後で前後の打球を見て決める）
            continue
        if (b.kind == "track_gap" and b.apex and audio and b.gap is not None
                and not any(b.gap[0] - match_s <= ta <= b.gap[1] + match_s for ta, _ in audio)):
            continue   # 音のある動画で、見えない間に打球音がなく、1 本の軌道の頂点を見落としただけに見える
        if b.kind == "track" and b.score < quiet_smooth_score and _apex_turn(b) and smooth(b):
            continue   # 音のない小さな向きの変化が、なめらかな飛行の途中（高く上げた球の頂点。IMG_5109_1 の 17.53 秒）
        if (b.kind == "track" and audio and b.score < quiet_fall_score and _fall_turn(b)
                and (_apex_turn(b) or _speedup(b) <= quiet_fall_speedup)):
            continue   # 音のある動画で、音のない小さな向きの変化が、落ちていくだけの曲がり方（S80。後ろの高いカメラの上げた球）
        if b.kind == "track_gap" or b.score >= min_track_score:
            conf = float(np.clip(0.5 + 0.1 * b.score, 0.5, 0.85)) if b.kind == "track" else 0.5
            hits.append(Hit(b.t, method=b.kind, score=b.score, confidence=conf, t_track=b.t))
            if b.kind == "track_gap" and b.gap is not None and (b.apex or gap_click_s > 0):
                lone_gaps[id(hits[-1])] = b.gap
                if not b.apex:
                    near_gaps.add(id(hits[-1]))
    # 前後が上がって下りる 1 本の軌道に乗る途切れた所（``TrackBreak.apex``）では、前後の式を延ばして交わる時刻に意味がなく、
    # 見えない間の打球音と組にならず、音だけの打球と 2 本になる（角 240 fps：ネット前の打ち合いの 7.25〜8.0 秒の途切れで、
    # 交わる時刻 7.32 秒と打球音 7.61 秒。S44）。見えない間（音の遅れの分だけ後まで）の強い打球音（見えない所の音だけでも
    # 打球にする強さ）のうち軌道の時刻にいちばん近いものと組にして、音の時刻にする。頂点に見えない途切れは、向きの変化が
    # 音のない別の打球のことがあるので、見えない間のどこでもではなく、交わる時刻の ``gap_click_s`` 以内の音だけと組にする
    # （見えない間のどこでもにすると、実動画 IMG_4521 で当てはめの合うクリアが消え、ありえない速さが増えた。S44）
    for h in hits:
        g = lone_gaps.get(id(h))
        if g is None:
            continue
        near = [i for i, (ta, s) in enumerate(audio) if i not in used and s >= min_audio_strength
                and g[0] <= ta <= g[1] + match_s and not any(abs(o.t - ta) <= match_s for o in hits if o is not h)
                and (id(h) not in near_gaps or abs(ta - h.t) <= gap_click_s)]
        if not near:
            continue
        i = min(near, key=lambda i: abs(audio[i][0] - h.t))
        used.add(i)
        ta, s = audio[i]
        h.t, h.method, h.audio_strength, h.t_audio, h.confidence = ta, "audio+track", s, ta, 0.8
        gaps[id(h)] = g
        gap_audio.add(id(h))
    # 振ったラケットの点がシャトルの軌道につながると（打つ前後にシャトルが隠れ、近くのラケットの点が続きになる）、
    # 向きの変化は打球から 0.1〜0.2 秒ずれて打球音と組にならず、音は「前後にシャトルが見えていて向きが変わっていない」で捨てられる。
    # 組にならなかった強い打球音の ``wide_match_s`` 以内に、音のない向きの変化の打球があれば、同じ打球として音の時刻にする
    wide: set[int] = set()
    wide_lag = (_audio_lag(hits, match_s, min_lag_pairs, (starts if audio_before_start else set()) | gap_audio) or 0.0
                if wide_smooth > 0 else 0.0)
    wide_s = min_audio_strength
    paired0 = [h.audio_strength for h in hits if h.method == "audio+track"]
    if wide_min_ratio > 0 and len(paired0) >= min_lag_pairs:
        wide_s = min(wide_s, wide_min_ratio * float(np.median(paired0)))
    if wide_match_s > match_s:
        for i, (ta, s) in enumerate(audio):
            if i in used or s < wide_s or any(abs(h.t - ta) <= match_s for h in hits):
                continue
            near_h = [h for h in hits if h.method == "track" and abs(h.t - ta) <= wide_match_s]
            if not near_h:
                continue
            h = min(near_h, key=lambda h: abs(h.t - ta))
            # 音の時刻の前後でシャトルがなめらかに飛んでいれば、そこでは打っていない（足音などの別の音）
            if wide_smooth > 0 and smooth_px > 0 and _smooth_through(t_vis, uv_vis, ta - wide_lag, k_win, fps,
                                                                       wide_smooth * smooth_px / smooth_noise):
                continue
            # ほかの強い音の方が近い変化は、その音の打球
            if any(j != i and j not in used and sj >= wide_s and abs(tj - h.t) < abs(ta - h.t)
                   for j, (tj, sj) in enumerate(audio)):
                continue
            used.add(i)
            h.t, h.method, h.audio_strength, h.t_audio, h.confidence = ta, "audio+track", s, ta, 0.8
            wide.add(id(h))
    weak: list[TrackBreak] | None = None
    # 小さな向きの変化と組にする音は、この動画の打球音くらいの強さのものだけ。雑音を足した合成で、この道で足した打球は
    # このコートの打球音（中央値の 0.96 倍以上）ならほぼ正しく、隣のコートの音・足音（多くは 0.85 倍以下）なら 35/36 本が見つけすぎだった（S54）
    paired_s = [h.audio_strength for h in hits if h.method == "audio+track"]
    weak_min_s = (weak_min_ratio * float(np.median(paired_s))
                  if weak_min_ratio > 0 and len(paired_s) >= min_lag_pairs else 0.0)
    landed_max_s = (landed_audio * float(np.median(paired_s))
                    if landed_gap_s > 0 and rally_both_sides and len(paired_s) >= min_lag_pairs else 0.0)
    frame = break_kw.get("frame_size")

    def landed(ta: float, s: float) -> bool:
        """シャトルが落ちながら音の ``landed_gap_s`` より前に消え、直後 ``landed_after_s`` の間も写らない音か（床に落ちた後の音。S61）。"""
        if landed_max_s <= 0 or s >= landed_max_s:
            return False
        if np.any((t_vis > ta) & (t_vis <= ta + landed_after_s)):
            return False
        k = np.flatnonzero(t_vis < ta)[-3:]
        if len(k) < 3 or ta - t_vis[k[-1]] < landed_gap_s or t_vis[k[-1]] - t_vis[k[0]] > 0.2:
            return False
        p = uv_vis[k]
        if p[-1, 1] <= p[0, 1]:
            return False   # 最後に上がっていた（画面の上へ出た・打ち上げた球）
        if frame is not None:
            m = landed_edge * max(frame)
            x, y = p[-1]
            if min(x, frame[0] - x, y, frame[1] - y) < m:
                return False   # 画面の端から外へ出た球（打つ所が画面の外）
        return True

    def end_onset(ta: float) -> int | None:
        """見えない間の音 ``ta`` の前で、シャトルが消えたコマと重なる、組になっていない音の番号（S62）。"""
        k = np.flatnonzero(t_vis < ta)
        if end_audio_s <= 0 or not rally_both_sides or not len(k):
            return None
        t_end = t_vis[k[-1]]
        if frame is None or k[-1] + 1 >= len(t_vis):
            return None
        m = landed_edge * max(frame)
        x, y = uv_vis[k[-1]]
        if min(x, frame[0] - x, y, frame[1] - y) < m:
            return None   # 画面の端から外へ出ただけ
        x, y = uv_vis[k[-1] + 1]
        if min(x, frame[0] - x, y, frame[1] - y) >= m:
            return None   # 画面の中ほどでまた写った（画面の外へ出たのではなく、見落とし・隠れただけ。打ったのは後の音かもしれない）
        near = [j for j, (tj, _) in enumerate(audio) if j not in used and abs(tj - t_end) <= match_s
                and 0 < ta - tj <= end_audio_s and not any(abs(h.t - tj) <= match_s for h in hits)]
        return min(near, key=lambda j: abs(audio[j][0] - t_end)) if near else None

    def track_end(ta: float) -> bool:
        """音 ``ta`` の ``match_s`` 以内で、動いていたシャトルが画像の端でない所で消え、その後 ``end_gap_s`` の間写らないか（S69）。"""
        if end_gap_s <= 0 or not rally_both_sides or not len(t_vis):
            return False
        k = np.flatnonzero(t_vis <= ta + 0.02)
        if not len(k) or ta - t_vis[k[-1]] > match_s:
            return False
        e = k[-1]
        if e + 1 < len(t_vis) and t_vis[e + 1] - t_vis[e] < end_gap_s:
            return False
        w = np.flatnonzero((t_vis >= t_vis[e] - 0.2) & (t_vis <= t_vis[e]))
        if len(w) < 3:
            return False
        p = uv_vis[w]
        if np.linalg.norm(p[-1] - p[0]) / max(t_vis[w[-1]] - t_vis[w[0]], 1e-9) < break_kw.get("still_px_s", 60.0):
            return False
        if frame is not None:
            x, y = p[-1]
            if min(x, frame[0] - x, y, frame[1] - y) < landed_edge * max(frame):
                return False   # 画面の端から外へ出ただけ
        return True

    def reenter_edge(ta: float) -> bool:
        """音 ``ta`` の後に次に写った所が画像の端か（画面の外から入ってきた。その打球は ``end_onset`` の決まりで見る）、
        次に写るまでの見えない間に ``min_audio_strength`` 以上の音があるか（その音の方が打球）。"""
        k = np.flatnonzero(t_vis > ta)
        if not len(k):
            return False
        if any(ta < tj < t_vis[k[0]] and sj >= min_audio_strength for tj, sj in audio):
            return True
        if frame is None:
            return False
        x, y = uv_vis[k[0]]
        return bool(min(x, frame[0] - x, y, frame[1] - y) < landed_edge * max(frame))
    # 弱い音でも、本物の柔らかい打球なら、音の遅れを引いた時刻が向きの変化とほぼ同じになる。たまたまの組は match_s の中にばらつく。
    # 60 fps の合成で落ちていた弱い打球の多くがこれで戻る（30 fps では揺れの時刻も合うことが多く、見つけすぎが増えるので使わない）
    weak_lag = (_audio_lag(hits, match_s, min_lag_pairs, (starts if audio_before_start else set()) | gap_audio)
                if weak_time_tol_s > 0 and fps >= weak_time_min_fps else None)
    for i, (ta, s) in enumerate(audio):
        if i in used:
            continue
        if any(abs(h.t - ta) <= match_s for h in hits):
            continue
        if det is not None:
            # 音の近くに小さな向きの変化があれば打球（遅いネット前の打ち合いは、音がないと見落としやすい）
            if weak is None:
                wkw = dict(break_kw, min_interval_s=weak_interval_s) if weak_interval_s > 0 else break_kw
                weak = [b for b in track_breaks(det, fps, threshold_scale=weak_scale, **wkw)
                        if b.kind == "track"]
            # この動画の打球音くらいの強さの音なら、向きが大きく変わった所は 1 本の 2 次式に乗っても打球（遅く来た球を打ち返した所。S77）
            turned = smooth_turn_deg > 0 and s >= weak_min_s
            near = [b for b in weak if abs(b.t - ta) <= match_s and not any(abs(h.t - ta) <= match_s for h in hits)
                    and (not smooth(b) or (turned and _turn_deg(b) >= smooth_turn_deg and not _fall_turn(b)))]
            b = max(near, key=lambda b: b.score) if near else None
            if b is not None and (s >= weak_min_s or (
                    weak_lag is not None and abs(ta - weak_lag - b.t) <= weak_time_tol_s)):
                hits.append(Hit(ta, method="audio+track", score=b.score * weak_scale, audio_strength=s,
                                confidence=0.8, t_track=b.t, t_audio=ta))
                continue
            # 前後でシャトルが見えていたのに向きが変わっていない → 打球ではない
            seen_before = np.any((t_vis >= ta - quiet_window_s) & (t_vis < ta - 0.02))
            seen_after = np.any((t_vis > ta + 0.02) & (t_vis <= ta + quiet_window_s))
            if seen_before and seen_after:
                continue
            # ラリーの外（前にも後にもしばらくシャトルが見えていない）の音は、打球ではない
            before = bool(np.any((t_vis >= ta - rally_window_s) & (t_vis < ta)))
            after = bool(np.any((t_vis > ta) & (t_vis <= ta + rally_window_s)))
            # 軌道の終わりと重なる音：強い音なら、その後しばらく写らなくても打球（打った球が画面の外・隠れた所へ行き、ラリーが終わる。
            # IMG_4397 の 87.58 秒）。弱い音は、後にまたシャトルが写る（ラリーが続く）ときだけ打球（IMG_5109 の 6.43 秒）。
            # 床に落ちた音（IMG_5109_1 の 8.81 秒、雑音比 18.6）は、弱く、その後 2 秒写らないので打球にしない
            ended = track_end(ta)
            if not ((before and after) if rally_both_sides else (before or after)):
                if not (ended and before and s >= min_audio_strength):
                    continue
            if landed(ta, s):
                continue
            if s < min_audio_strength and ended and after and not reenter_edge(ta):
                hits.append(Hit(ta, method="audio", audio_strength=s, confidence=0.4, t_audio=ta))
                continue
        if s < min_audio_strength:
            continue
        j = end_onset(ta) if det is not None else None
        if j is not None:
            # 見えなくなった所で鳴った弱い音の方が打った時刻（打ってすぐ画面の外へ出た球。見えない間の音は別の音）
            used.add(j)
            ta = audio[j][0]
        hits.append(Hit(ta, method="audio", audio_strength=s, confidence=0.4 if det is not None else 0.6, t_audio=ta))
    # 音はシャトルからカメラ（マイク）まで届くのに遅れる（15 m で約 44 ms）。音と軌道の両方がある打球の
    # 時刻の差の中央値を遅れとして、音から決めた時刻から引く
    start = {id(h) for h in hits if audio_before_start and id(h) in starts}
    lag = _audio_lag(hits, match_s, min_lag_pairs, start | gap_audio)
    if lag is not None:
        for h in hits:
            if h.method.startswith("audio"):
                h.t -= lag
            # 音の時刻が軌道の時刻と合わない（打球の直前の別の音とまとめて拾った、など）なら軌道の時刻にする。
            # 検出の始まりより前の音は、始まりの方が遅れているので音のまま。途切れた所の軌道の時刻は、見えない間の
            # 前後の式を延ばして交わる所で確かでないので、強い音（見えない所の音だけでも打球にする強さ）の時刻が
            # 見えなかった間に入っていれば音のまま（角のカメラでカメラの向きに飛ぶプッシュの後のロブが 32 ms ずれ、
            # 初速が 135 → 184 km/h になった。実動画の弱い音（雑音比 10〜27）は 60〜90 ms 離れることがあり、
            # 音の時刻にするとロブが 74 → 220 km/h になったので、前のまま軌道の時刻）
            g = gaps.get(id(h))
            in_gap = (g is not None and h.audio_strength >= min_audio_strength
                      and g[0] - lag_tol_s <= h.t <= g[1] + lag_tol_s)
            if (h.method == "audio+track" and h.score >= 1.0 and abs(h.t - h.t_track) > lag_tol_s
                    and not (id(h) in start and h.t < h.t_track) and not in_gap and id(h) not in wide
                    and id(h) not in gap_audio):
                h.t, h.method, h.t_audio = h.t_track, "track", None
    # 打球音の拾えなかったショートサーブ：ラリーの始まり（前 ``quiet_serve_prev_s`` に打球がない）で、上へ飛び出したシャトルが
    # 最初に見え、その後 ``quiet_serve_min_s``〜``quiet_serve_max_s`` 秒後に次の打球（相手の返球）があれば打球にする。画面に入っただけ・拾ったシャトルは
    # 次の打球が続かない
    t_first = float(det["timestamp"].min()) if quiet_starts else 0.0
    for b in quiet_starts:
        t0 = b.t - quiet_serve_lead_s
        if b.t <= t_first + 0.5 / fps:
            continue   # 動画の最初のコマから写っている（撮り始める前から飛んでいた）
        if b.v_after is None or b.v_after[1] >= -quiet_serve_up * float(np.linalg.norm(b.v_after)):
            continue
        if any(t0 - quiet_serve_prev_s <= h.t < t0 + quiet_serve_min_s for h in hits):
            continue
        if not any(t0 + quiet_serve_min_s <= h.t <= t0 + quiet_serve_max_s for h in hits):
            continue
        hits.append(Hit(t0, method="track_start", score=b.score, confidence=0.4, t_track=b.t))
    hits.sort(key=lambda h: h.t)
    reach = None
    if (players is not None and det is not None and len(players)
            and {"t", "side", "x0", "y0", "x1", "y1"} <= set(players.columns)):
        # 打った時刻にシャトルがどちらの選手にも届かない所にあれば打球ではない（飛んでいる途中の向きの変化・
        # 隣のコートのシャトルなど）。シャトルが見えていなければ決められないので残す。打球音とそろったはっきりした向きの変化は、
        # 選手の枠の方が欠けている・違う人を追っていることがあるので残す
        reach = player_reach(hits, det, players, reach_window_s)
        keep = [i for i, (h, r) in enumerate(zip(hits, reach)) if not r or min(r.values()) <= max_reach
                or (h.method == "audio+track" and h.score >= (unseen_score if len(r) < 2 else far_score))]
        hits, reach = [hits[i] for i in keep], [reach[i] for i in keep]
        if same_side_s > 0:
            # 同じ選手だけが届く所に続けて出た 2 本は同じ打球（交互の決まりで側を割り振る前に除く）
            hits, reach = _drop_same_side(hits, reach, same_reach_s, [_reacher(r, max_reach) for r in reach])
    if camera is not None and det is not None:
        assign_sides(hits, det, camera, rally_gap_s, reach=reach)
        if same_side_s > 0:
            hits, reach = _drop_same_side(hits, reach, same_side_s, strong_score=2.0)
            assign_sides(hits, det, camera, rally_gap_s, reach=reach)
    return hits


def unused_onsets(hits: list[Hit], onsets: list[tuple[float, float]] | None, det: pd.DataFrame,
                  av_offset_s: float = 0.0, match_s: float = 0.08, min_strength: float = 30.0,
                  seen_s: float = 0.1) -> list[Hit]:
    """打球にしなかった強い打球音のうち、前後にシャトルが見えていたもの（打った側は空欄の ``Hit``。method は audio）。

    ``find_hits`` は、前後にシャトルが見えていて向きが変わっていない打球音を捨てる。角のカメラで奥からカメラへ向かう
    スマッシュは、前の球の落ちる軌道と画面の上でほとんど同じ向きに動き、向きの変化が見えないので、ここで拾い直す
    （確かめるのは当てはめの後。``shot_list.analyze_hits`` の ``hidden``）。時刻は、打球と組になった打球音の遅れ
    （``Hit.t_audio`` と ``Hit.t`` の差の中央値）を引いたもの。
    """
    if not onsets:
        return []
    lags = [h.t_audio - h.t for h in hits if h.method == "audio+track" and h.t_audio is not None]
    lag = float(np.median(lags)) if lags else 0.0
    t_vis = _visible_points(det)[0]
    out = []
    for ta, s in onsets:
        tv = ta + av_offset_s - lag
        if s < min_strength or any(abs(h.t - tv) <= match_s for h in hits):
            continue
        before = np.any((t_vis >= tv - seen_s) & (t_vis < tv - 0.02))
        after = np.any((t_vis > tv + 0.02) & (t_vis <= tv + seen_s))
        if before and after:
            out.append(Hit(float(tv), method="audio", audio_strength=float(s), confidence=0.4,
                           t_audio=float(ta + av_offset_s)))
    return out


# =============================================================================
# 打った側
# =============================================================================
def court_x_direction(camera: Camera, height_m: float = 1.5) -> np.ndarray:
    """コートの +x の向き（h 側 → o 側）を画像に投影した単位ベクトル（ネットの上 ``height_m`` で測る）。"""
    a, b = camera.project(np.array([[-1.0, 0.0, height_m], [1.0, 0.0, height_m]]))
    d = b - a
    return d / (np.linalg.norm(d) + 1e-12)


def side_votes(hits: list[Hit], det: pd.DataFrame, camera: Camera) -> list[float]:
    """打球ごとの「h 側が打った」票（+）・「o 側が打った」票（−）。打球から次の打球までの画像上の動きの向きから。"""
    t, uv = _visible_points(det)
    ex = court_x_direction(camera)
    votes = []
    for i, h in enumerate(hits):
        t_next = hits[i + 1].t if i + 1 < len(hits) else np.inf
        m = (t > h.t + 0.01) & (t < t_next - 0.01)
        if m.sum() < 2:
            votes.append(0.0)
            continue
        d = uv[m][-1] - uv[m][0]
        # h 側が打てば +x の向きに飛ぶ。動いた量 [px] で重みを付け、1 本で大きくなりすぎないよう抑える
        votes.append(float(np.tanh((d @ ex) / 200.0)))
    return votes


def position_votes(hits: list[Hit], det: pd.DataFrame, camera: Camera, window_s: float = 0.05,
                   z_m: tuple[float, float] = (0.3, 2.8), half_m: tuple[float, float] = (6.9, 3.3)) -> list[float]:
    """打球ごとの、打った時刻のシャトルの位置からの票（h 側 +・o 側 −）。シャトルが見えていなければ 0。

    1 台のカメラでは奥行きが決まらないので、シャトルの点を通る線のうち、コート（``half_m``：縦・横の半分）の上で、打てる高さ ``z_m`` に
    ある所だけを取り、h 側（x < 0）と o 側のどちらに多いかを見る（遠いほど 1 画素の広がりが大きいので、距離の 2 乗の重み）。
    角・斜めのカメラでは、コートを横切るネット前の球や高く上がる球が画面の上で x 軸と違う向きに動き、``side_votes`` が反対になることがある。
    """
    t, uv = _visible_points(det)
    s = np.linspace(1.0, 40.0, 1500)
    votes = []
    for h in hits:
        dt = np.abs(t - (h.t if h.t_track is None else h.t_track))
        if not len(dt) or dt.min() > window_s:
            votes.append(0.0)
            continue
        c, d = camera.rays(uv[np.argmin(dt)][None])
        p = np.ravel(c) + s[:, None] * np.ravel(d)
        w = s ** 2 * ((p[:, 2] > z_m[0]) & (p[:, 2] < z_m[1]) & (np.abs(p[:, 0]) < half_m[0]) & (np.abs(p[:, 1]) < half_m[1]))
        a, b = float(w[p[:, 0] < 0].sum()), float(w[p[:, 0] > 0].sum())
        votes.append((a - b) / (a + b) if a + b > 0 else 0.0)
    return votes


def player_reach(hits: list[Hit], det: pd.DataFrame, players: pd.DataFrame, window_s: float = 0.1
                 ) -> list[dict[str, float]]:
    """打球ごとの、打った時刻（軌道の時刻があればそれ）の前後 ``window_s`` のシャトルの点から各側の選手の枠までの、画像の上のいちばん近い距離
    （その選手の枠の高さを単位。枠の中なら 0）。{側: 距離}。シャトルが見えていない・選手がいない側は入れない。

    枠の高さを単位にすると、カメラからの遠さによらず「ラケットを伸ばして届くか」を比べられる
    （1.7 m の人の枠で、頭の上 0.5・横 0.9 ほどまで届く）。ダブルスでは 1 側の 2 人のうち近い方。
    """
    t, uv = _visible_points(det)
    pl = players.dropna(subset=["x0", "y0", "x1", "y1"])
    groups = {s: g.sort_values("t") for s, g in pl.groupby("side") if s in ("h", "o")}
    out = []
    for h in hits:
        # 軌道の時刻があればその前後を見る（シャトルの点と選手の枠を同じ時刻でそろえる）。検出の始まりより前の
        # 打球音の時刻（``audio_before_start``）で見ると、シャトルが見え始める前の所になって点がほとんどない
        tc = h.t if h.t_track is None else h.t_track
        m = np.abs(t - tc) <= window_s
        r: dict[str, float] = {}
        if m.any():
            p = uv[m]
            for s, g in groups.items():
                # 打った時刻にいちばん近いコマの枠（1 側に 2 人いればそれぞれ）
                gt = g.t.to_numpy(float)
                near = g[np.abs(gt - tc) <= max(window_s, 0.2)]
                if near.empty:
                    continue
                near = near.loc[(near.t - tc).abs().groupby(near.player).idxmin()]
                best = np.inf
                for b in near.itertuples():
                    hh = max(float(b.y1 - b.y0), 1.0)
                    du = np.maximum(0.0, np.maximum(b.x0 - p[:, 0], p[:, 0] - b.x1))
                    dv = np.maximum(0.0, np.maximum(b.y0 - p[:, 1], p[:, 1] - b.y1))
                    best = min(best, float(np.min(np.hypot(du, dv))) / hh)
                r[s] = best
        out.append(r)
    return out


def _reach_vote(r: dict[str, float], scale: float = 0.3) -> float:
    """選手の枠までの距離から「h 側が打った」票（+）・「o 側が打った」票（−）。両側が測れなければ 0。"""
    if "h" not in r or "o" not in r:
        return 0.0
    return float(np.tanh((r["o"] - r["h"]) / scale))


def _reacher(r: dict[str, float], max_reach: float) -> str:
    """シャトルに届くのが片方の側の選手だけならその側。両方・どちらも届かない・測れなければ空。"""
    near = [s for s, d in r.items() if d <= max_reach]
    return near[0] if len(near) == 1 and len(r) == 2 else ""


def _drop_same_side(hits: list[Hit], reach: list[dict[str, float]] | None, max_dt_s: float,
                    sides: list[str] | None = None, strong_score: float = np.inf) -> tuple[list[Hit], list[dict[str, float]] | None]:
    """同じ側が ``max_dt_s`` より短い間に続けて打ったと出た 2 本のうち、確かでない方を捨てる。

    相手が打ち返すには、シャトルがネットを 2 回越える間（速いスマッシュと返球でも 0.6 秒ほど）が要るので、
    この間に同じ側が 2 回打つことはない（同じ打球を軌道と音で 2 度拾った・打つ前の手前の動きを拾った、など）。
    打球音のある方、なければ選手に近い方、それも同じなら軌道の変化の大きい方を残す。
    側は ``sides``（なければ ``Hit.side``）を使う。
    2 本とも打球音と組になった、大きさ ``strong_score`` 以上のはっきりした向きの変化なら、間違っているのは側の方なので、どちらも残す。
    """
    strong = [h.method == "audio+track" and h.score >= strong_score for h in hits]
    side = sides if sides is not None else [h.side for h in hits]

    def rank(i: int) -> tuple[float, float, float]:
        r = reach[i] if reach else {}
        d = r.get(side[i], np.inf) if r else np.inf
        # 音の時刻が軌道と合わずに外された打球（method が track のまま音の強さだけ残る）は、音のある方に数えない
        return (hits[i].method.startswith("audio"), -d, hits[i].score)

    keep = list(range(len(hits)))
    changed = True
    while changed:
        changed = False
        for a, b in zip(keep[:-1], keep[1:]):
            if side[a] and side[a] == side[b] and hits[b].t - hits[a].t < max_dt_s and not (strong[a] and strong[b]):
                keep.remove(b if rank(a) >= rank(b) else a)
                changed = True
                break
    return [hits[i] for i in keep], ([reach[i] for i in keep] if reach is not None else None)


def assign_sides(hits: list[Hit], det: pd.DataFrame, camera: Camera, rally_gap_s: float = 3.0,
                 p_alternate: float = 0.9, reach: list[dict[str, float]] | None = None) -> None:
    """``hits`` の打った側を決める。

    1 ラリーの中では打つ側はふつう交互（打球の見落とし・見つけすぎがあると同じ側が続く）なので、
    「交互になる確率 ``p_alternate``」と各打球の票から、いちばんありそうな並びを動的計画法で選ぶ。
    票は、打った後に動いた向き（``side_votes``）と、打った時刻の位置（``position_votes``）の和。
    ``reach``（``player_reach``）があれば、打った時刻にシャトルに近い方の選手の票も足す。
    """
    votes = [v + p for v, p in zip(side_votes(hits, det, camera), position_votes(hits, det, camera))]
    if reach is not None:
        votes = [v + _reach_vote(r) for v, r in zip(votes, reach)]
    votes = [float(np.clip(v, -1.0, 1.0)) for v in votes]
    start = 0
    for i in range(1, len(hits) + 1):
        if i < len(hits) and hits[i].t - hits[i - 1].t <= rally_gap_s:
            continue
        seq = _most_likely_sides(votes[start:i], p_alternate)
        for k, side in zip(range(start, i), seq):
            hits[k].side = side
        start = i


def _most_likely_sides(votes: list[float], p_alternate: float) -> list[str]:
    """票（+ なら h、− なら o。大きさは確かさ）の列から、いちばんありそうな側の並び（ビタビ）。"""
    if not any(votes):
        return [""] * len(votes)
    # 状態 0 = h、1 = o。票 v から「h が打った」確率を 0.5 + 0.45 v とする
    emit = np.log(np.array([[0.5 + 0.45 * v, 0.5 - 0.45 * v] for v in votes]))
    trans = np.log(np.array([[1 - p_alternate, p_alternate], [p_alternate, 1 - p_alternate]]))
    score = emit[0].copy()
    back = np.zeros((len(votes), 2), int)
    for n in range(1, len(votes)):
        cand = score[:, None] + trans      # 前の状態 × 今の状態
        back[n] = np.argmax(cand, axis=0)
        score = cand[back[n], [0, 1]] + emit[n]
    st = int(np.argmax(score))
    path = [st]
    for n in range(len(votes) - 1, 0, -1):
        st = int(back[n, st])
        path.append(st)
    return ["ho"[p] for p in reversed(path)]


def hits_to_shots(hits: list[Hit], rally_gap_s: float = 3.0, source: str = "hits") -> list[Shot]:
    """見つけた打球を ``shots.csv`` の形（``Shot``。種類・初速はまだ分からない）にする。

    ラリーは打球の間隔で仮に分ける（``shots.make_rallies``。着地も使う区切りは、軌道を当てはめた後の
    ``rallies.split_rallies``）。
    """
    shots = [Shot(t_hit_s=h.t, side=h.side, confidence=round(h.confidence, 3), source=source, note=h.method)
             for h in hits]
    make_rallies(shots, max_gap_s=rally_gap_s)
    return shots


# =============================================================================
# 正解との比べ方と、合成ラリーでの測り方
# =============================================================================
def match_hits(pred: list[Hit], true_t: np.ndarray, true_side: list[str] | None = None,
               tol_s: float = 0.05) -> dict[str, Any]:
    """見つけた打球と正解の打球を、時刻の差 ``tol_s`` 以内で 1 対 1 に組み合わせて数える。

    Returns:
        ``tp, fp, fn, recall, precision, mean_abs_dt_s, side_correct``（側の正解がなければ side_correct は None）
    """
    true_t = np.asarray(true_t, float)
    pairs = sorted(((abs(p.t - tt), i, j) for i, p in enumerate(pred) for j, tt in enumerate(true_t)
                    if abs(p.t - tt) <= tol_s))
    used_p, used_t, matched = set(), set(), []
    for d, i, j in pairs:
        if i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        matched.append((i, j, d))
    tp = len(matched)
    side_ok = None
    if true_side is not None:
        side_ok = sum(pred[i].side == true_side[j] for i, j, _ in matched)
    return {"tp": tp, "fp": len(pred) - tp, "fn": len(true_t) - tp,
            "recall": tp / len(true_t) if len(true_t) else 1.0,
            "precision": tp / len(pred) if pred else 1.0,
            "mean_abs_dt_s": float(np.mean([d for *_, d in matched])) if matched else None,
            "side_correct": side_ok}


def synthetic_benchmark(n_rallies: int = 20, fps: float = 120.0, seed: int = 0, use_audio: bool = True,
                        n_false_clicks: int = 3, noise_px: float = 1.5, dropout: float = 0.1,
                        camera: Camera | None = None, tol_s: float = 0.05, cfg: dict[str, Any] | None = None,
                        verbose: bool = False, **find_kw) -> dict[str, Any]:
    """合成ラリーで ``find_hits`` の再現率・適合率・打った側の正解率を測る。

    観測は ``synth_rally.observe_rally``（検出位置の雑音 ``noise_px``・検出漏れ ``dropout``）、
    打球音は打つたびのクリック音（打点からカメラまでの音の遅れつき）に、打球ではない音（隣のコートなど）を
    1 ラリーあたり ``n_false_clicks`` 個まぜて ``audio_onsets`` で拾う。
    """
    import tempfile
    from pathlib import Path

    from scipy.io import wavfile

    from smash_speed.config import load_config
    from smash_speed.events import audio_onsets
    from smash_speed.physics import PhysicsParams
    from smash_speed.synth import write_click_audio
    from smash_speed.synth_rally import make_rally, observe_rally, rally_camera

    cfg = cfg or load_config()
    phys = PhysicsParams.from_config(cfg)
    camera = camera or rally_camera(cfg)
    rng = np.random.default_rng(seed)
    rally_rng = np.random.default_rng([seed, 1])  # 音のあり・なしで同じラリーになるよう、ラリーは別の乱数で作る
    tot = {"tp": 0, "fp": 0, "fn": 0, "side_correct": 0, "n_true": 0}
    dts: list[float] = []
    for r in range(n_rallies):
        rally = make_rally(rally_rng, phys, n_shots=int(rally_rng.integers(4, 13)),
                           server_side="h" if r % 2 == 0 else "o")
        det = observe_rally(rally, camera, fps, phys, np.random.default_rng([seed, 2, r]), noise_px=noise_px,
                            dropout=dropout)
        true_t = np.array([s.t_hit for s in rally.segments])
        true_side = [s.side for s in rally.segments]
        onsets = None
        if use_audio:
            t0 = rally.t_start - 0.3
            clicks = [(s.t_hit - t0 + float(np.linalg.norm(camera.center - s.p0)) / 343.0,
                       0.6 if s.shot_type in ("smash", "drive", "clear") else 0.35) for s in rally.segments]
            dur = rally.t_end - t0 + 0.3
            clicks += [(float(rng.uniform(0.0, dur - 0.01)), float(rng.uniform(0.1, 0.4)))
                       for _ in range(n_false_clicks)]
            with tempfile.TemporaryDirectory() as td:
                wav = Path(td) / "a.wav"
                write_click_audio(wav, dur, clicks, 48000, int(rng.integers(1 << 30)))
                rate, x = wavfile.read(wav)
            onsets = [(t + t0, s) for t, s in audio_onsets(x.astype(float) / 32768.0, rate)]
        hits = find_hits(det, fps, onsets, camera=camera, **find_kw)
        m = match_hits(hits, true_t, true_side, tol_s)
        if verbose and (m["fp"] or m["fn"] or m["side_correct"] != m["tp"]):
            print(f"ラリー {r}：正解", np.round(true_t, 3).tolist(), true_side)
            print("  見つけた", [(round(h.t, 3), h.side, h.method, round(h.score, 1)) for h in hits])
        for key in ("tp", "fp", "fn", "side_correct"):
            tot[key] += m[key]
        tot["n_true"] += len(true_t)
        if m["mean_abs_dt_s"] is not None:
            dts += [m["mean_abs_dt_s"]] * m["tp"]
    tp, fp, fn = tot["tp"], tot["fp"], tot["fn"]
    return {"n_rallies": n_rallies, "n_hits": tot["n_true"], "fps": fps, "use_audio": use_audio,
            "tp": tp, "fp": fp, "fn": fn,
            "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
            "side_accuracy": tot["side_correct"] / max(tp, 1),
            "mean_abs_dt_ms": 1000 * float(np.mean(dts)) if dts else None}


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="合成ラリーで、打球を見つける精度（再現率・適合率）を測る")
    ap.add_argument("--bench", action="store_true", help="合成ラリーで測る")
    ap.add_argument("--rallies", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=float, nargs="+", default=[30.0, 120.0, 240.0])
    a = ap.parse_args(argv)
    for fps in a.fps:
        for use_audio in (True, False):
            r = synthetic_benchmark(a.rallies, fps, a.seed, use_audio)
            print(f"{fps:5.0f} fps 音{'あり' if use_audio else 'なし'}：打球 {r['n_hits']} 本、"
                  f"再現率 {r['recall']:.3f}、適合率 {r['precision']:.3f}、打った側 {r['side_accuracy']:.3f}、"
                  f"時刻のずれ {r['mean_abs_dt_ms']:.1f} ms")


if __name__ == "__main__":
    main()
