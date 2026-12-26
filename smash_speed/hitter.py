"""打つ人の足元の自動推定（ROADMAP D3）。

スマッシュの解析では、打つ人の足元（コートの座標）と着地点から飛行の面を決め、打点の位置の手がかりにも使う
（``pipeline.AnalyzeOptions.hitter_xy``・``events.impact_from_hitter_position``）。今まではこれを手で入れるか、
候補探しで「最初に写ったシャトルを打点の高さにあるとみなす」大まかな推定（``batch``）で入れていた。

ここでは選手の追跡（``players.csv``。跳んでいるコマは ``players.ground_jumps`` で床の上の位置に直したもの）から、
打った時刻の前後 ``window_s`` の足元の中央値を、打った側の選手について出す。

- 側：分かっていればその側（h：x < 0、o：x > 0）の選手。分からなければ打点に近い選手。
- ダブルス（1 側に 2 人）：打点が分かれば打点に近い方。分からなければ、決められない（``ambiguous``）として近い方を返さない。
  ``player`` で選手の番号を渡せば、その人の足元（誰が打ったかは ``doubles.pick_hitter`` で選ぶ。ROADMAP D4b）。
- 中央値から ``spread_m`` より離れたコマ（足が隠れて枠の下の辺が上がった・隣の人と取り違えたなど）は外して出し直す。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from smash_speed.shots import Shot, side_of


@dataclass
class HitterOptions:
    """打つ人の足元の推定の条件。"""

    window_s: float = 0.2       # 打った時刻の前後のこの幅のコマの足元を使う [s]
    min_frames: int = 3         # 幅の中にこれより少ないコマしかなければ出さない
    spread_m: float = 0.8       # 中央値からこれより離れたコマは外す [m]
    # ダブルスで、打点に近い方の選手が遠い方よりこれだけ近くないと決めない [m]
    doubles_margin_m: float = 0.5
    # 腕を伸ばして広がった枠は、下の辺の中央が足元から横へずれる。枠の幅 / 高さが、その人の前後 ``swing_ref_s`` の
    # ふだんの値（中央値）より広いコマは、広がった分の半分だけ、動かなかった辺の側へ足元を戻す（False で前のとおり）。
    # どちらの辺が動かなかったかは、前後 ``swing_span_s`` の、それぞれの辺に合わせた足元の道筋のなめらかさで決める
    swing_fix: bool = True
    swing_ref_s: float = 1.0
    swing_span_s: float = 0.4
    swing_shrink: bool = True   # 戻す割合を、当てはめの標準誤差に合わせて 0 へ寄せる

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HitterEstimate:
    """打つ人の足元の推定。"""

    x: float                    # 床の上の足元 [m]
    y: float
    side: str                   # h | o
    player: int
    n_frames: int               # 使ったコマの数
    airborne: bool              # 幅の中に跳んでいるコマがあった（足元は前後から補った位置）
    spread_m: float             # 使ったコマの足元の、中央値からの距離の中央値 [m]
    ambiguous: bool = False     # ダブルスでどちらが打ったか決められなかった

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("x", "y", "spread_m"):
            d[k] = round(float(d[k]), 3)
        return d


def _median_foot(g: pd.DataFrame, o: HitterOptions) -> tuple[np.ndarray, np.ndarray] | None:
    """足元の中央値と、使ったコマの印。外れを外して 1 回出し直す。"""
    xy = g[["x", "y"]].to_numpy(float)
    ok = np.isfinite(xy).all(axis=1)
    if ok.sum() < o.min_frames:
        return None
    med = np.median(xy[ok], axis=0)
    use = ok & (np.hypot(*(xy - med).T) <= o.spread_m)
    if use.sum() < o.min_frames:
        return None
    return np.median(xy[use], axis=0), use


def _floor_per_u(players: pd.DataFrame, u0: float, v0: float, radius: float) -> np.ndarray | None:
    """画像の (u0, v0) の近くで、u が 1 px 増えたときの床の足元の動き (dx, dy) [m]。

    ``players.csv`` の x, y は足元 (u, v) を床に写したものなので、近くの行に 1 次式を当てはめて出す
    （カメラがなくても使える。跳んだ・補ったコマは写し方が違うので使わない）。近くの行の広がりが足りなければ None。"""
    q = players
    for c in ("airborne", "interpolated"):
        if c in q:
            q = q[~q[c].astype(bool)]
    uv = q[["u", "v"]].to_numpy(float)
    xy = q[["x", "y"]].to_numpy(float)
    ok = np.isfinite(uv).all(axis=1) & np.isfinite(xy).all(axis=1)
    ok &= (np.abs(uv[:, 0] - u0) <= radius) & (np.abs(uv[:, 1] - v0) <= radius)
    if ok.sum() < 8:
        return None
    d = uv[ok] - (u0, v0)
    if min(np.ptp(d[:, 0]), np.ptp(d[:, 1])) < 0.05 * radius:
        return None
    A = np.column_stack([d, np.ones(len(d))])
    coef, *_ = np.linalg.lstsq(A, xy[ok], rcond=None)
    return coef[0]


def _swing_fixed(players: pd.DataFrame, g: pd.DataFrame, t_hit: float, o: HitterOptions) -> pd.DataFrame:
    """1 人の前後のコマの足元から、腕を伸ばして枠が広がった分を戻す（``swing_fix``）。

    広がった分 = 枠の幅 − ふだんの幅 / 高さ × 高さ（ふだんより狭いコマは 0）。腕の側の辺だけが外へ出ると、枠の中央は
    広がった分の半分だけ腕の側へずれる。前後 ``swing_span_s`` の枠の中央に、時刻の 2 次式と広がった分を当てはめ、
    広がった分の係数（±0.5 まで）だけ中央を戻して、床の上の足元を出し直す。"""
    t = g["t"].to_numpy(float)
    x0, y0, x1, y1 = (g[c].to_numpy(float) for c in ("x0", "y0", "x1", "y1"))
    h = y1 - y0
    ratio = (x1 - x0) / np.where(h > 0, h, np.nan)
    dt = np.abs(t - t_hit)
    ref_ok = (dt <= o.swing_ref_s) & np.isfinite(ratio)
    win = dt <= o.window_s
    if ref_ok.sum() < 4 * o.min_frames or not win.any():
        return g
    half = np.median(ratio[ref_ok]) * h / 2
    extra = np.clip((x1 - x0) - 2 * half, 0.0, None)
    span = (dt <= o.swing_span_s) & np.isfinite(x0 + x1 + h)
    if span.sum() < 5 or not (extra[win] > 0).any():
        return g
    # 枠の中央 = 足元 + c × 広がった分（片側の辺だけが出れば c = ±0.5、両側なら 0）。時刻の 2 次式（足の動き）と
    # 広がった分に当てはめた c だけ戻す（実動画の |c| は中央値 0.3 ほど、2 割ほどは 0.15 より小さい）
    ts = t[span] - t_hit
    A = np.column_stack([np.ones(len(ts)), ts, ts ** 2, extra[span]])
    y = ((x0 + x1) / 2)[span]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    c = float(coef[3])
    if o.swing_shrink and len(y) > A.shape[1]:
        # 揺れで c が決まらない（標準誤差が c に近い）ほど 0 へ寄せる。両側へ広がっただけのときに足元を動かさない
        s2 = float(((y - A @ coef) ** 2).sum()) / (len(y) - A.shape[1])
        cov = np.linalg.pinv(A.T @ A)
        se2 = s2 * float(cov[3, 3])
        c *= max(0.0, 1.0 - se2 / max(c * c, 1e-12))
    u_new = (x0 + x1) / 2 - float(np.clip(c, -0.5, 0.5)) * extra
    k = int(np.flatnonzero(win)[np.argmin(dt[win])])
    per_u = _floor_per_u(players, float((x0[k] + x1[k]) / 2), float(y1[k]), 1.5 * float(h[k]))
    if per_u is None:
        return g
    du = np.nan_to_num(u_new - (x0 + x1) / 2)       # 枠のないコマは動かさない
    out = g.copy()
    out["x"] = out["x"].to_numpy(float) + du * per_u[0]
    out["y"] = out["y"].to_numpy(float) + du * per_u[1]
    return out


def hitter_at(players: pd.DataFrame, t_hit: float, side: str = "", hit_xy: Any = None,
              o: HitterOptions | None = None, player: int | None = None) -> HitterEstimate | None:
    """打った時刻 ``t_hit`` の、打った人の床の上の足元。選手の位置が足りなければ None。

    ``side`` は打った側（分からなければ ""）、``hit_xy`` は打点のコートの位置（分かれば。選手を選ぶのに使う）、
    ``player`` は打った人の番号（ダブルスで、誰が打ったかが分かっているとき。``side`` と一緒に渡す）。
    """
    o = o or HitterOptions()
    if players is None or players.empty:
        return None
    hit = None if hit_xy is None else np.asarray(hit_xy, float)[:2]
    if hit is not None and not np.isfinite(hit).all():
        hit = None
    if not side and hit is not None:
        side = side_of(float(hit[0]))
    fix = o.swing_fix and {"x0", "y0", "x1", "y1", "u", "v"} <= set(players.columns)
    reach = max(o.window_s, o.swing_ref_s, o.swing_span_s) if fix else o.window_s
    near = players[(players["t"] - t_hit).abs() <= reach]
    if side:
        near = near[near["side"] == side]
    if player is not None:
        near = near[near["player"] == player]
    found = []
    for (s, p), g in near.groupby(["side", "player"]):
        if fix:
            g = _swing_fixed(players, g, t_hit, o)
            g = g[(g["t"] - t_hit).abs() <= o.window_s]
        r = _median_foot(g, o)
        if r is not None:
            found.append((str(s), int(p), r[0], g[r[1]]))
    if not found:
        return None
    ambiguous = False
    if hit is not None:
        found.sort(key=lambda f: float(np.hypot(*(f[2] - hit))))
        if len(found) > 1 and found[0][0] == found[1][0]:
            d0, d1 = (float(np.hypot(*(f[2] - hit))) for f in found[:2])
            ambiguous = d1 - d0 < o.doubles_margin_m
    elif len(found) > 1:
        # 打点が分からないと、同じ側の 2 人・両側の選手のどちらが打ったかは決められない
        return None
    s, p, xy, used = found[0]
    spread = float(np.median(np.hypot(*(used[["x", "y"]].to_numpy(float) - xy).T)))
    airborne = bool(used["airborne"].any()) if "airborne" in used else False
    return HitterEstimate(float(xy[0]), float(xy[1]), s, p, int(len(used)), airborne, spread, ambiguous)


def attach_hitters(shots: list[Shot], players: pd.DataFrame, o: HitterOptions | None = None) -> int:
    """ショットごとに、打つ人の足元（``hitter_x_m``・``hitter_y_m``）を入れる。入れた本数を返す。

    決められないショット（選手の位置がない・ダブルスでどちらか分からない）は空欄にする。
    """
    n = 0
    for s in shots:
        hit = (s.hit_x_m, s.hit_y_m) if s.hit_x_m is not None and s.hit_y_m is not None else None
        e = hitter_at(players, s.t_hit_s, s.side, hit, o)
        if e is None or e.ambiguous:
            s.hitter_x_m = s.hitter_y_m = None
            continue
        s.hitter_x_m, s.hitter_y_m = round(e.x, 3), round(e.y, 3)
        n += 1
    return n


def hitter_from_video(meta: Any, camera: Any, cfg: dict[str, Any], t_hit: float, detector: Any,
                      side: str = "h", near_xy: Any = None, window_s: float = 1.0, o_players: Any = None,
                      o: HitterOptions | None = None) -> HitterEstimate | None:
    """動画の ``t_hit`` の前後 ``window_s`` だけ選手を検出・追跡し、打った人の足元を出す（1 本の解析の画面で使う）。

    ``side`` は打った側（1 本の解析では打つ人の側を x < 0 にしているので "h"）、``near_xy`` は分かっていれば
    打つ人のだいたいの位置（ダブルスで 2 人のどちらかを選ぶのに使う）。
    """
    from smash_speed.players import detect_in_windows, track_between

    a, b = t_hit - window_s, t_hit + window_s
    people, frame_t = detect_in_windows(meta, camera, detector, [(a, b)], cfg, o_players)
    players = track_between(people, frame_t, a, b, camera, cfg, o_players)
    return hitter_at(players, t_hit, side, near_xy, o)


# =============================================================================
# 合成の足の動きでの精度
# =============================================================================
def synthetic_benchmark(n_seeds: int = 4, fps: float = 30.0, seed: int = 0, duration_s: float = 20.0,
                        o: HitterOptions | None = None, swing_widen: bool = False) -> dict[str, Any]:
    """合成の足の動き（``synth_players``。止まるたびに 1 回打ち、そのとき枠が横へ広がる）を 3 つのカメラで写し、
    打った時刻の足元の推定と、本当の足元との距離 [m] を手前・奥ごとに測る（``movement.synthetic_benchmark`` と同じカメラ）。
    ``swing_widen`` なら、打つときに腕の側の辺だけが出て枠の幅も広がる（``observe_players``）。"""
    from smash_speed.camera import look_at
    from smash_speed.synth_players import footwork_path, observe_players

    target = np.array([0.0, 0.0, 0.5])
    cams = {"back_high": look_at(np.array([-9.0, -5.5, 3.0]), target, 1500.0, 1920, 1080),
            "side_low": look_at(np.array([0.0, -8.0, 1.3]), target, 1100.0, 1920, 1080),
            "behind": look_at(np.array([-10.0, 0.0, 2.0]), target, 1600.0, 1920, 1080)}
    err: dict[str, list[float]] = {"h": [], "o": []}
    missed = {"h": 0, "o": 0}
    for cam in cams.values():
        for k in range(n_seeds):
            rng = np.random.default_rng(seed + k)
            t, feet_h = footwork_path(duration_s, fps, "h", rng)
            _, feet_o = footwork_path(duration_s, fps, "o", rng)
            feet = {"h": feet_h, "o": feet_o}
            players = observe_players(t, feet, cam, rng, swing_widen=swing_widen)
            for side, xy in feet.items():
                # 止まったコマの始まり（``observe_players`` が打ったとみなす所）
                speed = np.r_[0.0, np.hypot(*np.diff(xy, axis=0).T)] * fps
                still = speed < 0.05
                for i in np.flatnonzero(still & ~np.r_[False, still[:-1]]):
                    if not 0.5 < t[i] < t[-1] - 0.5:
                        continue
                    e = hitter_at(players, float(t[i]), side, o=o)
                    if e is None:
                        missed[side] += 1
                        continue
                    err[side].append(float(np.hypot(e.x - xy[i, 0], e.y - xy[i, 1])))
    res: dict[str, Any] = {}
    for side, v in err.items():
        a = np.array(v)
        res[side] = {"median_m": round(float(np.median(a)), 3), "p90_m": round(float(np.percentile(a, 90)), 3),
                     "n": len(a), "missed": missed[side]}
    return res
