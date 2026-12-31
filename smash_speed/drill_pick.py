"""基礎打ちの打球を、候補の点・打つ向きの交互・打つ間から、並びごと選ぶ（ROADMAP G2f）。

``hits.find_hits`` は候補を 1 つずつ決まりで残す・捨てるので、向きの変化が小さく音も弱い打球を落とし、合成の基礎打ちでは
再現率が 0.79 で止まっていた（候補の中には 0.98 以上入っている）。練習は 2 人が交互に、ほぼ決まった間で打つので、並びごと決める。

1. 候補（``candidates``）：打球音すべてと、しきい値を下げて探した軌道の変化。0.08 秒以内の音と変化は 1 つにする。
2. 点（``features``・``PickModel``）：音の強さ、前後 0.1〜0.8 秒のシャトルの動きなどから、打球らしさ（対数オッズ）と、
   どちらへ飛んだか（対数オッズ）を出す。飛ぶ向きの軸は、続けて打った 2 本の後の速度が逆を向く方向として、動画ごとに
   自分で決める（``flight_axis``。コート合わせも人の検出も要らない）。
3. 並び（``pick_sequence``）：点の和が大きく、飛ぶ向きが交互で、間がふだんの間に近い並びを動的計画法で選ぶ。見落とし・とぎれには
   決まった損を付ける。向きごとのふだんの間は、選んだ並びから求め直す（スマッシュとレシーブは間が 2 種類ある）。

4. とぎれ（``PickOptions.pause_score``）：決まりの打球でとぎれとみた間（``drill.split_streaks``）と、長く空いた間に足す打球は、点の高いものだけ
   残す。練習では、とぎれてから次の球出しまでが短く、その間の拾う・つく音がふだんの間に合って見えるため。

点の重みは ``drill_pick_model.json``。``agent/train_drill_pick.py`` が、雑音・カメラを変えた合成の基礎打ちだけから作る（実動画の
正解は使わないので、4 本とも確かめに使える）。中身は 1 段の小さなニューラルネットの係数だけ。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from smash_speed.drill_tone import sound_shapes, tone_scores
from smash_speed.hits import Hit, TrackBreak, _visible_points, track_breaks

MODEL_FILE = Path(__file__).with_name("drill_pick_model.json")

MATCH_S = 0.08             # 打球音と軌道の変化を 1 つの候補にする時刻の差 [s]
BREAK_SCALE = 0.5          # 軌道の変化を探すしきい値の倍（``track_breaks`` の threshold_scale）
WINDOWS_S = (0.1, 0.2, 0.35)
KINDS = ("track", "track_gap", "track_start", "track_edge")
RULE_S = 0.09              # 今までの決まりの打球と同じとみなす時刻の差 [s]
MIN_RULE_HITS = 10         # 決まりで見つけた「音と軌道のそろった」打球がこれより少なければ、軸とふつうの強さが決まらないので使わない


@dataclass
class PickOptions:
    """並びの選び方。点は対数オッズ、間は秒。"""

    bias: float = 0.0          # 候補を打球とみなす点の下限
    z_cap: float = 8.0         # 1 つの候補の点の上限（大きさ）。rule_bonus と同じ 4 では、決まりで見つけた球が弱くても強くても同じ点になり、
                               # 間や向きに合う弱い球が、本当の打球の代わりに選ばれていた
    rule_bonus: float = 4.0    # 今までの決まり（``find_hits`` など）でも打球だった候補に足す点
    pause_score: float = 4.5   # 決まりの打球でとぎれとみた間に足す打球の点の下限（拾う・つく音で前後の打ち合いがつながるのを防ぐ）
    long_gap: float = 2.5      # 決まりの打球の間がふだん（中央値）のこの倍より長ければ、とぎれかもしれないとみる（1 本の見落としなら 2 倍ほど）
    side_weight: float = 1.0   # 飛んだ向きと並びの向きが合わないときの損の倍
    sigma: float = 0.35        # 打つ間のばらつき（対数の標準偏差）
    gap_cap: float = 12.0      # 間がふだんと違うときの損の上限
    miss: float = 3.0          # 間に打球の見落としが 1 本あるとみなす損
    restart: float = 2.5       # とぎれて新しく始まったとみなす損
    restart_factor: float = 1.6  # とぎれとみなせる、ふだんの間（長い方）に対する倍
    min_gap_s: float = 0.25    # これより近い 2 本は選ばない
    link_s: float = 8.0        # これより離れた打球はつながない
    n_iter: int = 3
    tone_weight: float = 1.5   # 打球音の音色の点（``drill_tone``）を足す倍（0 なら使わない）
    tone_cap: float = 4.0      # 音色の点の上限（大きさ）


# =============================================================================
# 候補と特徴
# =============================================================================
@dataclass
class Candidate:
    t: float                   # 時刻 [s]（打球音があれば、音の遅れを引いた時刻）
    strength: float            # 打球音の強さ（なければ 0）
    brk: TrackBreak | None     # 軌道の変化（なければ None）


def candidates(det: pd.DataFrame, fps: float, onsets: list[tuple[float, float]], frame_size: tuple[int, int]
               ) -> tuple[list[Candidate], float]:
    """打球の候補（時刻の順）と、音が届くまでの遅れ [s]。"""
    brs = track_breaks(det, fps, threshold_scale=BREAK_SCALE, frame_size=frame_size, min_interval_s=0.12)
    ta = np.array([t for t, _ in onsets], float)
    lag = 0.0
    if len(ta):
        d = [float(ta[np.argmin(np.abs(ta - b.t))] - b.t) for b in brs
             if b.kind == "track" and b.score * BREAK_SCALE >= 1.0]
        d = [x for x in d if abs(x) <= MATCH_S]
        lag = float(np.median(d)) if len(d) >= 3 else 0.0
    tb = np.array([b.t for b in brs], float)
    used: set[int] = set()
    out = []
    for t, s in onsets:
        k = int(np.argmin(np.abs(tb - (t - lag)))) if len(tb) else -1
        near = k >= 0 and abs(tb[k] - (t - lag)) <= MATCH_S
        if near:
            used.add(k)
        out.append(Candidate(float(t - lag), float(s), brs[k] if near else None))
    out += [Candidate(float(b.t), 0.0, b) for k, b in enumerate(brs) if k not in used]
    return sorted(out, key=lambda c: c.t), lag


def _slope(t: np.ndarray, uv: np.ndarray) -> np.ndarray | None:
    """点の並びの平均の速度 [px/s]（1 次式）。2 点に満たなければ None。"""
    if len(t) < 2:
        return None
    s = t - t.mean()
    return (s @ (uv - uv.mean(0))) / max(float(s @ s), 1e-12)


def flight_axis(times: np.ndarray, t: np.ndarray, uv: np.ndarray, max_gap_s: float = 2.2) -> np.ndarray:
    """打ち合いの向き（画像の上の単位ベクトル。正負は決まらない）：続けて打った 2 本の後の速度が、いちばん逆を向く方向。"""
    v: list[np.ndarray | None] = []
    for a, b in zip(times[:-1], times[1:]):
        i, j = np.searchsorted(t, [a + 0.02, min(a + 0.35, b - 0.02)])
        s = _slope(t[i:j], uv[i:j]) if j - i >= 3 else None
        n = 0.0 if s is None else float(np.linalg.norm(s))
        v.append(s / n if n > 0 else None)
    m = np.zeros((2, 2))
    for k in range(len(v) - 1):
        if times[k + 1] - times[k] < max_gap_s and v[k] is not None and v[k + 1] is not None:
            m += np.outer(v[k], v[k + 1]) + np.outer(v[k + 1], v[k])
    return np.linalg.eigh(m)[1][:, 0] if m.any() else np.array([1.0, 0.0])


def features(cands: list[Candidate], det: pd.DataFrame, fps: float, frame_size: tuple[int, int],
             rule: list[Hit]) -> pd.DataFrame:
    """候補ごとの特徴の表。速さは動画のふつうの速さ、音は決まりで見つけた打球の音の中央値、高さはその打球の高さと比べる。

    ``D_`` で始まる列は飛んだ向きの手がかり（軸の正負で符号が変わる）で、打球らしさの点には使わない。
    """
    t, uv = _visible_points(det)
    order = np.argsort(t, kind="stable")
    t, uv = t[order], uv[order]
    width, height = float(frame_size[0]), float(frame_size[1])
    axis = flight_axis(np.array([h.t for h in rule if h.method == "audio+track"]), t, uv)
    dt = np.diff(t)
    ok = (dt < 0.08) & (dt > 0)
    v0 = float(np.quantile(np.linalg.norm(np.diff(uv, axis=0)[ok], axis=1) / dt[ok], 0.6)) if ok.any() else width
    v0 = max(v0, 1.0)
    heard = [h.audio_strength for h in rule if h.audio_strength > 0]
    ref = float(np.median(heard)) if heard else 20.0
    rule_t = np.array([h.t for h in rule], float)

    def span(a: float, b: float) -> tuple[int, int]:
        i, j = np.searchsorted(t, [a, b])
        return int(i), int(j)

    ys = []
    for h in rule:
        i, j = span(h.t - 0.1, h.t + 0.1)
        if j > i:
            ys.append(float(np.median(uv[i:j, 1])))
    y_mid, y_low = np.quantile(ys, [0.5, 0.95]) if len(ys) > 5 else (height / 2, height)
    y_scale = max(float(y_low - y_mid), 1.0)
    tc_all = np.array([c.t for c in cands])
    s_all = np.array([c.strength for c in cands])

    def rel(v: float) -> float:
        return float(np.clip(v / v0, -4.0, 4.0))

    def geo(a: float, b: float) -> float:
        """向きが変わっていれば正（両側の動きの大きさの相乗平均）。"""
        return float(-np.sign(a * b) * np.sqrt(abs(a * b)))

    rows = []
    for n, c in enumerate(cands):
        tc, score = c.t, min(BREAK_SCALE * c.brk.score, 6.0) if c.brk else 0.0
        near = (np.abs(tc_all - tc) < 0.35) & (s_all > 0)
        near[n] = False
        r: dict[str, Any] = {
            "loud": np.log((c.strength + 1) / (ref + 1)) if c.strength > 0 else -3.0, "heard": float(c.strength > 0),
            "loud_near": float(np.log((s_all[near].max() + 1) / (ref + 1))) if near.any() else -3.0,
            "score": score, "score_heard": score * (c.strength > 0),
            "dt_sound": abs(tc - c.brk.t) if c.brk and c.strength > 0 else 0.0,
            **{f"kind_{k}": float(c.brk is not None and c.brk.kind == k) for k in KINDS}}
        for w in WINDOWS_S:
            i0, i1 = span(tc - w, tc - 0.01)
            j0, j1 = span(tc + 0.01, tc + w)
            vb, va = _slope(t[i0:i1], uv[i0:i1]), _slope(t[j0:j1], uv[j0:j1])
            ub, ua = (0.0 if v is None else rel(float(v @ axis)) for v in (vb, va))
            both = vb is not None and va is not None
            r.update({f"seen_b{w}": (i1 - i0) / (w * fps), f"seen_a{w}": (j1 - j0) / (w * fps),
                      f"D_b{w}": ub, f"D_a{w}": ua, f"along_b{w}": abs(ub), f"along_a{w}": abs(ua),
                      f"down_b{w}": 0.0 if vb is None else rel(float(vb[1])),
                      f"down_a{w}": 0.0 if va is None else rel(float(va[1])),
                      f"speed_b{w}": 0.0 if vb is None else rel(float(np.linalg.norm(vb))),
                      f"speed_a{w}": 0.0 if va is None else rel(float(np.linalg.norm(va))),
                      f"cos{w}": float(vb @ va / (np.linalg.norm(vb) * np.linalg.norm(va) + 1e-9)) if both else 0.0,
                      f"reverse{w}": geo(ub, ua), f"jump{w}": rel(float(np.linalg.norm(va - vb))) if both else 0.0,
                      f"jump_down{w}": rel(float(va[1] - vb[1])) if both else 0.0, f"both{w}": float(both)})
        i, j = span(tc - 0.1, tc + 0.1)
        r["low"] = float(np.clip((np.median(uv[i:j, 1]) - y_mid) / y_scale, -3, 3)) if j > i else 0.0
        k = int(np.argmin(np.abs(t - tc)))
        r["blank"] = min(abs(float(t[k]) - tc), 1.0)
        r["edge"] = max(0.0, min(uv[k, 0], width - uv[k, 0], uv[k, 1], height - uv[k, 1])) / width
        i, j = span(tc - 1.0, tc + 1.0)
        r["spread"] = float(np.linalg.norm(np.ptp(uv[i:j], axis=0))) / width if j > i else 0.0
        for name, (i, j) in (("b", span(tc - 0.8, tc)), ("a", span(tc + 1e-6, tc + 0.8))):
            d = float((uv[j - 1] - uv[i]) @ axis) / width if j - i >= 3 else 0.0
            r[f"D_{name}_far"], r[f"along_{name}_far"] = d, abs(d)
            r[f"lowest_{name}"] = float(np.clip((uv[i:j, 1].max() - y_mid) / y_scale, -3, 3)) if j > i else 0.0
        r["reverse_far"] = geo(r["D_b_far"], r["D_a_far"])
        r["rule"] = float(len(rule_t) > 0 and np.abs(rule_t - tc).min() <= RULE_S)
        rows.append(r)
    return pd.DataFrame(rows)


# =============================================================================
# 点
# =============================================================================
@dataclass
class PickModel:
    """打球らしさ（1 段のニューラルネットの平均）と飛んだ向き（1 次式）の係数。"""

    columns: list[str]
    mean: np.ndarray
    scale: np.ndarray
    nets: list[dict[str, np.ndarray]]      # w (d, h), c (h,), v (h,), b ()
    side_columns: list[str]
    side_weights: np.ndarray
    info: dict[str, Any] = field(default_factory=dict)

    def score(self, f: pd.DataFrame) -> np.ndarray:
        x = np.clip((f[self.columns].to_numpy(float) - self.mean) / self.scale, -4.0, 4.0)
        return np.mean([np.tanh(x @ n["w"] + n["c"]) @ n["v"] + n["b"] for n in self.nets], axis=0)

    def side(self, f: pd.DataFrame) -> np.ndarray:
        return f[self.side_columns].to_numpy(float) @ self.side_weights

    def to_json(self) -> dict[str, Any]:
        def r(a: Any) -> Any:
            return np.vectorize(lambda x: float(f"{x:.5g}"))(np.asarray(a, float)).tolist()

        return {"info": self.info, "columns": self.columns, "mean": r(self.mean), "scale": r(self.scale),
                "nets": [{k: r(v) for k, v in n.items()} for n in self.nets],
                "side_columns": self.side_columns, "side_weights": r(self.side_weights)}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "PickModel":
        return cls(d["columns"], np.array(d["mean"]), np.array(d["scale"]),
                   [{k: np.array(v) for k, v in n.items()} for n in d["nets"]],
                   d["side_columns"], np.array(d["side_weights"]), d.get("info", {}))


@lru_cache(maxsize=2)
def load_pick_model(path: Path = MODEL_FILE) -> PickModel | None:
    """点の係数。ファイルがなければ None（今までの決まりだけで打球を見つける）。"""
    return PickModel.from_json(json.loads(Path(path).read_text(encoding="utf-8"))) if Path(path).exists() else None


# =============================================================================
# 並び
# =============================================================================
def pick_sequence(t: np.ndarray, z: np.ndarray, e: np.ndarray, o: PickOptions | None = None
                  ) -> tuple[list[tuple[int, int]], np.ndarray]:
    """候補の時刻 ``t``・打球らしさ ``z``・飛んだ向き ``e``（+ の向きの対数オッズ）から、いちばんありそうな並びを選ぶ。

    Returns: 選んだ（候補の番号、向き 0 = +・1 = −）の並びと、向きごとのふだんの間 [s]（その向きに打ってから次の打球まで）。
    """
    o = o or PickOptions()
    n = len(t)
    if n == 0:
        return [], np.array([1.0, 1.0])
    z = np.clip(z, -o.z_cap, o.z_cap) - o.bias
    node = np.stack([z + o.side_weight * np.minimum(0.0, e), z + o.side_weight * np.minimum(0.0, -e)], axis=1)
    d = np.diff(t[z > 0])
    d = d[(d > 0.3) & (d < 3.0)]
    mu = np.full(2, float(np.median(d)) if len(d) else 1.0)
    path: list[tuple[int, int]] = []

    def fit(gap: np.ndarray, m: float, sigma: float) -> np.ndarray:
        return -0.5 * (np.log(gap / m) / sigma) ** 2

    for _ in range(max(o.n_iter, 1)):
        total = np.full((n, 2), -np.inf)
        back = np.full((n, 2, 2), -1)
        best_v, best_at = np.full(n, -np.inf), np.full((n, 2), -1)   # その候補までの、いちばん良い終わり方
        full = float(mu.sum())
        for j in range(n):
            i0 = int(np.searchsorted(t, t[j] - o.link_s))
            i1 = int(np.searchsorted(t, t[j] - o.min_gap_s, side="right"))
            gap = t[j] - t[i0:i1]
            for s in (0, 1):
                best, at = 0.0, (-1, -1)
                if i0 > 0 and best_v[i0 - 1] - o.restart > best:      # 長く空いた後の始まり
                    best, at = best_v[i0 - 1] - o.restart, tuple(best_at[i0 - 1])
                for r in (0, 1):
                    if i1 <= i0:
                        break
                    if r != s:
                        c = np.maximum(np.maximum(fit(gap, mu[r], o.sigma), -o.gap_cap),
                                       -2 * o.miss + fit(gap, mu[r] + full, 0.7 * o.sigma))
                    else:
                        c = -o.miss + fit(gap, full, 0.7 * o.sigma)
                    c = np.where(gap > o.restart_factor * mu.max(), np.maximum(c, -o.restart), c)
                    v = total[i0:i1, r] + c
                    k = int(np.argmax(v))
                    if v[k] > best:
                        best, at = float(v[k]), (i0 + k, r)
                total[j, s], back[j, s] = best + node[j, s], at
            s = int(np.argmax(total[j]))
            if j and best_v[j - 1] >= total[j, s]:
                best_v[j], best_at[j] = best_v[j - 1], best_at[j - 1]
            else:
                best_v[j], best_at[j] = total[j, s], (j, s)
        path = []
        at = tuple(int(x) for x in best_at[-1])
        while at[0] >= 0:
            path.append(at)
            at = tuple(int(x) for x in back[at[0], at[1]])
        path.reverse()
        new = mu.copy()
        for s in (0, 1):
            d = np.array([t[b[0]] - t[a[0]] for a, b in zip(path[:-1], path[1:]) if a[1] == s and b[1] != s])
            d = d[d < 1.7 * mu[s]] if len(d) else d
            if len(d) >= 5:
                new[s] = float(np.median(d))
        if np.allclose(new, mu, rtol=0.01):
            break
        mu = new
    return path, mu


def pick_drill_hits(det: pd.DataFrame, fps: float, onsets: list[tuple[float, float]], frame_size: tuple[int, int],
                    rule: list[Hit], model: PickModel | None = None, o: PickOptions | None = None,
                    sound: tuple[np.ndarray, int] | None = None) -> list[Hit] | None:
    """候補から並びごと選んだ打球（打った側は空欄）。``rule`` は今までの決まりで見つけた打球。

    ``sound``（波形、サンプリング周波数。時刻 0 は ``onsets`` と同じ）があれば、一度選んだ並びからこの動画の打球音の音色を覚え、
    音色の点を足して選び直す（``drill_tone``）。
    音と軌道のそろった打球が ``MIN_RULE_HITS`` 本に満たない（短い動画・音のない動画）か、係数がなければ None。
    """
    model = model or load_pick_model()
    if model is None or sum(h.method == "audio+track" for h in rule) < MIN_RULE_HITS:
        return None
    from smash_speed.drill import split_streaks

    o = o or PickOptions()
    cands, lag = candidates(det, fps, onsets, frame_size)
    f = features(cands, det, fps, frame_size, rule)
    raw = model.score(f)
    z = raw + o.rule_bonus * f["rule"].to_numpy(float)
    tc, side = np.array([c.t for c in cands]), model.side(f)
    path, _ = pick_sequence(tc, z, side, o)
    if sound is not None and o.tone_weight > 0:
        heard = np.array([c.strength > 0 for c in cands])
        picked = np.zeros(len(cands), bool)
        picked[[i for i, _ in path]] = True
        tone = tone_scores(sound_shapes(*sound, np.where(heard, tc + lag, np.nan)), raw, picked)
        if tone is not None:
            tone = o.tone_weight * np.clip(tone, -o.tone_cap, o.tone_cap)
            # 音が別の物の音でも、軌道の変化は打球かもしれないので、下げるのは音だけの候補にする
            tone = np.where(np.array([c.brk is not None for c in cands]), np.maximum(tone, 0.0), tone)
            raw, z = raw + tone, z + tone
            path, _ = pick_sequence(tc, z, side, o)
    # とぎれかもしれない間：決まりの打球でとぎれとみた間と、ふだんの間の long_gap 倍より長い間
    tr = np.sort([h.t for h in rule])
    gaps = np.diff(tr)
    usual = float(np.median(gaps[gaps < o.link_s])) if (gaps < o.link_s).any() else 1.0
    rally = split_streaks([replace(h, side="") for h in rule], det, int(frame_size[0]), int(frame_size[1]))
    pauses = [(x, y) for x, y in zip(tr[:-1], tr[1:]) if y - x > o.long_gap * usual]
    pauses += list(zip(np.r_[-np.inf, rally.t_end], np.r_[rally.t_start, np.inf]))
    # ``t`` は音の遅れを引いた時刻、``t_audio`` は引く前（``Hit``）。引いた後を入れると、当てはめが打点の距離から遅れをもう一度引く
    out = []
    for i, _ in path:
        c = cands[i]
        if raw[i] <= o.pause_score and any(a + RULE_S < c.t < b - RULE_S for a, b in pauses):
            continue
        score = BREAK_SCALE * c.brk.score if c.brk else 0.0
        method = "audio" if c.brk is None else ("audio+track" if c.strength > 0 else c.brk.kind)
        out.append(Hit(c.t, method=method, score=score, audio_strength=c.strength,
                       confidence=round(float(np.clip(1.0 / (1.0 + np.exp(-z[i])), 0.05, 0.99)), 3),
                       t_track=c.brk.t if c.brk else None, t_audio=c.t + lag if c.strength > 0 else None))
    return out
