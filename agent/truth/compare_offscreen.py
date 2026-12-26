"""画面の外で打った球を拾う案（N13。製品には入れていない）を、増やした正解で測り直す（N13b）。

案の値は N13 で決めたまま（``PLAN``）。案は打球を足すだけで、前に見つけた打球は消さない。正解は AI が付けた仮のもの
（``IMG_528x_extra_hits.csv``、区間は ``drill_extra_windows.json``）。保存した検出（Git にない）が要る::

    python agent/truth/compare_offscreen.py --model <学習したモデルの検出のフォルダ> --base <ふつうの見つけ方の検出のフォルダ>

``outputs/drills`` の中身は、解析した時の見つけ方しだいで、どちらにもなる。同じ検出を 2 つに渡すと止まる。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from smash_speed import drill_pick as dp
from smash_speed.drill import IGNORE_NOTE, drill_rule_hits, load_drill_truth, score_drill_hits, split_streaks
from smash_speed.hits import Hit

HERE = Path(__file__).parent
SIZE = (3840, 2160)
PLAN = {"fill": 1.0, "fill_tol": 0.35, "unseen": 0.0, "time_tol": 0.4, "blank_s": 0.15, "share": 0.5}
UNSURE = "決められない"
MODES = ("迷う球は数えない", "迷う球も打球とする", "迷う球は打球でないとする")


def pick(det: pd.DataFrame, fps: float, onsets: list, plan: dict | None) -> np.ndarray:
    """打球の時刻。``plan`` がなければ、いまの ``pick_drill_hits`` と同じ選び方。"""
    o = dp.PickOptions()
    rule = drill_rule_hits(det, fps, onsets, SIZE)
    cand, _ = dp.candidates(det, fps, onsets, SIZE)
    f = dp.features(cand, det, fps, SIZE, rule)
    m = dp.load_pick_model()
    t, raw, e = np.array([h.t for h in cand]), m.score(f), m.side(f)
    path, mu = dp.pick_sequence(t, raw + o.rule_bonus * f["rule"].to_numpy(float), e, o)
    tr = np.sort([h.t for h in rule])
    g = np.diff(tr)
    usual = float(np.median(g[g < o.link_s])) if (g < o.link_s).any() else 1.0
    r = split_streaks([dp.replace(h, side="") for h in rule], det, *SIZE)
    pauses = [(a, b) for a, b in zip(tr[:-1], tr[1:]) if b - a > o.long_gap * usual]
    pauses += list(zip(np.r_[-np.inf, r.t_end], np.r_[r.t_start, np.inf]))
    keep = [raw[i] > o.pause_score or not any(a + dp.RULE_S < t[i] < b - dp.RULE_S for a, b in pauses) for i, _ in path]
    if plan is None:
        return np.sort([t[i] for (i, _), k in zip(path, keep) if k])

    # 残す：とぎれの間で外した球でも、シャトルが写らず、となりの打球との間がふだんどおりなら残す
    blank = f["blank"].to_numpy()
    unseen_side = []
    for side in (0, 1):
        b = [blank[i] >= 0.15 for (i, s), k in zip(path, keep) if k and s == side]
        unseen_side.append(bool(b) and np.mean(b) >= plan["share"])
    for q, (i, s) in enumerate(path):
        if keep[q] or raw[i] <= plan["unseen"] or blank[i] < plan["blank_s"] or not unseen_side[s]:
            continue
        after = q + 1 < len(path) and keep[q + 1] and path[q + 1][1] != s and min(
            abs(np.log((t[path[q + 1][0]] - t[i]) / x)) for x in mu) < plan["time_tol"]
        before = q > 0 and keep[q - 1] and path[q - 1][1] != s and abs(
            np.log((t[i] - t[path[q - 1][0]]) / mu[1 - s])) < plan["time_tol"]
        keep[q] = after or before
    kept = [p for p, k in zip(path, keep) if k]

    # 埋める：同じ向きが続き、間がふだんの 1 往復分なら、間の候補を 1 本足す
    out, full = [t[i] for i, _ in kept], mu.sum()
    for (i, a), (j, b) in zip(kept[:-1], kept[1:]):
        gap = t[j] - t[i]
        if a != b or abs(np.log(gap / full)) > plan["fill_tol"]:
            continue
        k = np.arange(i + 1, j)
        k = k[(t[k] - t[i] > o.min_gap_s) & (t[j] - t[k] > o.min_gap_s)]
        if len(k):
            w = raw[k] - 0.5 * ((t[k] - t[i] - gap * mu[a] / full) / (0.2 * full)) ** 2 + np.minimum(0, e[k] if a else -e[k])
            if w.max() > plan["fill"]:
                out.append(t[k[int(np.argmax(w))]])
    return np.sort(out)


def count(times: np.ndarray, truth: pd.DataFrame, windows: list[list[float]], mode: str = MODES[0]) -> np.ndarray:
    """（正しい, 余分, 見落とし）。画面の外の打球も数える。``mode`` は「決められない」の行の扱い。"""
    unsure = truth.note.astype(object).fillna("").str.contains(UNSURE, regex=False)
    if mode == MODES[0]:
        truth = truth.assign(note=truth.note.where(~unsure, IGNORE_NOTE))
    elif mode == MODES[2]:
        truth = truth[~unsure]
    q = score_drill_hits([Hit(float(x)) for x in times], truth, windows)
    tp = q["tp"] + q["off_tp"]
    return np.array([tp, q["n_found"] - tp, q["n_true"] + q["off_true"] - tp])


def spread(now: np.ndarray, new: np.ndarray, groups: list[str], n: int = 10000) -> dict[str, list[float]]:
    """区間を動画ごとに引き直した（bootstrap）ときの、後 − 前 の差の 95% の幅。"""
    rng = np.random.default_rng(0)
    g = np.array(groups)
    a, b = np.zeros((n, 3)), np.zeros((n, 3))
    for x in np.unique(g):
        i = rng.choice(np.flatnonzero(g == x), (n, int((g == x).sum())))
        a, b = a + now[i].sum(1), b + new[i].sum(1)
    d = {"見落とし": b[:, 2] - a[:, 2], "余分": b[:, 1] - a[:, 1],
         "再現率": b[:, 0] / (b[:, 0] + b[:, 2]) - a[:, 0] / (a[:, 0] + a[:, 2]),
         "適合率": b[:, 0] / (b[:, 0] + b[:, 1]) - a[:, 0] / (a[:, 0] + a[:, 1])}
    return {k: [round(float(v), 4) for v in np.percentile(x, (2.5, 97.5))] for k, x in d.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    a = ap.parse_args()
    extra = {k: (pd.read_csv(HERE / f"{k}_extra_hits.csv"), w)
             for k, w in json.loads((HERE / "drill_extra_windows.json").read_text(encoding="utf-8")).items()}
    seen: dict = {}
    for det_name, folder in (("学習したモデル", a.model), ("ふつうの見つけ方", a.base)):
        found = {}
        for name in extra:
            det, on = (pd.read_csv(folder / name / f"{x}.csv") for x in ("detections", "onsets"))
            fps = 1 / float(np.median(np.diff(np.unique(det.timestamp))))
            ons = list(zip(on.t, on.strength))
            found[name] = pick(det, fps, ons, None), pick(det, fps, ons, PLAN)
        if all(np.array_equal(p, q) for n in found for p, q in zip(found[n], seen.get(n, ()))) and seen:
            ap.error("--model と --base の検出が同じ")
        seen = found
        for title, data in (("前からの正解", load_drill_truth()), ("増やした正解", extra)):
            for mode in MODES if data is extra else MODES[:1]:
                rows = [(n, count(found[n][0], tr, [w], mode), count(found[n][1], tr, [w], mode))
                        for n, (tr, ws) in data.items() for w in ws]
                now, new = (np.array([r[i] for r in rows]) for i in (1, 2))
                names = [r[0] for r in rows]
                print(f"{det_name}・{title}（{mode}）：正しい・余分・見落とし 前 {now.sum(0)} → 後 {new.sum(0)}  "
                      f"差の幅 {spread(now, new, names)}")
                for n in data:
                    i = [k for k, x in enumerate(names) if x == n]
                    print(f"  {n}: {now[i].sum(0)} → {new[i].sum(0)}")
        for n, (tr, ws) in extra.items():
            for t in sorted(set(found[n][1].tolist()) - set(found[n][0].tolist())):
                if any(lo <= t <= hi for lo, hi in ws):
                    j = int(np.argmin(np.abs(tr.t_s - t)))
                    near = f"{tr.t_s[j]:.2f} {tr.note.astype(object).fillna('')[j]}" if abs(tr.t_s[j] - t) <= 0.3 else "正解なし"
                    print(f"  足した打球 {n} {t:.2f}：{near}")


if __name__ == "__main__":
    main()
