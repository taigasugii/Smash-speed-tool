"""基礎打ちの打球を選ぶ点の係数（``smash_speed/drill_pick_model.json``）を作る（ROADMAP G2f）。

学習に使うのは、カメラ・雑音・打球音を場面ごとに変えた合成の基礎打ちだけ（測るときの乱数 0〜7 とは別。実動画の正解は使わない）：
- ふつうの場面（乱数 100〜119）：3〜18 本続き、間は 2〜8 秒
- とぎれの多い場面（乱数 200〜219）：1〜14 本続き、間は 0.2〜5 秒で、間に拾う・つく・投げる動きと音を足す（``add_pickups``）
点は、ふつうの場面だけで学習した網と、両方で学習した網の平均。前者は見落としが、後者はとぎれの間の余分な打球が少ない。

    .venv\\Scripts\\python.exe agent\\train_drill_pick.py

場面は ``outputs/drill_pick/`` に置いて使い回す（1 場面 1 分ほど。160 場面を 5 つずつで約 45 分。学習は 2 分ほど）。
"""

from __future__ import annotations

import argparse
import json
import pickle
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from smash_speed.drill import drill_rule_hits, drill_tracks
from smash_speed.drill_pick import MODEL_FILE, PickModel, candidates, features

KINDS = ("drive", "push_receive", "smash_receive", "clear")
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "outputs" / "drill_pick"
SEEDS, PAUSE_SEEDS = range(100, 120), range(200, 220)   # ふつうの場面・とぎれの多い場面の乱数
TOL_S = 0.05                                            # 候補を正解の打球とみなす時刻の差 [s]


def random_scene(seed: int, kind: str, pauses: bool = False) -> dict[str, Any]:
    """カメラ・検出の雑音・打球音を乱数で変えた、合成の基礎打ち 1 場面の観測と正解。``pauses`` ならとぎれの多い場面。"""
    from smash_speed.config import load_config
    from smash_speed.physics import PhysicsParams
    from smash_speed.synth_clutter import ClutterOptions
    from smash_speed.synth_drill import DrillOptions, make_drill_scene, observe_drill
    from smash_speed.synth_rally import look_at

    phys = PhysicsParams.from_config(load_config())
    u = np.random.default_rng([seed, 99, len(kind)]).uniform
    cam = look_at(np.array([u(-2.5, 0.5), u(-6, -4), u(1.0, 1.9)]), np.array([u(0.8, 3.0), u(0.0, 1.0), u(1.8, 2.7)]),
                  u(600, 900), 1920, 1080)
    quiet = u(10, 30)
    clutter = ClutterOptions(
        neighbor=False, noise_px=u(0.7, 3), dropout=u(0.03, 0.25), occlusion_s=(u(0, 0.06), u(0, 0.1)),
        burst_per_s=u(0, 0.6), racket_p=u(0.1, 0.9), racket_link_p=u(0, 0.4), body_p=u(0.1, 0.7),
        audio_strength=(quiet, quiet * u(2, 6)), audio_miss_p=u(0, 0.08), other_sounds_per_s=u(0.2, 1.2),
        other_sounds=(5.0, quiet * u(1, 3)))
    o = (DrillOptions(n_streaks=8, streak_hits=(1, 14), pause_s=(0.2, 5.0), clutter=clutter) if pauses else
         DrillOptions(n_streaks=5, streak_hits=(3, 18), pause_s=(2.0, 8.0), clutter=clutter))
    ob = observe_drill(make_drill_scene(np.random.default_rng([seed, len(kind), 0]), phys, kind, o), cam, 30.0,
                       np.random.default_rng([seed, 5, 0]), o)
    det, _ = drill_tracks(ob.det.drop(columns=["source"], errors="ignore"), cam.width)
    return {"det": det, "fps": 30.0, "onsets": ob.onsets, "size": (cam.width, cam.height),
            "t": ob.truth.hits.t.to_numpy(float), "side": ob.truth.hits.side.tolist()}


def add_pickups(d: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """打球の間が 2.9 秒より空いた所に、シャトルを拾う・つく・投げる動き（検出）と、小さい音を足す。"""
    det = d["det"].copy().reset_index(drop=True)
    t, x, y = (det[c].to_numpy(float).copy() for c in ("timestamp", "x_px", "y_px"))
    vis = det.visible.to_numpy().copy()
    w, h = d["size"]
    onsets, u = list(d["onsets"]), rng.uniform
    loud = float(np.median([s for _, s in onsets])) if onsets else 20.0

    def put(ts: np.ndarray, px: np.ndarray, py: np.ndarray, p: float = 0.9) -> None:
        for a, b, c in zip(ts, px, py):
            i = int(np.argmin(np.abs(t - a)))
            if not vis[i] and u() < p and 0 <= b < w and 0 <= c < h:
                x[i], y[i], vis[i] = b + rng.normal(0, 2), c + rng.normal(0, 2), 1

    hits = np.sort(d["t"])
    for a, b in [(p + u(0.8, 1.5), q - u(0.3, 0.8)) for p, q in zip(hits[:-1], hits[1:]) if q - p > 2.9]:
        c = a
        while c < b - 0.3:
            what = rng.choice(["toss", "carry", "throw", "none"], p=[0.35, 0.25, 0.15, 0.25])
            span = min(u(0.4, 1.5), b - c)
            cx, cy = u(0.05, 0.95) * w, u(0.45, 0.95) * h
            if what == "toss":        # ラケットでつく：上下に動き、当てるたびに音
                n, p, up, dx = int(rng.integers(1, 4)), u(0.35, 0.7), u(0.03, 0.15) * h, rng.normal(0, 0.08) * w
                span = n * p
                ts = np.arange(c, min(c + span, b), 1 / d["fps"])
                f = ((ts - c) % p) / p
                put(ts, cx + dx * (ts - c), cy - 4 * up * f * (1 - f))
                onsets += [(c + j * p + u(0, 0.03), loud * u(0.1, 0.7)) for j in range(n + 1)
                           if c + j * p < b and u() < 0.6]
            elif what == "carry":     # 手に持って動く
                ts, r = np.arange(c, c + span, 1 / d["fps"]), u(1, 5, 2)
                put(ts, cx + 0.06 * w * np.sin(r[0] * (ts - c)), cy + 0.06 * h * np.cos(r[1] * (ts - c)), 0.7)
            elif what == "throw":     # 相手へ投げる・ラケットで送る
                span = min(u(0.4, 0.9), b - c)
                ts = np.arange(c, c + span, 1 / d["fps"])
                f, to, up = (ts - c) / span, u(0.05, 0.95) * w, u(0.05, 0.3) * h
                put(ts, cx + (to - cx) * f, cy - 4 * up * f * (1 - f))
            c += span + u(0.1, 0.8)
        onsets += [(u(a, b), loud * u(0.1, 0.7)) for _ in range(rng.poisson(0.6 * max(b - a, 0.0)))]
    det["x_px"], det["y_px"], det["visible"] = x, y, vis
    return {**d, "det": det, "onsets": sorted((float(a), float(b)) for a, b in onsets)}


def labelled(d: dict[str, Any], tol_s: float, name: str) -> pd.DataFrame:
    """候補の特徴に、正解の打球かどうか（``label``。正解の近くなのに選ばれなかった候補は -1）と打った側を付けた表。"""
    rule = drill_rule_hits(d["det"], d["fps"], d["onsets"], d["size"])
    cands, _ = candidates(d["det"], d["fps"], d["onsets"], d["size"])
    f = features(cands, d["det"], d["fps"], d["size"], rule)
    t, truth = np.array([c.t for c in cands]), d["t"]
    gap = np.abs(t[:, None] - truth[None])
    label, side = np.where(gap.min(1) <= tol_s, -1, 0), np.full(len(t), "", object)
    used: set[int] = set()
    for i, j in sorted(np.argwhere(gap <= tol_s).tolist(), key=lambda p: gap[p[0], p[1]]):
        if label[i] != 1 and j not in used:
            label[i], side[i] = 1, d["side"][j]
            used.add(j)
    return f.assign(t=t, label=label, truth_side=side, source=name)


def _table(a: tuple[int, str]) -> pd.DataFrame:
    seed, kind = a
    path = CACHE / f"{seed}_{kind}.pkl"
    if not path.exists():
        path.write_bytes(pickle.dumps(random_scene(seed, kind, seed in PAUSE_SEEDS)))
    d = pickle.loads(path.read_bytes())
    if seed in PAUSE_SEEDS:
        d = add_pickups(d, np.random.default_rng([seed, len(kind)]))
    return labelled(d, TOL_S, path.stem)


def _fit_net(x: np.ndarray, y: np.ndarray, w: np.ndarray, hidden: int, l2: float, seed: int) -> dict[str, np.ndarray]:
    d = x.shape[1]

    def unpack(b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        return b[:d * hidden].reshape(d, hidden), b[d * hidden:-hidden - 1], b[-hidden - 1:-1], b[-1]

    def loss(b: np.ndarray) -> tuple[float, np.ndarray]:
        m, c, v, e = unpack(b)
        a = np.tanh(x @ m + c)
        z = a @ v + e
        g = w * (1.0 / (1.0 + np.exp(-z)) - y)
        back = g[:, None] * v * (1 - a ** 2)
        value = np.sum(w * (np.logaddexp(0, z) - y * z)) + l2 * (np.sum(m ** 2) + np.sum(v ** 2))
        return float(value), np.concatenate([(x.T @ back + 2 * l2 * m).ravel(), back.sum(0), a.T @ g + 2 * l2 * v,
                                             [g.sum()]])

    b0 = np.random.default_rng(seed).normal(0, 0.1, d * hidden + 2 * hidden + 1)
    m, c, v, e = unpack(minimize(loss, b0, jac=True, method="L-BFGS-B", options={"maxiter": 400}).x)
    return {"w": m, "c": c, "v": v, "b": np.array(e)}


def fit_pick_model(groups: list[list[pd.DataFrame]], hidden: int = 16, l2: float = 3.0, n_nets: int = 3) -> PickModel:
    """候補の表から係数を求める。``groups`` の 1 組ごとに ``n_nets`` 個ずつ網を学習する（点は全部の平均）。"""
    d = pd.concat([t for g in groups for t in g], ignore_index=True).drop_duplicates(["source", "t"])
    d = d[d.label >= 0].reset_index(drop=True)
    cols = [c for c in d.columns if c not in {"t", "label", "truth_side", "source", "rule"} and not c.startswith("D_")]
    side_cols = [c for c in d.columns if c.startswith("D_")]
    x = d[cols].to_numpy(float)
    mean, scale = x.mean(0), x.std(0) + 1e-6
    q, y = np.clip((x - mean) / scale, -4, 4), d.label.to_numpy(float)
    nets = []
    for g in groups:
        m = d.source.isin([t.source.iloc[0] for t in g]).to_numpy()
        nets += [_fit_net(q[m], y[m], np.ones(int(m.sum())), hidden, l2, s) for s in range(n_nets)]
    # 飛んだ向き：軸の正負は動画ごとに決まらないので、動画ごとに合う方へそろえる
    g = d[(d.label == 1) & d.truth_side.isin(["h", "o"])].reset_index(drop=True)
    sign = np.where(g.truth_side == "h", 1.0, -1.0)
    turn = (g["D_a0.35"] - g["D_b0.35"]).to_numpy(float)
    for s in g.source.unique():
        m = (g.source == s).to_numpy()
        sign[m] *= np.sign(np.sum(sign[m] * turn[m])) or 1.0
    k = g[side_cols].to_numpy(float) * sign[:, None]
    side = minimize(lambda b: float(np.sum(np.logaddexp(0, -k @ b)) + 0.5 * b @ b), np.zeros(k.shape[1])).x
    return PickModel(cols, mean, scale, nets, side_cols, side)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="基礎打ちの打球を選ぶ点の係数を作る")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--out", type=Path, default=MODEL_FILE)
    a = ap.parse_args(argv)
    CACHE.mkdir(parents=True, exist_ok=True)
    with Pool(a.jobs) as pool:
        plain, paused = (pool.map(_table, [(s, k) for s in seeds for k in KINDS], chunksize=1)
                         for seeds in (SEEDS, PAUSE_SEEDS))
    model = fit_pick_model([plain, plain + paused])
    model.info = {"scenes": len(plain) + len(paused), "hits": int(sum((t.label == 1).sum() for t in plain + paused))}
    a.out.write_text(json.dumps(model.to_json(), ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"{a.out}（{a.out.stat().st_size / 1024:.0f} KB）：{json.dumps(model.info, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
