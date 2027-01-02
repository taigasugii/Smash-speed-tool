"""基礎打ちの打球の選び直しで、1 本の音の時刻を少しずらしたとき、離れた打球がどれだけ変わるかを測る（合成）。

``pick_drill_hits`` は動画全体の値（打つ間隔・高さの真ん中・音の強さの目安など）を使って選ぶので、1 本の音が少しずれるだけで、
遠くの打球の有無や打った側が変わることがある。ここでは合成の基礎打ち（4 種類 × カメラ 2 つ）で、打球になった音を 1 本ずつ
±0.05・±0.16 秒ずらし、ずらした音から 3 秒より離れた打球のうち変わった数を数える。正解との再現率・適合率・側の正しさも出す。

見つけ方・選び方を直す前と後で 1 回ずつ動かして比べる。品質チェックには入っていない（測る道具）。約 3 分。
合成は 1 場面が短く、動画ごとに学ぶ音色（``drill_tone``）は使われない。音色の影響は実動画でしか測れない。

使い方::

    .venv\\Scripts\\python.exe agent\\checks\\drill_ripple.py               # 乱数 0〜3
    .venv\\Scripts\\python.exe agent\\checks\\drill_ripple.py --seeds 8     # 場面を増やす
"""

from __future__ import annotations

import argparse
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

KINDS = ("drive", "push_receive", "smash_receive", "clear")
CAMERAS = ("corner", "oblique")
FPS = 30.0
SHIFTS_S = (-0.16, -0.05, 0.05, 0.16)
FAR_S = 3.0             # ずらした音からこれより離れた打球だけを数える
SAME_S = 0.1            # ずらす前と後で同じ打球とみなす時刻の差
MATCH_S = 0.12          # 正解と組にする時刻の差
CLICKS = 6              # 1 場面でずらす音の数

Hits = list[tuple[float, str]]      # (時刻, 打った側)


def pair_hits(a: Hits, b: Hits, tol_s: float) -> list[tuple[int, int]]:
    """``a`` の各打球に、``tol_s`` 秒以内でいちばん近い、まだ組になっていない ``b`` の打球を組にする。"""
    pairs: list[tuple[int, int]] = []
    free = set(range(len(b)))
    for i, (t, _) in enumerate(a):
        j = min(free, key=lambda k: abs(b[k][0] - t), default=None)
        if j is not None and abs(b[j][0] - t) <= tol_s:
            free.discard(j)
            pairs.append((i, j))
    return pairs


def far_changes(before: Hits, after: Hits, t0: float) -> tuple[int, int]:
    """``t0`` から ``FAR_S`` 秒より離れた打球のうち、（有無の変わった数, 打った側の変わった数）。"""
    a, b = ([h for h in hits if abs(h[0] - t0) > FAR_S] for hits in (before, after))
    pairs = pair_hits(a, b, SAME_S)
    return len(a) + len(b) - 2 * len(pairs), sum(a[i][1] != b[j][1] for i, j in pairs)


def measure(job: tuple[str, str, int]) -> dict[str, int]:
    """1 場面を作り、そのままと音を 1 本ずらしたときの打球を比べる。"""
    from smash_speed.config import load_config
    from smash_speed.physics import PhysicsParams
    from smash_speed.shot_list import drill_shot_hits, shuttle_tracks
    from smash_speed.synth_drill import DrillOptions, make_drill_scene, observe_drill
    from smash_speed.synth_rally import named_rally_camera

    kind, camera, seed = job
    cfg = load_config()
    rng = np.random.default_rng([seed, 77, len(kind)])
    cam = named_rally_camera(camera, cfg)
    opt = DrillOptions(n_streaks=5, streak_hits=(3, 16), pause_s=(2.5, 6.0))
    obs = observe_drill(make_drill_scene(rng, PhysicsParams.from_config(cfg), kind, opt), cam, FPS, rng, opt)
    det = shuttle_tracks(obs.det, cam, cfg)[0]

    def hits(onsets: list) -> Hits:
        return [(h.t, h.side) for h in drill_shot_hits(det, FPS, onsets, cam, obs.players) or []]

    truth = list(obs.truth.hits.itertuples(index=False, name=None))
    base = hits(obs.onsets)
    pairs = pair_hits(truth, base, MATCH_S)
    out = {"n_true": len(truth), "n_hits": len(base), "matched": len(pairs),
           "side_ok": sum(truth[i][1] == base[j][1] for i, j in pairs),
           "shifts": 0, "shifts_changed": 0, "seen": 0, "presence": 0, "side": 0}
    heard = [i for i, (t, _) in enumerate(obs.onsets) if any(abs(t - 0.03 - h[0]) < 0.07 for h in base)]
    picked = np.random.default_rng(5).choice(heard, min(CLICKS, len(heard)), replace=False) if heard else []
    for i, shift in itertools.product(sorted(picked), SHIFTS_S):
        t0, strength = obs.onsets[i]
        moved = sorted([*obs.onsets[:i], (t0 + shift, strength), *obs.onsets[i + 1:]])
        presence, side = far_changes(base, hits(moved), t0)
        out["shifts"] += 1
        out["shifts_changed"] += presence + side > 0
        out["seen"] += sum(abs(h[0] - t0) > FAR_S for h in base)
        out["presence"] += presence
        out["side"] += side
    return out


def summarize(rows: list[dict[str, int]]) -> str:
    """場面ごとの数を足して、読める文にする。"""
    s = {k: sum(r[k] for r in rows) for k in rows[0]}

    def ratio(a: str, b: str) -> float:
        return s[a] / max(s[b], 1)

    return (f"{len(rows)} 場面・ずらした {s['shifts']} 回：離れた打球が変わった回 {s['shifts_changed']}"
            f"（{ratio('shifts_changed', 'shifts'):.1%}）・有無 {s['presence']} 本・側 {s['side']} 本"
            f"（離れた打球の {(s['presence'] + s['side']) / max(s['seen'], 1):.2%}）\n"
            f"ずらす前の正しさ：再現率 {ratio('matched', 'n_true'):.3f}・適合率 {ratio('matched', 'n_hits'):.3f}"
            f"・側 {ratio('side_ok', 'matched'):.3f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=4, help="乱数の数（場面は この数 × 8）")
    ap.add_argument("--jobs", type=int, default=6, help="並べて動かす数")
    args = ap.parse_args()
    jobs = list(itertools.product(KINDS, CAMERAS, range(args.seeds)))
    with ProcessPoolExecutor(args.jobs) as ex:
        print(summarize(list(ex.map(measure, jobs))))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
