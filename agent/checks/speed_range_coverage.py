"""初速の範囲と確かさ（``speed_range.py``）が、合成の打球で本当に合っているかを測る（ROADMAP T2）。

品質チェックには入らない（名前が ``check_`` で始まらない。72 組で 1 時間ほど）。範囲・確かさ・当てはめを変えたときに手で動かす。

- ラリー：``synth_rally`` のラリーを 30・60・120・240 fps、カメラ 4 か所で観測する。落ちる速さ（3%）・音と映像のずれ（5 ms）・
  検出の揺れと抜け・足元（0.3 m）も変える。同じ番号のラリーは、どの fps でも同じ打球
- ネット：ドライブの打ち合いの 1 本がネットに当たって落ちる（``net_scene``）。次の打点は前の球が届いた所にする（つながっていないと、
  つなぎ目のずれが 1〜4 m になり、確かさが本当より低く出る）

使い方::

    .venv\\Scripts\\python.exe agent\\checks\\speed_range_coverage.py --scenes 36 --workers 5
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CAMERAS = ("side", "corner", "low", "oblique")
NET_CAMERAS = ("side", "oblique", "corner")
FPS = (30, 60, 120, 240)
NET = "net_fault"
MAX_RMS_FRAC = 0.01        # 一覧（``shot_list.analyze_hits``）と同じ、画像の上のずれの上限（画像の幅に対する割合）


def net_scene(rng: np.random.Generator, phys: Any, cam: Any, fps: float = 30.0, n: int = 6
              ) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """ドライブの打ち合い（最大 ``n`` 本）。1 本がネットに当たって落ち、1〜2 秒後に次の球が始まる。

    Returns: 検出の表と、打球ごとの ``t``・``side``・``speed``（初速 [m/s]）・``net``（ネットに当たったか）・``p0``
    """
    from smash_speed.physics import simulate, simulate_until_ground

    t, start, side = 1.0, None, "h" if rng.random() < 0.5 else "o"
    net_at = int(rng.integers(1, n))
    frames, hits = [], []
    tt = np.arange(0, 2.0, 0.002)
    for i in range(n):
        sg = 1.0 if side == "h" else -1.0
        p0 = start if start is not None else np.array([-sg * rng.uniform(3, 5), rng.uniform(-1.5, 1.5), rng.uniform(0.6, 1.9)])
        netted = i == net_at
        for _ in range(400):        # ネットに当たる（当たらず相手の打てる所へ届く）打ち方が出るまで引く
            speed, el, yaw = rng.uniform(70, 190) / 3.6, np.deg2rad(rng.uniform(-12, 22)), rng.normal(0, 0.12)
            v0 = speed * np.array([sg * np.cos(el) * np.cos(yaw), np.cos(el) * np.sin(yaw), np.sin(el)])
            p = simulate(p0, v0, 0.0, tt, phys)[0]
            k = int(np.argmax(p[:, 0] * sg > 0))
            if k == 0:
                continue
            if netted and 0.5 < p[k, 2] < 1.5:
                break
            if not netted and 1.6 < p[k, 2] < 2.8:
                e = int(np.argmax((p[:, 0] * sg > rng.uniform(2.5, 4.5)) | (p[:, 2] < 0.4)))
                if p[e, 0] * sg > 2.0 and p[e, 2] > 0.45 and abs(p[e, 1]) < 2.6:
                    break
        else:       # この打点からは打てない：1.5 秒あけて、新しい球出しから続ける
            t, start = t + 1.5, None
            continue
        if netted:
            fall = simulate_until_ground(p[k], np.array([-sg * rng.uniform(0, 0.6), rng.normal(0, 0.2), rng.uniform(-0.5, 0.5)]),
                                         0.0, phys, n_dense=200)
            times, path = np.r_[tt[:k], tt[k] + fall["t"]], np.vstack([p[:k], fall["pos"]])
            dur, start = times[-1] + rng.uniform(1.0, 2.0), None
        else:
            times, path, dur, start = tt[:e], p[:e], tt[e], p[e].copy()
        hits.append({"t": t, "side": side, "speed": speed, "net": netted, "p0": p0})
        f = np.arange(np.ceil(t * fps), np.floor((t + times[-1]) * fps) + 1) / fps
        frames += [(a, *(np.interp(a - t, times, path[:, j]) for j in range(3))) for a in f if t <= a <= t + times[-1]]
        t += dur
        side = {"h": "o", "o": "h"}[side]
    a = np.array(frames)
    uv = np.asarray(cam.project(a[:, 1:])) + rng.normal(0, 2.0 * cam.width / 1920, (len(a), 2))
    keep = rng.random(len(a)) > 0.1
    return pd.DataFrame({"timestamp": a[keep, 0], "x_px": uv[keep, 0], "y_px": uv[keep, 1], "visible": 1}), hits


def scene_rows(job: tuple[str, int]) -> list[dict[str, Any]]:
    """1 場面（``fps`` か ``NET``、番号）を当てはめて、打球ごとの正しい初速・推定・範囲・確かさを返す。"""
    from smash_speed.config import load_config
    from smash_speed.physics import FitOptions, PhysicsParams
    from smash_speed.shot_fit import ShotPriors, fit_shots
    from smash_speed.speed_range import shot_ranges
    from smash_speed.synth_rally import make_rally, named_rally_camera, observe_rally

    kind, k = job
    cfg = load_config()
    phys, opts, rng = PhysicsParams.from_config(cfg), FitOptions.from_config(cfg), np.random.default_rng([k, 913])
    true = PhysicsParams(phys.g, phys.terminal_velocity * float(np.exp(rng.normal(0, 0.03))), phys.method, phys.rtol, phys.atol)
    sync = rng.normal(0, 0.005)
    name = (NET_CAMERAS if kind == NET else CAMERAS)[k % (3 if kind == NET else 4)]
    cam = named_rally_camera(name, cfg)
    if kind == NET:
        det, hits = net_scene(rng, true, cam)
        truth = [(NET if h["net"] else "drive", h["speed"]) for h in hits]
        t_hit, sides, p0 = [h["t"] for h in hits], [h["side"] for h in hits], [h["p0"] for h in hits]
        kwargs: dict[str, Any] = {"first_max_height_m": None}
    else:
        rally = make_rally(rng, true, n_shots=int(rng.integers(4, 9)), server_side="h" if rng.uniform() < 0.5 else "o")
        seg = rally.segments
        det = observe_rally(rally, cam, float(kind), true, rng, noise_px=rng.uniform(0.8, 3) * cam.width / 1920,
                            dropout=rng.uniform(0.05, 0.25))
        truth = [(s.profile, s.speed0) for s in seg]
        t_hit, sides, p0 = [s.t_hit for s in seg], [s.side for s in seg], [s.p0 for s in seg]
        sound = [s.t_hit + float(np.linalg.norm(cam.center - s.p0)) / 343 + sync + rng.normal(0, 0.004)
                 if rng.uniform() < 0.85 else None for s in seg]
        kwargs = {"t_audio": sound, **ShotPriors().fit_kwargs()}
    max_rms = MAX_RMS_FRAC * cam.width
    fits = fit_shots(det, [t + rng.normal(0, 0.012) for t in t_hit], cam, phys, sides, opts, max_rms_px=max_rms, max_kmh=600.0,
                     hitter_xy=[p[:2] + rng.normal(0, 0.3, 2) for p in p0], **kwargs)
    return [{"kind": kind, "scene": k, "camera": name, "shot": shot, "true": speed, "est": sf.fit.speed0,
             "low": r[0], "high": r[1], "confidence": r[2]}
            for (shot, speed), sf, r in zip(truth, fits, shot_ranges(fits, phys))
            if sf.fit is not None and r is not None and sf.fit.rms_px <= max_rms]


def table(d: pd.DataFrame, by: str) -> pd.DataFrame:
    """組ごとの、本数・範囲の出た割合・範囲に入った割合・確かさの平均・本当に ±10% の中だった割合・ずれの中央値。"""
    err = np.log(d.est / d.true).abs()
    d = d.assign(ranged=d.low.notna(), inside=((d.true >= d.low) & (d.true <= d.high)).where(d.low.notna()).astype(float),
                 near=err <= np.log(1.1), err=err)
    return d.groupby(by, observed=True).agg(n=("est", "size"), ranged=("ranged", "mean"), inside=("inside", "mean"),
                                            confidence=("confidence", "mean"), near=("near", "mean"), err=("err", "median")).round(3)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenes", type=int, default=36, help="1 つの fps の場面の数（ネットはこの 2 倍）")
    ap.add_argument("--first", type=int, default=0, help="始めの番号（別の場面で確かめるとき）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, help="打球ごとの表を保存する CSV")
    a = ap.parse_args(argv)
    if (sys.stdout.encoding or "").lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    jobs = [(str(f), k) for k in range(a.first, a.first + a.scenes) for f in FPS]
    jobs += [(NET, k) for k in range(a.first, a.first + 2 * a.scenes)]
    with Pool(a.workers) as pool:
        d = pd.DataFrame(sum(pool.imap_unordered(scene_rows, jobs, chunksize=1), []))
    if a.out:
        d.to_csv(a.out, index=False)
    d["confidence_band"] = pd.cut(d.confidence, [0, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True)
    for title, part, by in (("ラリー：fps ごと", d[d.kind != NET], "kind"), ("ラリー：カメラごと", d[d.kind != NET], "camera"),
                            ("ネットの場面：打球の種類ごと", d[d.kind == NET], "shot"),
                            ("ネットに当たった球：カメラごと", d[d.shot == NET], "camera"), ("全部：確かさごと", d, "confidence_band")):
        print(f"\n{title}\n{table(part, by).to_string() if len(part) else '（なし）'}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.exit(main())
