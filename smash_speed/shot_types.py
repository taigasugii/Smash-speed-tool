"""ショットの種類の判定（ルール）。

1 本のショットの軌道（打点・初速度・終端速度）から、種類を決める手がかり（``ShotFeatures``）を出し、
決まった順の条件（``classify_features``）でスマッシュ／クリア／ドロップ／ドライブ／ロブ／ネット／プッシュ／サーブに分ける。
分類は ShuttleSet の体系を ROADMAP B4 の 8 種類にまとめたもの（``smash_speed.shots.SHOT_TYPES``）。

手がかりは、初速・打ち出し角・打点の高さ・打つ位置の深さ（ネットからの距離）・ネットの上を通る高さ・
軌道のいちばん高い所・着地点の深さ（相手側のネットからの距離）。着地点は「誰も打たなかったら床に着いた所」
（打ち返されたショットも、軌道を床まで延ばして決める）。

判定の順番（しきい値は ``RuleThresholds``）：

1. ラリーの最初のショット：低い打点から上向きに打っていれば → サーブ（そうでなければ、球出し・見落としの後とみて 2 へ）
2. 打点が高い（頭より上で打った）：下向きで速い → スマッシュ、浅く落ちる → ドロップ、上がって深く飛ぶ → クリア、
   上がらずに深く飛ぶ（平らな球）→ 4 へ
3. 打点が低い〜中くらい：ネットの近くに落ちる → ネット、高く上がって深く飛ぶ → ロブ（打点が頭のすぐ下ならクリア）、
   それ以外（低い軌道）→ 4 へ
4. 平らな球：ネットの近くから、上げずに打ち、速すぎなければ → プッシュ、それ以外 → ドライブ

``classify_shots`` は並びも見る：前の打球から ``MIN_SERVE_PAUSE_S`` 空いていない「最初のショット」はサーブにせず（基礎打ちの球出し・
打球の見落とし）、相手が打ち返したのにネットを越えない軌道（当てはめの誤り）は unknown のままにする。

``python -m smash_speed.shot_types --bench`` で、合成ラリーでの混同行列を出す。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Iterable

import numpy as np
import pandas as pd

from smash_speed.physics import PhysicsParams, simulate_until_ground
from smash_speed.shots import Shot

# 判定の対象（unknown を除く）
CLASSES = ("smash", "clear", "drop", "drive", "lob", "net", "push", "serve")


@dataclass
class ShotFeatures:
    """種類を決める手がかり。速さ [m/s]、角度 [度]、長さ・高さ [m]。分からない値は nan。"""

    speed_mps: float          # 初速
    elevation_deg: float      # 打ち出し角（上向きが正）
    hit_z_m: float            # 打点の高さ
    hit_depth_m: float        # 打つ位置の深さ（ネットからの距離 |x|）
    apex_z_m: float           # 軌道のいちばん高い所
    net_z_m: float            # ネットの真上を通る高さ（ネットを越えなければ nan）
    land_depth_m: float       # 着地点の深さ（相手側のネットからの距離。自分の側に落ちれば負）
    first_in_rally: bool = False  # ラリーの最初のショット


@dataclass(frozen=True)
class RuleThresholds:
    """判定のしきい値。合成ラリー（``synth_rally.SHOT_PROFILES``）の範囲から決めた。"""

    overhead_z_m: float = 1.95        # これより高い打点は、頭より上で打ったショット（スマッシュ・クリア・ドロップ）
    # 頭より上で、下向きでこれより速ければスマッシュ（前は 36 m/s。あいまいな範囲の合成で、30〜36 m/s の遅いスマッシュが
    # ドロップになっていた。既定の範囲のドロップは 32 m/s 以上が 1 本だけ。S53）
    smash_speed_mps: float = 32.0
    # clear_land_m より深く飛ぶ球は、これより速ければスマッシュ（ドロップと重ならない。水平に近い深いスマッシュがドライブになっていた。S53）
    smash_deep_speed_mps: float = 30.0
    smash_max_elev_deg: float = 2.0   # スマッシュの打ち出し角の上限（ほぼ水平でも、奥からこの速さならスマッシュ）
    clear_land_m: float = 3.8         # 頭より上で、これより深く飛べばクリア（浅ければドロップ）
    # 頭より下で、これより浅く（ネットの近くに）落ちればネット。ショートサービスラインの位置
    # （前は 1.75 m。あいまいな範囲の合成で、ショートサービスラインの手前に落ちるネットがドライブになっていた。S49）
    net_land_m: float = 1.98
    deep_land_m: float = 4.0          # 頭より下で、これより深く飛び、高く上がればロブ
    # ロブの打ち出し角の下限（または lob_apex_m より高く上がる）。前は 28°（S49 で 26°）。あいまいな範囲の合成で、
    # 23〜26° で上げて深く落ちる低いロブがドライブになっていた。合成のドライブは 23° 以上が 0 本、実動画の仮のラベルは
    # ロブ 3 本が直り、ドライブ 1 本（IMG_5287 56.5 秒、25.1°）がロブになる。22.5° では仮のラベルのドライブがさらに 2 本ロブになる（S55）
    lob_elev_deg: float = 23.0
    lob_apex_m: float = 3.0
    # ロブの打点の上限。これより高い打点（頭より上の手前）から高く深く上げる球はクリア（S50：あいまいな範囲の合成で、
    # 打点 1.80〜1.94 m のクリアがロブになっていた。合成のロブの打点は 1.5 m まで、実動画の仮のラベルのロブは 1.67 m まで）
    lob_max_z_m: float = 1.7
    # 頭のすぐ下（low_drop_z_m〜overhead_z_m）から、プッシュを打つ位置（push_depth_m）より奥で、low_drop_elev_deg 以下で打ち、
    # clear_land_m より浅く落ちる球はドロップ（S55：あいまいな範囲の合成で、打点 1.81〜1.94 m・ネットから 3.2〜6.3 m の
    # ドロップがドライブ・ネットになっていた。ドライブは深く飛び、プッシュはネットの近くから打つ）
    low_drop_z_m: float = 1.8
    low_drop_elev_deg: float = 15.0
    # 平らな球（基礎打ちの練習の動画 4 本で、遅いドライブ・レシーブがプッシュに、高い打点の平らな球がクリアになっていた。2026-12-25）
    clear_elev_deg: float = 8.0       # 頭より上で深く飛ぶ球は、打ち出し角がこれ以上か、
    clear_rise_m: float = 0.4         # 打点からこれ以上高く上がればクリア（どちらでもなければ平らな球）
    push_depth_m: float = 3.1         # プッシュを打つ位置の、ネットからの距離の上限
    push_elev_deg: float = 20.0       # プッシュの打ち出し角の上限
    drive_speed_mps: float = 20.0     # プッシュの速さの上限（これより速ければドライブ）
    push_fast_mps: float = 30.0       # ネットの近く（push_net_m より近い）・高い打点（push_high_m 以上）で打つプッシュの速さの上限
    push_net_m: float = 2.3
    push_high_m: float = 1.6
    push_fast_land_m: float = 6.25    # 速いプッシュの落ちる深さの上限（エンドラインの近くまで伸びる速い球はドライブ）
    # サーブらしさ（打点は腰より下・上向き。当てはめの誤差の分だけ広くとる）
    serve_max_z_m: float = 1.5
    serve_min_elev_deg: float = 0.0
    serve_depth_m: tuple[float, float] = (1.5, 4.5)


def features_from_trajectory(p0: np.ndarray, v0: np.ndarray, phys: PhysicsParams,
                             first_in_rally: bool = False) -> ShotFeatures:
    """打点 ``p0`` [m] と打点での速度 ``v0`` [m/s] から、軌道を床まで延ばして手がかりを出す。"""
    p0, v0 = np.asarray(p0, float), np.asarray(v0, float)
    tr = simulate_until_ground(p0, v0, 0.0, phys, t_max=8.0, n_dense=4)
    pos = tr["pos"]
    sign = np.sign(p0[0]) if p0[0] != 0 else -np.sign(v0[0]) or -1.0
    # ネットの真上（x = 0）を通る高さ：x の符号が変わる所で線形に補う
    net_z = np.nan
    cross = np.flatnonzero(np.sign(pos[:-1, 0]) != np.sign(pos[1:, 0]))
    if len(cross):
        i = int(cross[0])
        w = pos[i, 0] / (pos[i, 0] - pos[i + 1, 0])
        net_z = float(pos[i, 2] + w * (pos[i + 1, 2] - pos[i, 2]))
    land_depth = float(-sign * pos[-1, 0]) if np.isfinite(tr["t_land"]) else np.nan
    return ShotFeatures(
        speed_mps=float(np.linalg.norm(v0)),
        elevation_deg=float(np.degrees(np.arctan2(v0[2], np.linalg.norm(v0[:2])))),
        hit_z_m=float(p0[2]), hit_depth_m=float(abs(p0[0])), apex_z_m=float(pos[:, 2].max()),
        net_z_m=net_z, land_depth_m=land_depth, first_in_rally=first_in_rally)


def shot_features(shot: Shot, phys: PhysicsParams | None = None,
                  first_in_rally: bool | None = None) -> ShotFeatures | None:
    """``Shot`` の打点・速度から手がかりを出す。打点・速度がなければ None。

    ``first_in_rally`` を省略すると ``shot.index_in_rally == 1`` で決める。
    """
    p0, v0 = shot.hit_point, shot.v0
    if p0 is None or v0 is None:
        return None
    phys = phys or PhysicsParams()
    if shot.terminal_velocity_mps:
        phys = PhysicsParams(phys.g, shot.terminal_velocity_mps, phys.method, phys.rtol, phys.atol)
    if first_in_rally is None:
        first_in_rally = shot.index_in_rally == 1
    return features_from_trajectory(p0, v0, phys, first_in_rally)


def classify_features(f: ShotFeatures, th: RuleThresholds | None = None) -> str:
    """手がかりから種類（``CLASSES`` のどれか）を決める。"""
    th = th or RuleThresholds()
    if (f.first_in_rally and f.hit_z_m <= th.serve_max_z_m and f.elevation_deg >= th.serve_min_elev_deg
            and th.serve_depth_m[0] <= f.hit_depth_m <= th.serve_depth_m[1]):
        return "serve"
    land = f.land_depth_m if np.isfinite(f.land_depth_m) else 0.0
    if f.hit_z_m >= th.overhead_z_m:
        min_speed = th.smash_deep_speed_mps if land >= th.clear_land_m else th.smash_speed_mps
        if f.elevation_deg <= th.smash_max_elev_deg and f.speed_mps >= min_speed:
            return "smash"
        if land < th.clear_land_m:
            return "drop"
        if f.elevation_deg >= th.clear_elev_deg or f.apex_z_m >= f.hit_z_m + th.clear_rise_m:
            return "clear"
        return _flat_type(f, th)
    if (f.hit_z_m >= th.low_drop_z_m and f.hit_depth_m > th.push_depth_m
            and f.elevation_deg <= th.low_drop_elev_deg and land < th.clear_land_m):
        return "drop"
    if land < th.net_land_m:
        return "net"
    if land >= th.deep_land_m and (f.elevation_deg >= th.lob_elev_deg or f.apex_z_m >= th.lob_apex_m):
        return "clear" if f.hit_z_m >= th.lob_max_z_m else "lob"
    return _flat_type(f, th)


def _flat_type(f: ShotFeatures, th: RuleThresholds) -> str:
    """平らな球：ネットの近くから上げずに打てばプッシュ、コートの中ほどから・上向きに打てばドライブ（遅くても）。"""
    land = f.land_depth_m if np.isfinite(f.land_depth_m) else 0.0
    at_net = f.hit_depth_m <= th.push_net_m and f.hit_z_m >= th.push_high_m and land <= th.push_fast_land_m
    if (f.hit_depth_m <= th.push_depth_m and f.elevation_deg <= th.push_elev_deg
            and f.speed_mps < (th.push_fast_mps if at_net else th.drive_speed_mps)):
        return "push"
    return "drive"


MIN_SERVE_PAUSE_S = 5.0   # 前の打球からこれだけ空かなければ、サーブとみなさない（落ちた球を拾って構え直す間がない）[s]
RETURN_WITHIN_S = 3.0     # 同じラリーの次の打球までがこれより短く、打った側が違えば、相手が打ち返したとみなす [s]


def classify_shots(shots: Iterable[Shot], phys: PhysicsParams | None = None,
                   th: RuleThresholds | None = None, overwrite: bool = False) -> list[Shot]:
    """ショットの種類を決めた ``Shot`` の列を返す（元の列は変えない）。

    種類が決まっている（unknown でない）ショットは、``overwrite`` でなければそのまま。
    打点・速度のないショットは unknown のまま。ラリーの最初かどうかは ``index_in_rally`` と、前の打球からの間
    （``MIN_SERVE_PAUSE_S``）で決める。次の打球を相手が打っているのに、ネットを越えない軌道は unknown にする。
    """
    seq = list(shots)
    order = sorted(range(len(seq)), key=lambda i: seq[i].t_hit_s)
    prev = {i: seq[j] for j, i in zip(order[:-1], order[1:])}
    after = {i: seq[j] for i, j in zip(order[:-1], order[1:])}
    out = []
    for i, s in enumerate(seq):
        if s.shot_type != "unknown" and not overwrite:
            out.append(s)
            continue
        paused = i not in prev or s.t_hit_s - prev[i].t_hit_s >= MIN_SERVE_PAUSE_S
        f = shot_features(s, phys, s.index_in_rally == 1 and paused)
        n = after.get(i)
        returned = (n is not None and n.rally_id == s.rally_id and s.side in ("h", "o") and n.side in ("h", "o")
                    and n.side != s.side and n.t_hit_s - s.t_hit_s < RETURN_WITHIN_S)
        bad = f is None or (returned and np.isfinite(f.land_depth_m) and f.land_depth_m < 0)
        out.append(replace(s, shot_type="unknown" if bad else classify_features(f, th)))
    return out


def confusion_matrix(true: Iterable[str], pred: Iterable[str], labels: Iterable[str] = CLASSES) -> pd.DataFrame:
    """混同行列（行が正解、列が判定。unknown の列も付ける）。"""
    labels = list(labels)
    cols = labels + ["unknown"]
    m = pd.DataFrame(0, index=labels, columns=cols)
    for t, p in zip(true, pred):
        if t in m.index:
            m.loc[t, p if p in cols else "unknown"] += 1
    return m


def mistakes(m: pd.DataFrame, top: int = 5) -> list[tuple[str, str, int]]:
    """多い間違い（正解, 判定, 本数）を多い順に。"""
    out = [(t, p, int(m.loc[t, p])) for t in m.index for p in m.columns if t != p and m.loc[t, p] > 0]
    return sorted(out, key=lambda x: -x[2])[:top]


def scores(m: pd.DataFrame) -> dict[str, Any]:
    """混同行列から、正解率と種類ごとの再現率・適合率。"""
    n = int(m.values.sum())
    diag = {k: int(m.loc[k, k]) for k in m.index}
    out = {"n": n, "accuracy": sum(diag.values()) / n if n else None, "by_type": {}}
    for k in m.index:
        n_true, n_pred = int(m.loc[k].sum()), int(m[k].sum())
        out["by_type"][k] = {"n": n_true, "recall": diag[k] / n_true if n_true else None,
                             "precision": diag[k] / n_pred if n_pred else None}
    return out


# =============================================================================
# 合成ラリーでの測り方
# =============================================================================
def truth_benchmark(n_rallies: int = 100, seed: int = 0, phys: PhysicsParams | None = None) -> dict[str, Any]:
    """合成ラリーの正解の軌道（打点・初速度）から判定する。ルールそのものの限界を見る（当てはめの誤差なし）。

    Returns:
        ``matrix``（混同行列）、``scores``、``rows``（1 ショット 1 行：正解・判定・手がかり）
    """
    from smash_speed.synth_rally import make_rally

    phys = phys or PhysicsParams()
    rng = np.random.default_rng([seed, 1])
    rows = []
    for r in range(n_rallies):
        rally = make_rally(rng, phys, n_shots=int(rng.integers(4, 13)), server_side="h" if r % 2 == 0 else "o")
        for i, s in enumerate(rally.segments):
            f = features_from_trajectory(s.p0, s.v0, phys, i == 0)
            rows.append({"rally": r, "index": i, "profile": s.profile, "true": s.shot_type,
                         "pred": classify_features(f), **asdict(f)})
    return _summary(pd.DataFrame(rows))


def synthetic_benchmark(n_rallies: int = 10, fps: float = 120.0, seed: int = 0, hits: str = "audio",
                        phys: PhysicsParams | None = None, **kwargs: Any) -> dict[str, Any]:
    """合成ラリーを観測し、打球を見つけて軌道を当てはめた結果（``shot_fit.synthetic_benchmark``）から判定する。

    ラリーの最初のショットは「見つけた最初の打球」（正解の順番は使わない）。
    当てはめられなかったショット（判定は unknown）も数える。見つからなかった打球は数えない。
    """
    from smash_speed.shot_fit import synthetic_benchmark as fit_benchmark

    phys = phys or PhysicsParams()
    r = fit_benchmark(n_rallies, fps, seed, hits, keep_shots=True, **kwargs)
    rows = []
    for _, row in r["rows"].iterrows():
        f = shot_features(row["shot"], phys)
        rows.append({"rally": row.rally, "index": row["index"], "profile": row.profile, "true": row.shot_type,
                     "pred": "unknown" if f is None else classify_features(f), "err_pct": row.err_pct,
                     **(asdict(f) if f is not None else {})})
    return _summary(pd.DataFrame(rows))


def _summary(df: pd.DataFrame) -> dict[str, Any]:
    m = confusion_matrix(df.true, df.pred) if len(df) else confusion_matrix([], [])
    return {"matrix": m, "scores": scores(m), "rows": df}


def format_matrix(m: pd.DataFrame) -> str:
    """混同行列を、種類の日本語の名前で表にした文字列（unknown の列は 1 本もなければ省く）。"""
    from smash_speed.shots import SHOT_TYPE_LABELS

    if not m["unknown"].any():
        m = m.drop(columns="unknown")
    return m.rename(index=SHOT_TYPE_LABELS, columns=SHOT_TYPE_LABELS).to_string()


def main(argv: list[str] | None = None) -> None:
    import argparse
    import time
    from pathlib import Path

    from smash_speed.shots import SHOT_TYPE_LABELS, read_shots, write_shots

    ap = argparse.ArgumentParser(description="ショットの種類をルールで判定する")
    ap.add_argument("shots_csv", nargs="?", help="種類を決める shots.csv（上書きせず、*_typed.csv に書き出す）")
    ap.add_argument("--bench", action="store_true", help="合成ラリーで混同行列を出す")
    ap.add_argument("--rallies", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=float, nargs="+", default=[30.0, 120.0])
    ap.add_argument("--hits", default="audio", choices=["true", "audio", "track"])
    ap.add_argument("--truth", action="store_true", help="当てはめをせず、正解の軌道から判定する")
    a = ap.parse_args(argv)
    if a.shots_csv:
        src = Path(a.shots_csv)
        shots = classify_shots(read_shots(src), overwrite=True)
        dst = write_shots(src.with_name(src.stem + "_typed.csv"), shots)
        counts = pd.Series([s.shot_type for s in shots]).value_counts()
        print(f"{dst}：" + "、".join(f"{SHOT_TYPE_LABELS[k]} {v} 本" for k, v in counts.items()))
        return
    if not a.bench:
        ap.error("shots.csv か --bench を指定してください")
    if a.truth:
        runs = [("正解の軌道", lambda: truth_benchmark(a.rallies, a.seed))]
    else:
        runs = [(f"{fps:.0f} fps 打球の時刻 {a.hits}",
                 lambda fps=fps: synthetic_benchmark(a.rallies, fps, a.seed, a.hits)) for fps in a.fps]
    for name, run in runs:
        t0 = time.time()
        r = run()
        sc = r["scores"]
        print(f"{name}：正解率 {sc['accuracy']:.3f}（{sc['n']} 本、{time.time() - t0:.0f} 秒）")
        print(format_matrix(r["matrix"]))
        print("多い間違い：" + "、".join(f"{SHOT_TYPE_LABELS[t]} → {SHOT_TYPE_LABELS[p]} {n} 本"
                                    for t, p, n in mistakes(r["matrix"])))


if __name__ == "__main__":
    import sys

    if (sys.stdout.encoding or "").lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    main()
