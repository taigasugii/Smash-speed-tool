"""ショットの一覧の初速に付ける、正直な 95% の範囲。

``fit_shots`` の当てはめが出す範囲（ヤコビアン）は、飛ぶ平面と打点を決めたままの誤差だけを見ている。カメラ 1 台では、
打点の奥行きが少し違うだけで初速が変わるので、本当の誤差はずっと大きい（30 fps の合成ラリーで、「95%」の範囲に正解が
入ったのは 19%）。ここでは、正解を知らなくても分かる 3 つの手がかりから誤差の大きさを見積もる。

* つなぎ目：前のショットの軌道がこのショットの時刻に来る点と、このショットの打点の距離。同じシャトルなので本当は 0
* 打点：当てはめた打点と、当てはめの前に見積もった打点の距離
* 奥行きを自由にしたときの幅：打点・初速・終端速度を全部動かしてよいとしたときの、初速の標準偏差

係数は合成ラリー 32 本（30 fps・カメラの置き方 4 通り・検出の抜けと外れ・打球の時刻のずれ・終端速度のずれを足した 438 ショット）で
合わせた。別の合成での確かめは ``agent/JOURNAL.md`` の I8b。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from smash_speed.physics import MPS_TO_KMH, PhysicsParams, simulate

if TYPE_CHECKING:
    from smash_speed.shot_fit import ShotFit

# log(誤差の大きさ) = 定数 + 係数 × log(手がかり)。誤差は log(推定 / 本当)
COEF_CONST = 0.0919
COEF_JOIN = 0.5469          # つなぎ目のずれ [m]
COEF_NO_JOIN = 0.1548       # 前のショットがない（サーブ・ラリーの最初）ときに足す
COEF_HIT = 0.1867           # 打点のずれ [m]
COEF_FREE = 0.6184          # 奥行きを自由にしたときの幅（初速に対する割合）
SCALE_95 = 2.629            # 誤差の大きさから 95% の範囲へ
JOIN_RANGE_M = (0.05, 3.0)  # 手がかりを丸める範囲（端より外は同じとみる）
HIT_RANGE_M = (0.03, 3.0)
NO_JOIN_M = 0.4             # つなぎ目が測れないときに置く値
HALF_RANGE = (0.05, 0.7)    # 範囲の半分（log）の下限と上限（±5%〜半分から 2 倍まで。これより広げても当たる割合は変わらない）

MIN_SIGMA_PX_FULLHD = 1.5   # シャトルの位置の誤差の下限 [px]（横 1920 px で）
P0_SIGMA_M = 0.5
VT_SIGMA = 0.05


def free_speed_sd(sf: "ShotFit", phys: PhysicsParams) -> float:
    """打点（各向き ±0.5 m）・初速・終端速度（±5%）を全部自由にしたときの、初速の標準偏差 [m/s]。"""
    f, obs = sf.fit, sf.obs
    ph = f.phys(phys)
    x0 = np.r_[f.p0, f.v0, 0.0]
    step = np.r_[[0.01] * 3, [0.05] * 3, 0.01]

    def project(x: np.ndarray) -> np.ndarray:
        p = PhysicsParams(ph.g, ph.terminal_velocity * float(np.exp(x[6])), ph.method, ph.rtol, ph.atol)
        pos, _ = simulate(x[:3], x[3:6], f.t_ref, obs.t, p)
        return obs.camera.project(pos).ravel()

    jac = np.stack([(project(x0 + d) - project(x0 - d)) / (2 * h) for d, h in zip(np.diag(step), step)], axis=1)
    jac = jac[np.isfinite(jac).all(axis=1)]
    sigma_px = max(f.rms_px, MIN_SIGMA_PX_FULLHD * obs.camera.width / 1920)
    prior = np.r_[[1 / P0_SIGMA_M ** 2] * 3, [1e-6] * 3, 1 / VT_SIGMA ** 2]
    cov = np.linalg.inv(jac.T @ jac / sigma_px ** 2 + np.diag(prior))
    g = np.r_[0, 0, 0, f.v0 / np.linalg.norm(f.v0), 0]
    return float(np.sqrt(g @ cov @ g))


def _join_gap(prev: "ShotFit | None", sf: "ShotFit", phys: PhysicsParams) -> float:
    if prev is None or prev.fit is None or "joint" in (prev.fit.message, sf.fit.message):
        return np.nan           # ラリーでつないだ当てはめは、つなぎ目を合わせてあるので手がかりにならない
    if prev.t_cut is not None:
        return np.nan           # 前のショットはネットなどで終わっていて、この打点まで飛んでいない
    f = prev.fit
    pos, _ = simulate(f.p0, f.v0, f.t_ref, np.array([sf.t_hit]), f.phys(phys))
    return float(np.linalg.norm(pos[0] - sf.fit.p0))


def speed_clues(prev: "ShotFit | None", sf: "ShotFit", phys: PhysicsParams) -> dict[str, float]:
    """範囲を決める手がかり：つなぎ目のずれ [m]・打点のずれ [m]・奥行きを自由にしたときの幅（初速に対する割合）。"""
    hit = np.nan if sf.hit_point is None else float(np.linalg.norm(sf.fit.p0 - sf.hit_point))
    return {"join_m": _join_gap(prev, sf, phys), "hit_m": hit,
            "free": free_speed_sd(sf, phys) / sf.fit.speed0}


def log_half_range(clues: dict[str, float]) -> float:
    """手がかりから、95% の範囲の半分の幅（log。0.1 なら約 ±10%）。"""
    join, hit = clues["join_m"], clues["hit_m"]
    none = not np.isfinite(join)
    s = (COEF_CONST + COEF_JOIN * np.log(NO_JOIN_M if none else np.clip(join, *JOIN_RANGE_M)) + COEF_NO_JOIN * none
         + COEF_HIT * np.log(np.clip(hit, *HIT_RANGE_M) if np.isfinite(hit) else 0.3)
         + COEF_FREE * np.log(max(clues["free"], 1e-4)))
    return float(np.clip(SCALE_95 * np.exp(s), *HALF_RANGE))


def speed_ranges(fits: "list[ShotFit]", phys: PhysicsParams) -> list[tuple[float, float] | None]:
    """1 ラリー分の当てはめ（打った順）の、初速の 95% の範囲 [km/h]。範囲を出さない当てはめ（``ci_method="none"``）は None。"""
    out: list[tuple[float, float] | None] = []
    prev: Any = None
    for sf in fits:
        f = sf.fit
        if f is None or f.speed0_ci is None and f.ci_method != "jacobian(unreliable)" or not (np.isfinite(f.speed0) and f.speed0 > 0):
            out.append(None)
        else:
            try:
                h = log_half_range(speed_clues(prev, sf, phys))
            except (np.linalg.LinAlgError, ValueError):
                h = HALF_RANGE[1]
            kmh = f.speed0 * MPS_TO_KMH
            if f.speed0_ci is None:     # コマが少なすぎて、当てはめからは範囲が出ない
                lo, hi, h = kmh, kmh, HALF_RANGE[1]
            else:
                lo, hi = f.speed0_ci[0] * MPS_TO_KMH, f.speed0_ci[1] * MPS_TO_KMH
            out.append((min(lo, kmh * float(np.exp(-h))), max(hi, kmh * float(np.exp(h)))))
        prev = sf
    return out
