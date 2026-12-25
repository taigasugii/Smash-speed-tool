"""初速の 95% の範囲と、確かさ（ROADMAP P11）。

当てはめの誤差（ヤコビアン）だけから出した範囲は、本当の初速をほとんど含まない（合成で 1〜3 割）。画像の上の揺れのほかに、
すべてのショットを同じ向きにずらす誤差があるため。ここでは、原因ごとの大きさを足し合わせる（初速に対する割合の 2 乗和）：

- 当てはめ：ヤコビアンの標準偏差の ``FIT_SCALE`` 倍（隣り合うコマの誤差は独立でなく、奥行きの取り違えも入る）
- 打った時刻：``SIGMA_T_S`` 秒 × 打った直後の減速の割合（k v）。速い球ほど大きい
- シャトルの落ちる速さ（番手・気温）：``SIGMA_VT`` × 2 k ×（打点から見えていた所までの平均の距離）
- 画像の上のずれが大きい当てはめ（別の物が混ざった軌道など）：``RMS_WEIGHT`` ×（ずれ / ``RMS_REF_PX`` − 1）
- どのショットにもある残り：``BASE``

大きさは、撮影ごとに落ちる速さ（標準偏差 0.2 m/s）・音と映像のずれ（5 ms）・コート合わせのクリック（2 px）・レンズの歪みを変えた合成の
ラリーと基礎打ち（128 回の撮影・2492 本、カメラ 4 か所、30・60 fps、打球は音つきの ``find_hits``）で決めた。誤差は正規分布より裾が重いので、
範囲の倍率も確かさも、そのときの誤差の分布から直接とる。
"""

from __future__ import annotations

import math

import numpy as np

FIT_SCALE = 2.9
SIGMA_T_S = 0.0046
SIGMA_VT = 0.024
RMS_WEIGHT = 0.18
BASE = 0.030
RMS_REF_PX = 1.5           # 横 1920 の画像での、ふつうの画像の上のずれ [px]
MAX_RMS_PX = 30.0
MAX_DIST_M = 8.0           # これより先まで見えていても、落ちる速さの効き方は増えないとみなす
MAX_FIT_SD = 0.5           # 当てはめの標準偏差が出ないとき・これより大きいときの割合
REF_WIDTH = 1920.0
# |ln(推定 / 正解)| ÷ 上の大きさ、の分布：（割合, その割合が収まる値）
Z_TABLE = ((0.1, 0.12), (0.2, 0.27), (0.3, 0.41), (0.4, 0.60), (0.5, 0.80), (0.6, 1.08), (0.7, 1.46), (0.8, 2.03), (0.9, 3.20), (0.95, 4.45))
MAX_FACTOR = 3.0           # 範囲が「1/3 倍〜3 倍」より広いときは、範囲としては出さない（確かさは低いまま残す）
# 1 本のスマッシュの解析（``widen_ci``）で足す、当てはめに入っていない誤差（標準偏差）
AV_SYNC_S = 0.005          # 音と映像のずれ [s]
VT_REL = 0.03              # シャトルの落ちる速さ（0.2 / 6.7 m/s）
MIN_CONFIDENCE = 0.4       # 確かさがこれより低い初速は、平均・最高に入れない（画面の「低い」と同じ）
# 人が打てない所の打点（当てはめの失敗のしるし）：コートの中心から [m]、床から [m]
MAX_HIT_X_M = 8.2          # エンドライン（6.7）の 1.5 m 後ろ
MAX_HIT_Y_M = 4.55         # サイドライン（3.05）の 1.5 m 外
HIT_Z_M = (0.0, 3.4)
IMPOSSIBLE_CONFIDENCE = 0.2     # そのときの確かさの上限
NEAR = 0.10                # 確かさ：本当の初速が、出した値のこの割合の中にある見込み


def relative_sigma(speed_mps: float, sd_fit_mps: float | None, mean_dist_m: float, rms_px: float, k: float,
                   width: float = REF_WIDTH) -> float:
    """初速の誤差の大きさ（割合）。``k`` は抵抗係数 g / v_t² [1/m]、``width`` は画像の幅 [px]。"""
    fit = MAX_FIT_SD if sd_fit_mps is None or not math.isfinite(sd_fit_mps) else min(sd_fit_mps / speed_mps, MAX_FIT_SD)
    rms = float(np.clip(rms_px * REF_WIDTH / width, RMS_REF_PX, MAX_RMS_PX)) if math.isfinite(rms_px) else MAX_RMS_PX
    parts = (FIT_SCALE * fit, SIGMA_T_S * k * speed_mps, SIGMA_VT * 2 * k * min(mean_dist_m, MAX_DIST_M),
             RMS_WEIGHT * (rms / RMS_REF_PX - 1.0), BASE)
    return math.sqrt(sum(p * p for p in parts))


def range_of(speed: float, sigma: float) -> tuple[float, float] | None:
    """95% の範囲（単位は ``speed`` と同じ）。掛け算の幅なので、上の方が広い。広すぎて意味がないときは None。"""
    x = Z_TABLE[-1][1] * sigma
    return None if x > math.log(MAX_FACTOR) else (speed / math.exp(x), speed * math.exp(x))


def confidence_of(sigma: float) -> float:
    """本当の初速が、出した値の ±``NEAR`` の中にある見込み（0〜1）。"""
    p, z = zip(*Z_TABLE)
    return float(np.interp(math.log(1.0 + NEAR) / sigma, (0.0, *z), (0.0, *p)))


def possible_hit(p0) -> bool:
    """打点が、人が打てる所にあるか。"""
    x, y, z = (float(v) for v in p0)
    return abs(x) <= MAX_HIT_X_M and abs(y) <= MAX_HIT_Y_M and HIT_Z_M[0] <= z <= HIT_Z_M[1]


def fit_range(fit, obs, phys) -> tuple[float | None, float | None, float] | None:
    """当てはめ（``physics.FitResult``）と使った観測から、95% の範囲 [m/s] と確かさ。

    範囲が広すぎるとき・打点がありえない所のときは、下と上が None。計算できないときは全体が None。
    """
    from smash_speed.physics import simulate

    if fit is None or obs is None or not len(obs.t) or not 0 < fit.speed0 < 1e4:
        return None
    ph = fit.phys(phys)
    pos, _ = simulate(fit.p0, fit.v0, fit.t_ref, np.maximum(obs.t, fit.t_ref), ph)
    dist = float(np.mean(np.linalg.norm(pos - fit.p0, axis=1)))
    if not math.isfinite(dist):
        return None
    s = relative_sigma(fit.speed0, fit.speed0_sd_fit, dist, fit.rms_px, ph.k, float(obs.camera.width))
    if not possible_hit(fit.p0):         # 奥行きを取り違えた当てはめ。範囲は出さず、確かさを低くする
        return None, None, min(confidence_of(s), IMPOSSIBLE_CONFIDENCE)
    return (*(range_of(fit.speed0, s) or (None, None)), confidence_of(s))


def reliable(shots: list) -> list:
    """平均・最高の初速に使うショット：初速があって、確かさが低くないもの。どれも低いときは、初速のあるもの全部。

    最高は、ずれの大きい 1 本を拾いやすい。確かさのないもの（手で入れた値など）はそのまま使う。
    """
    v = [s for s in shots if s.speed_kmh is not None and math.isfinite(s.speed_kmh)]
    return [s for s in v if s.confidence is None or s.confidence >= MIN_CONFIDENCE] or v


def widen_ci(fit, obs, phys) -> tuple[float, float] | None:
    """1 本のスマッシュの解析の 95% の範囲（``fit.speed0_ci``）に、音と映像のずれと落ちる速さの分を足す。

    この 2 つは同じ動画のショットをみな同じ向きにずらすので、同じ動画の中の比べには足す前の範囲を使う。それを返す（なければ None）。
    """
    from smash_speed.physics import simulate

    narrow = fit.speed0_ci
    if narrow is None or not len(obs.t):
        return narrow
    ph, v = fit.phys(phys), fit.speed0
    pos, _ = simulate(fit.p0, fit.v0, fit.t_ref, np.maximum(obs.t, fit.t_ref), ph)
    dist = float(np.mean(np.linalg.norm(pos - fit.p0, axis=1)))
    if not math.isfinite(dist):
        return narrow
    extra = 1.96 * v * math.hypot(AV_SYNC_S * ph.k * v, VT_REL * 2 * ph.k * min(dist, MAX_DIST_M))
    fit.speed0_ci = (max(v - math.hypot(v - narrow[0], extra), 0.0), v + math.hypot(narrow[1] - v, extra))
    return narrow
