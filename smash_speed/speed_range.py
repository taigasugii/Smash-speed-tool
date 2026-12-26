"""初速の 95% の範囲と、確かさ（ROADMAP P11・P18）。

当てはめの誤差（ヤコビアン）だけから出した範囲は、本当の初速をほとんど含まない（合成で 1〜3 割）。画像の上の揺れのほかに、
すべてのショットを同じ向きにずらす誤差と、奥行きの取り違えがあるため。ここでは、正解がなくても分かる 3 つの手がかりを合わせる。

1. 原因ごとの大きさ（``relative_sigma``。初速に対する割合の 2 乗和）
   - 当てはめ：ヤコビアンの標準偏差の ``FIT_SCALE`` 倍（隣り合うコマの誤差は独立でないため）
   - 打った時刻：``SIGMA_T_S`` 秒 × 打った直後の減速の割合（k v）。速い球ほど大きい
   - シャトルの落ちる速さ（番手・気温）：``SIGMA_VT`` × 2 k ×（打点から見えていた所までの平均の距離）
   - 画像の上のずれが大きい当てはめ（別の物が混ざった軌道など）：``RMS_WEIGHT`` ×（ずれ / ``RMS_REF_PX`` − 1）
   - どのショットにもある残り：``BASE``
2. つなぎ目（``join_gap``）：前のショットの軌道がこの打球の時刻に来る点と、このショットの打点の距離。同じシャトルなので本当は 0
3. 奥行きの自由さ（``free_sigma``）：打点・初速・落ちる速さを全部動かしてよいとしたときの、初速の標準偏差

2 と 3 は、正確さの担当の I8b（``opus/shot-speed-ci``）の手がかりを使わせてもらった。合わせ方（``C_*``）と分布（``Z_TABLE``）は、撮影ごとに
落ちる速さ（標準偏差 0.2 m/s）・音と映像のずれ（5 ms）・コート合わせのクリック（2 px）・レンズの歪みを変えた合成のラリーと基礎打ち
（128 回の撮影・2494 本、カメラ 4 か所、30〜240 fps、打球は音つきの ``find_hits``）で決めた。誤差は正規分布より裾が重いので、範囲の倍率も
確かさも、そのときの誤差の分布から直接とる。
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
# |ln(推定 / 正解)| ÷ 誤差の大きさ（``shot_sigma``）、の分布：（割合, その割合が収まる値）
Z_TABLE = ((0.1, 0.17), (0.2, 0.33), (0.3, 0.48), (0.4, 0.66), (0.5, 0.79), (0.6, 0.95), (0.7, 1.11), (0.8, 1.36), (0.9, 1.79), (0.95, 2.24))
MAX_FACTOR = 3.0           # 範囲が「1/3 倍〜3 倍」より広いときは、範囲としては出さない（確かさは低いまま残す）
# 1 本のスマッシュの解析（``widen_ci``）で足す、当てはめに入っていない誤差（標準偏差）
AV_SYNC_S = 0.005          # 音と映像のずれ [s]
VT_REL = 0.03              # シャトルの落ちる速さ（0.2 / 6.7 m/s）
MIN_CONFIDENCE = 0.25      # 確かさがこれより低い初速は、平均・最高に入れない（0.4 にすると、速い本物の球まで落として最高が低く出る）
# 人が打てない所の打点（当てはめの失敗のしるし）：コートの中心から [m]、床から [m]
MAX_HIT_X_M = 8.2          # エンドライン（6.7）の 1.5 m 後ろ
MAX_HIT_Y_M = 4.55         # サイドライン（3.05）の 1.5 m 外
HIT_Z_M = (0.0, 3.4)
IMPOSSIBLE_CONFIDENCE = 0.2     # そのときと、当てはめから範囲が出ないときの、確かさの上限
UNRELIABLE = "jacobian(unreliable)"     # コマが少なすぎる・誤差が初速より大きいなどで、範囲が出なかった当てはめ
# 1 本のショットの誤差の大きさ：log(大きさ) = 定数 + 係数 × log(手がかり)（``shot_sigma``）
C_CONST, C_CAUSE, C_FREE = 0.697, 0.354, 0.570
C_GAP, C_NO_GAP = 0.721, -0.186    # 前のショットがない（ラリーの最初など）ときは C_NO_GAP だけ足す
GAP_RANGE_M = (0.05, 3.0)  # つなぎ目のずれを丸める範囲（端より外は同じとみる）
FREE_RANGE = (0.005, 1.0)
FREE_P0_M = 0.5            # ``free_sigma``：打点の決まり方 [m]
FREE_VT = 0.05             # 落ちる速さの決まり方（割合）
# 隣り合うコマの誤差（打った時刻・レンズ・コート合わせのずれ）は同じ向きなので、コマが増えても、その分だけ確かになるわけではない。
# ``free_sigma`` では 1 秒にこのコマ数までと数える（合成のラリーで選んだ。ないと 120・240 fps の範囲が狭すぎる。JOURNAL 2026-12-25 T2）
FREE_MAX_FPS = 90.0
NEAR = 0.10                # 確かさ：本当の初速が、出した値のこの割合の中にある見込み


def relative_sigma(speed_mps: float, sd_fit_mps: float | None, mean_dist_m: float, rms_px: float, k: float,
                   width: float = REF_WIDTH) -> float:
    """原因ごとに見積もった、初速の誤差の大きさ（割合）。``k`` は抵抗係数 g / v_t² [1/m]、``width`` は画像の幅 [px]。"""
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


def _path(fit, ph, t: np.ndarray) -> np.ndarray:
    from smash_speed.physics import simulate

    return simulate(fit.p0, fit.v0, fit.t_ref, np.maximum(t, fit.t_ref), ph)[0]


def cause_sigma(fit, obs, phys) -> float | None:
    """``relative_sigma`` を、当てはめ（``physics.FitResult``）と使った観測から計算する。計算できなければ None。"""
    if fit is None or obs is None or not len(obs.t) or not 0 < fit.speed0 < 1e4:
        return None
    ph = fit.phys(phys)
    dist = float(np.mean(np.linalg.norm(_path(fit, ph, obs.t) - fit.p0, axis=1)))
    if not math.isfinite(dist):
        return None
    return relative_sigma(fit.speed0, fit.speed0_sd_fit, dist, fit.rms_px, ph.k, float(obs.camera.width))


def free_sigma(fit, obs, phys) -> float:
    """打点（各向き ±0.5 m）・初速・落ちる速さ（±5%）を全部自由にしたときの、初速の標準偏差（初速に対する割合）。

    当てはめは飛ぶ平面と打点を決めて解くので、その誤差は当てはめの幅に入らない。カメラ 1 台では、打点の奥行きが少し違うだけで
    初速が変わる向きから撮ったときに大きくなる。コマは 1 秒に ``FREE_MAX_FPS`` 個までと数える。計算できなければ ``FREE_RANGE`` の上の端。
    """
    from smash_speed.physics import PhysicsParams, simulate

    ph = fit.phys(phys)
    x0, step = np.r_[fit.p0, fit.v0, 0.0], np.r_[[0.01] * 3, [0.05] * 3, 0.01]

    def project(x: np.ndarray) -> np.ndarray:
        p = PhysicsParams(ph.g, ph.terminal_velocity * float(np.exp(x[6])), ph.method, ph.rtol, ph.atol)
        return obs.camera.project(simulate(x[:3], x[3:6], fit.t_ref, np.maximum(obs.t, fit.t_ref), p)[0]).ravel()

    jac = np.stack([(project(x0 + d) - project(x0 - d)) / (2 * h) for d, h in zip(np.diag(step), step)], axis=1)
    jac = jac[np.isfinite(jac).all(axis=1)]
    px = max(fit.rms_px if math.isfinite(fit.rms_px) else MAX_RMS_PX, RMS_REF_PX * obs.camera.width / REF_WIDTH)
    dt = np.diff(np.unique(obs.t))
    if len(dt):
        px /= math.sqrt(min(1.0, FREE_MAX_FPS * float(np.median(dt))))
    prior = np.r_[[1 / FREE_P0_M**2] * 3, [1e-6] * 3, 1 / FREE_VT**2]
    try:
        cov = np.linalg.inv(jac.T @ jac / px**2 + np.diag(prior))
    except np.linalg.LinAlgError:
        return FREE_RANGE[1]
    g = np.r_[0, 0, 0, fit.v0 / np.linalg.norm(fit.v0), 0]
    v = float(np.sqrt(max(g @ cov @ g, 0.0))) / fit.speed0
    return v if math.isfinite(v) else FREE_RANGE[1]


def join_gap(prev, sf, phys) -> float | None:
    """前のショット ``prev`` の軌道が、次に打たれた時刻に来る点と、次のショット ``sf`` の打点の距離 [m]。

    同じシャトルなので本当は 0。どちらかの当てはめが外れていると大きくなる。測れないとき（前後がない、ラリーでつないだ
    当てはめで、つなぎ目を合わせてあるとき、前のショットがネットなどで途中で終わったとき）は None。
    """
    if getattr(prev, "t_cut", None) is not None:        # 途中で終わった時刻（``ShotFit.t_cut``。まだない版もある）
        return None
    if prev is None or sf is None or prev.fit is None or sf.fit is None or "joint" in (prev.fit.message, sf.fit.message):
        return None
    v = float(np.linalg.norm(_path(prev.fit, prev.fit.phys(phys), np.array([sf.t_hit]))[0] - sf.fit.p0))
    return v if math.isfinite(v) else None


def shot_sigma(cause: float, free: float, gap: float | None) -> float:
    """1 本のショットの誤差の大きさ：原因からの見積もり・奥行きの自由さ・前のショットとのつなぎ目のずれ [m] を合わせる。"""
    x = C_CONST + C_CAUSE * math.log(cause) + C_FREE * math.log(float(np.clip(free, *FREE_RANGE)))
    x += C_NO_GAP if gap is None else C_GAP * math.log(float(np.clip(gap, *GAP_RANGE_M)))
    return math.exp(x)


def shot_ranges(fits: list, phys) -> list[tuple[float | None, float | None, float] | None]:
    """1 ラリー分の当てはめ（``shot_fit.ShotFit``、打った順）の、95% の範囲 [m/s] と確かさ。

    範囲が広すぎるとき・打点がありえない所のとき・当てはめから範囲が出ないときは、下と上が None。範囲を頼まない当てはめ・計算できないものは全体が None。
    """
    out: list[tuple[float | None, float | None, float] | None] = []
    for i, sf in enumerate(fits):
        cause = None if sf.fit is None or sf.fit.ci_method in (None, "none") else cause_sigma(sf.fit, sf.obs, phys)
        bad = sf.fit is not None and sf.fit.ci_method == UNRELIABLE
        if cause is None:
            out.append((None, None, 0.0) if bad else None)      # 確かさが空だと、平均・最高に使われてしまう
            continue
        s = shot_sigma(cause, free_sigma(sf.fit, sf.obs, phys), join_gap(fits[i - 1] if i else None, sf, phys))
        if possible_hit(sf.fit.p0) and not bad:
            out.append((*(range_of(sf.fit.speed0, s) or (None, None)), confidence_of(s)))
        else:       # 奥行きを取り違えたか、コマが少なすぎてずれが小さく見える当てはめ。範囲は出さず、確かさを低くする
            out.append((None, None, min(confidence_of(s), IMPOSSIBLE_CONFIDENCE)))
    return out


def is_reliable(shot) -> bool:
    """平均・最高に使える初速か（初速があって、確かさが低くない。確かさのないものは使える）。"""
    v = shot.speed_kmh
    return v is not None and math.isfinite(v) and (shot.confidence is None or shot.confidence >= MIN_CONFIDENCE)


def reliable(shots: list) -> list:
    """平均・最高の初速に使うショット：初速があって、確かさが低くないもの。どれも低いときは、初速のあるもの全部。

    最高は、ずれの大きい 1 本を拾いやすい。確かさのないもの（手で入れた値など）はそのまま使う。
    """
    return [s for s in shots if is_reliable(s)] or [s for s in shots if s.speed_kmh is not None and math.isfinite(s.speed_kmh)]


def unsure_mark(shot) -> str:
    """確かさの低い初速（ほかに確かなものがなくて出したもの）に付ける印。"""
    return "" if is_reliable(shot) else "？"


def range_text(shot) -> str:
    """1 本だけの初速に添える文：「・95% の範囲 268〜519」。範囲がなければ空。"""
    lo, hi = shot.speed_ci_low_kmh, shot.speed_ci_high_kmh
    return f"・95% の範囲 {lo:.0f}〜{hi:.0f}" if lo is not None and hi is not None else ""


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
