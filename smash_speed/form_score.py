"""お手本との類似度スコア（ROADMAP E5）。

正規化した姿勢（``pose_prep.NormalizedPose``）どうしを比べて 0〜100 点にする。2 つの点の付け方を出す。

1. **DTW スコア**（``score_dtw``）：関節角度の時間の列（肘・肩・両膝・胸と腰の回旋）を、動的時間伸縮（DTW）で
   時間をずらして合わせ、合わせた後の 1 コマあたりの角度の差の平均 d [deg] を 100·exp(−d / ``DTW_SCALE_DEG``) にする。
   スイングの速さ・タイミングの少しの違いでは下がらず、形の違いで下がる。
2. **コサインスコア**（``score_cos``）：DTW で合わせたコマどうしで、姿勢のベクトル（体の 10 本の骨（上腕・前腕・
   太もも・すね・肩の線・腰の線）の向きの単位ベクトルを並べたもの）のコサイン類似度をとり、その平均を 100 倍する
   （0 未満は 0）。骨ごとの向きのずれ Δ の cos の平均と同じなので、``cos_angle_deg`` = arccos(平均) も出す。

お手本（``Reference``）は、1 本のショットか、何本かのショットを 1 本目に DTW で合わせて平均したもの。差し替えて
点の付け方を変えられる。``reference_sensitivity`` で、お手本ごとの点の違い（平均・ばらつき・順位の相関）を出す。

関節の揺れ・欠けは、形が同じでも点を下げ、ばらつかせる（M5）。1 本ごとに揺れ（``jitter``）と欠け（``missing``）を
見積もり、その分の下がり方（``noise_drop``）とばらつき（``score_sd``）の目安を付ける。2 本の点の差は ``compare`` で、
揺れで説明できる幅を超えたときだけ「上がった」「下がった」とする。

``python -m smash_speed.form_score make-ref <お手本.npz> <姿勢.npz> [...]`` でお手本を作り、
``python -m smash_speed.form_score score <出力先> --ref <お手本.npz> [--ref ...]`` で ``form/scores.csv`` に書き出す。
``python -m smash_speed.form_score compare <出力先> <ショット A> <ショット B>`` で 2 本の点の差を確かめる。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import savgol_filter

from smash_speed.pose import KP
from smash_speed.pose_features import _fill, angle_deg
from smash_speed.pose_prep import NormalizedPose

DTW_SCALE_DEG = 20.0      # 角度の差の平均がこれだけあると 100·e⁻¹ ≈ 37 点
BAND_S = 0.2              # DTW でずらしてよい時間の幅（Sakoe–Chiba の帯）[s]
WINDOW = (-1.0, 0.5)      # 比べる区間（打点を 0）[s]
STEP_S = 1 / 60           # 比べる前に、この間隔の時刻にそろえる（fps の違う動画どうしでも比べられる）
# 点数の前に角度の列をならす幅 [s]（M5）。特徴量の 0.05 秒のままだと、関節の 1 px（胴体の 1%）の揺れで同じスイングが
# 100 → 90 点に下がった。0.3 秒で 94〜97 点（30〜120 fps）。形の違い（肘・胸と腰の回り・腕の振りの遅れ）の点は 0.6 点以内で同じ
ANGLES_VERSION = 2        # 角度の列の作り方の版（1：0.05 秒のならし、2：SCORE_SMOOTH_S と符号つきの幅）
SCORE_SMOOTH_S = 0.3
NORM_NOISE_GAIN = 1.15    # 腰の中点を原点にすると、各関節の揺れが腰の揺れの分だけ大きく見える（合成で 1.14〜1.21 倍）
# 関節の揺れ（胴体の長さに対する割合）ごとの、同じスイングの点の下がり方と標準偏差（M5、``noise_table`` で作り直せる）。
# 合成のスイング（横 7 m・1080p・胴体 98 px）をきれいなお手本と比べた 48 本ずつの平均。fps ごと（30・60・120）
NOISE_REL = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05)
NOISE_DROP = {30: (0.0, 2.88, 5.81, 11.47, 16.70, 25.60), 60: (0.0, 1.85, 3.84, 7.98, 12.12, 19.61),
              120: (0.0, 1.40, 2.99, 6.36, 9.85, 16.36)}
NOISE_SD = {30: (0.0, 0.43, 0.81, 1.45, 1.89, 2.48), 60: (0.0, 0.22, 0.48, 0.95, 1.29, 1.89),
            120: (0.0, 0.21, 0.47, 0.91, 1.25, 1.74)}
# 手足の関節（12 個）の欠けの割合ごとの、さらに下がる点と、増えるばらつき（標準偏差）。欠けの長さ 0.05・0.1・0.2 秒と
# 30・60・120 fps のうちの最大（揺れは胴体の 1%）。長い欠けほど下がり方・ばらつきが大きい
MISS_FRAC = (0.0, 0.1, 0.2, 0.3, 0.45)
MISS_DROP = (0.0, 1.75, 3.25, 3.90, 5.05)
MISS_SD = (0.0, 1.81, 2.57, 2.92, 3.40)
LIMB_JOINTS = tuple(f"{s}_{j}" for s in ("left", "right") for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"))
MARGIN_Z = 2.5            # 差の目安のばらつきの倍率（点の分布は下側の裾が重く、2 倍では同じ形の 1 割ほどを「下がった」とした）
MIN_MARGIN = 1.0          # 揺れが見えなくても、これより小さい点の差は「変わらない」とする [点]
SCORE_FILE_COLUMNS = ["shot_id", "reference", "score_dtw", "score_cos", "cos_angle_deg", "dtw_deg", "lockstep_deg",
                      "jitter_px", "jitter_rel", "missing", "noise_drop", "score_sd", "fps"]
ANGLE_NAMES = ("elbow", "shoulder", "front_knee", "back_knee", "trunk_turn", "pelvis_turn")
BONES = (("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"), ("left_shoulder", "left_elbow"),
         ("left_elbow", "left_wrist"), ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
         ("left_hip", "left_knee"), ("left_knee", "left_ankle"), ("right_shoulder", "left_shoulder"),
         ("right_hip", "left_hip"))


def _resample(t: np.ndarray, x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """時刻 t の値 x (T, ...) を grid の時刻に直線で写す（欠けは前後から埋める。区間の外は端の値）。"""
    x = np.asarray(x, float)
    flat = x.reshape(len(t), -1)
    out = np.empty((len(grid), flat.shape[1]))
    for j in range(flat.shape[1]):
        ok = np.isfinite(flat[:, j])
        out[:, j] = np.interp(grid, t[ok], flat[ok, j]) if ok.sum() >= 2 else np.nan
    return out.reshape((len(grid),) + x.shape[1:])


def _score_smooth(x: np.ndarray, fps: float, width_s: float = SCORE_SMOOTH_S) -> np.ndarray:
    """点数のための強いならし（2 次の Savitzky–Golay、幅 ``width_s``）。列が短ければそのまま。"""
    k = max(5, int(round(width_s * fps)) | 1) if fps > 0 else 0
    return savgol_filter(x, k, 2) if width_s > 0 and k and len(x) > k else x


def angle_series(n: NormalizedPose) -> np.ndarray:
    """関節角度の時間の列 (T, 6) [deg]（``ANGLE_NAMES`` の順）。欠けを埋め、``SCORE_SMOOTH_S`` の幅でならす。"""
    J = n.joint
    cols = [angle_deg(J("right_shoulder"), J("right_elbow"), J("right_wrist")),
            angle_deg(J("right_elbow"), J("right_shoulder"), J("right_hip")),
            angle_deg(J("left_hip"), J("left_knee"), J("left_ankle")),
            angle_deg(J("right_hip"), J("right_knee"), J("right_ankle"))]
    cols = [None if (f := _fill(c)) is None else _score_smooth(f, n.fps) for c in cols]
    # 胸・腰の回り：特徴量の arccos(幅 ÷ 最大) は横向きの近くで幅の揺れを大きくする（1 px の揺れで 10° ほど）ので、
    # ここでは幅に比例する 90 × (1 − 幅 ÷ 最大) を使う（横向きで 0、正面で 90 なのは同じ）。
    # 幅は左右の差の符号のままならしてから絶対値にする（絶対値を先にとると、横向きの近くの揺れがいつも幅を広げる側に出る）
    for part in ("shoulder", "hip"):
        s = _fill(n.joint(f"left_{part}")[:, 0] - n.joint(f"right_{part}")[:, 0])
        w = None if s is None else np.abs(_score_smooth(s, n.fps))
        cols.append(None if w is None or np.max(w) <= 0 else 90.0 * (1.0 - w / np.max(w)))
    return np.column_stack([c if c is not None else np.full(len(n.t), np.nan) for c in cols])


def pose_vectors(n: NormalizedPose) -> np.ndarray:
    """10 本の骨の向きの単位ベクトルを並べたもの (T, 20)。体の大きさ・腰の位置によらない。"""
    out = []
    for a, b in BONES:
        d = n.xy[:, KP[b]] - n.xy[:, KP[a]]
        L = np.linalg.norm(d, axis=1, keepdims=True)
        out.append(np.where(L > 1e-9, d / np.where(L > 1e-9, L, 1.0), np.nan))
    return np.concatenate(out, axis=1)


@dataclass
class Reference:
    """お手本：時刻をそろえた関節角度と姿勢のベクトル。"""

    t: np.ndarray            # (T,) [s]（打点が 0）
    angles: np.ndarray       # (T, 6) [deg]
    vectors: np.ndarray      # (T, 20)
    name: str = ""
    sources: list[str] = field(default_factory=list)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, t=self.t, angles=self.angles, vectors=self.vectors,
                            info=json.dumps({"name": self.name, "sources": self.sources,
                                             "angles_version": ANGLES_VERSION}, ensure_ascii=False))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Reference":
        with np.load(path, allow_pickle=False) as z:
            info = json.loads(str(z["info"]))
            ref = cls(t=z["t"], angles=z["angles"], vectors=z["vectors"], name=info.get("name") or Path(path).stem,
                      sources=info.get("sources", []))
        if int(info.get("angles_version", 1)) < ANGLES_VERSION and len(ref.t) > 1:
            # 前の版のお手本（0.05 秒のならし）は、角度の列を同じ幅でならし直して使う（元の姿勢がないので近い値）
            fps = 1.0 / float(np.median(np.diff(ref.t)))
            ref.angles = ref.angles.copy()
            for j in range(ref.angles.shape[1]):
                if np.isfinite(ref.angles[:, j]).all():
                    ref.angles[:, j] = _score_smooth(ref.angles[:, j], fps)
        return ref


def prepare(n: NormalizedPose, window: tuple[float, float] = WINDOW, step: float = STEP_S
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """比べるための（時刻、角度 (T, 6)、姿勢のベクトル (T, 20)）。決まった間隔の時刻にそろえる。"""
    lo, hi = max(window[0], float(n.t[0])), min(window[1], float(n.t[-1]))
    grid = np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)
    return grid, _resample(n.t, angle_series(n), grid), _resample(n.t, pose_vectors(n), grid)


def reference_from(n: NormalizedPose, name: str = "") -> Reference:
    t, a, v = prepare(n)
    return Reference(t=t, angles=a, vectors=v, name=name or str(n.meta.get("shot_id", "")),
                     sources=[str(n.meta.get("shot_id", ""))])


def dtw(a: np.ndarray, b: np.ndarray, band: int | None = None) -> tuple[float, list[tuple[int, int]]]:
    """2 つの列 (Ta, D)・(Tb, D) の DTW。コマどうしの距離は、欠けていない列の差の 2 乗平均の平方根。

    Returns:
        合わせた道の距離の平均（1 歩あたり）と、道（(i, j) の並び）
    """
    Ta, Tb = len(a), len(b)
    diff = a[:, None, :] - b[None, :, :]
    ok = np.isfinite(diff)
    cnt = ok.sum(axis=2)
    cost = np.sqrt(np.where(cnt > 0, np.nansum(np.where(ok, diff, 0.0) ** 2, axis=2) / np.maximum(cnt, 1), np.nan))
    cost = np.where(np.isfinite(cost), cost, np.nanmax(cost) if np.isfinite(cost).any() else 1.0)
    band = max(Ta, Tb) if band is None else max(band, abs(Ta - Tb))
    D = np.full((Ta + 1, Tb + 1), np.inf)
    D[0, 0] = 0.0
    steps = np.zeros((Ta + 1, Tb + 1), int)
    for i in range(1, Ta + 1):
        j0, j1 = max(1, i - band), min(Tb, i + band)
        for j in range(j0, j1 + 1):
            c = cost[i - 1, j - 1]
            prev = (D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
            k = int(np.argmin(prev))
            D[i, j] = c + prev[k]
            steps[i, j] = k
    path = []
    i, j = Ta, Tb
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        k = steps[i, j]
        i, j = (i - 1, j - 1) if k == 0 else (i - 1, j) if k == 1 else (i, j - 1)
    path.reverse()
    return float(D[Ta, Tb] / len(path)), path


def _cos(u: np.ndarray, v: np.ndarray) -> float:
    ok = np.isfinite(u) & np.isfinite(v)
    if ok.sum() < 6:
        return np.nan
    u, v = u[ok], v[ok]
    den = np.linalg.norm(u) * np.linalg.norm(v)
    return float(u @ v / den) if den > 0 else np.nan


def jitter(n: NormalizedPose, window: tuple[float, float] = WINDOW) -> float:
    """関節の位置の揺れの見積もり（胴体の長さに対する割合）。

    コマごとの 2 階差分 x[t+1] − 2x[t] + x[t−1] は、なめらかな動きではほぼ 0、コマごとに独立な揺れ σ では標準偏差 √6·σ になる。
    すべての関節・座標の 2 階差分の絶対値の中央値から σ を出す（手首の速い動きのコマが混ざっても中央値は動きにくい）。
    コマをまたいでゆっくり動く推定のずれは見えないので、少なめに出る。"""
    m = (n.t >= window[0]) & (n.t <= window[1])
    x = n.xy[m]
    if len(x) < 5:
        return np.nan
    d2 = np.abs(x[2:] - 2 * x[1:-1] + x[:-2])
    d2 = d2[np.isfinite(d2)]
    return float(1.4826 * np.median(d2) / np.sqrt(6) / NORM_NOISE_GAIN) if len(d2) >= 20 else np.nan


def missing(n: NormalizedPose, window: tuple[float, float] = WINDOW) -> float:
    """比べる区間の手足の関節（``LIMB_JOINTS``）のうち、欠けている（信頼度が低い・腰が見えないコマ）割合。"""
    m = (n.t >= window[0]) & (n.t <= window[1])
    if not m.any():
        return np.nan
    x = n.xy[m][:, [KP[j] for j in LIMB_JOINTS], 0]
    return float(np.mean(~np.isfinite(x)))


def noise_effect(rel: float, fps: float, miss: float = 0.0) -> tuple[float, float]:
    """揺れ（胴体に対する割合）と関節の欠けの割合による、同じスイングの点の下がり方と標準偏差の目安
    （``NOISE_DROP``・``NOISE_SD``・``MISS_DROP``・``MISS_SD`` から。下がり方は足し、標準偏差は 2 乗で足す）。

    表の fps の間は fps の対数で直線に、表より大きい揺れは最後の区間をのばす。欠けは表の端で止める。"""
    if not np.isfinite(rel) or not np.isfinite(fps) or fps <= 0:
        return np.nan, np.nan
    miss = float(miss) if np.isfinite(miss) else 0.0
    drop, sd = _noise_only(rel, fps)
    return (drop + float(np.interp(miss, MISS_FRAC, MISS_DROP)),
            float(np.hypot(sd, np.interp(miss, MISS_FRAC, MISS_SD))))


def _noise_only(rel: float, fps: float) -> tuple[float, float]:
    keys = sorted(NOISE_DROP)
    lf = np.clip(np.log2(fps), np.log2(keys[0]), np.log2(keys[-1]))
    xs = np.array(NOISE_REL)

    def at(table: dict[int, tuple[float, ...]]) -> float:
        per_fps = []
        for k in keys:
            y = np.array(table[k])
            v = np.interp(rel, xs, y)
            if rel > xs[-1]:
                v = y[-1] + (y[-1] - y[-2]) / (xs[-1] - xs[-2]) * (rel - xs[-1])
            per_fps.append(v)
        return float(np.interp(lf, np.log2(keys), per_fps))

    return at(NOISE_DROP), at(NOISE_SD)


@dataclass
class Score:
    score_dtw: float
    score_cos: float
    cos_angle_deg: float    # 骨の向きのずれの目安 arccos(コサイン類似度の平均) [deg]
    dtw_deg: float          # 合わせた後の角度の差の平均 [deg]
    lockstep_deg: float     # 時間をずらさずに比べたときの角度の差の平均 [deg]（参考）
    reference: str = ""
    jitter_px: float = np.nan     # 関節の位置の揺れの見積もり [px]（``jitter``）
    jitter_rel: float = np.nan    # 同じく胴体の長さに対する割合
    missing: float = np.nan       # 手足の関節の欠けの割合（``missing``）
    noise_drop: float = np.nan    # この揺れ・欠けで、同じスイングでも下がる点の目安
    score_sd: float = np.nan      # この揺れ・欠けによる点のばらつき（標準偏差）の目安
    fps: float = np.nan

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else (None if isinstance(v, float) else v))
                for k, v in self.__dict__.items()}


def _num(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v


def compare(a: Score | dict[str, Any], b: Score | dict[str, Any]) -> dict[str, Any]:
    """同じお手本で付けた 2 本の点（A → B）の差が、関節の揺れで説明できる大きさを超えるか。

    揺れ・欠けは点を下げる（``noise_drop``）ので、揺れの大きさの違う 2 本では形が同じでも点が違う。差の目安は
    |下がり方の差| + ``MARGIN_Z``·√(σ_A² + σ_B²)（``MIN_MARGIN`` より小さくしない）。これを超えたときだけ「上がった」「下がった」とする。
    揺れの見積もりがない行（前の版の ``scores.csv``）は、胴体の 1% の揺れとみなす。"""
    def get(s: Score | dict[str, Any]) -> tuple[float, float, float]:
        d = s.to_dict() if isinstance(s, Score) else s
        sc, drop, sd = _num(d.get("score_dtw")), _num(d.get("noise_drop")), _num(d.get("score_sd"))
        if not (np.isfinite(drop) and np.isfinite(sd)):
            fps = _num(d.get("fps"))
            drop, sd = noise_effect(0.01, fps if np.isfinite(fps) else 60.0)
        return sc, drop, sd

    (sa, da, va), (sb, db, vb) = get(a), get(b)
    diff = sb - sa
    margin = max(MIN_MARGIN, abs(db - da) + MARGIN_Z * float(np.hypot(va, vb)))
    if not np.isfinite(diff):
        verdict = "比べられない"
    elif diff > margin:
        verdict = "上がった"
    elif diff < -margin:
        verdict = "下がった"
    else:
        verdict = "変わらない"
    return {"diff": float(diff), "margin": float(margin), "verdict": verdict, "changed": verdict in ("上がった", "下がった")}


def score(n: NormalizedPose, ref: Reference, scale_deg: float = DTW_SCALE_DEG, band_s: float = BAND_S) -> Score:
    """お手本との類似度スコア。関節の揺れの見積もりと、それによる点の下がり方・ばらつきの目安も付ける。"""
    t, a, v = prepare(n)
    step = float(np.median(np.diff(ref.t))) if len(ref.t) > 1 else STEP_S
    d, path = dtw(a, ref.angles, band=int(round(band_s / step)))
    cos = [_cos(v[i], ref.vectors[j]) for i, j in path]
    cos = [c for c in cos if np.isfinite(c)]
    # 時間をずらさない比べ方（同じ時刻どうし）
    common = np.intersect1d(np.round(t / step).astype(int), np.round(ref.t / step).astype(int))
    ia = np.searchsorted(np.round(t / step).astype(int), common)
    ib = np.searchsorted(np.round(ref.t / step).astype(int), common)
    diff = a[ia] - ref.angles[ib]
    lock = float(np.sqrt(np.nanmean(diff**2))) if len(common) and np.isfinite(diff).any() else np.nan
    mc = float(np.mean(cos)) if cos else np.nan
    rel, miss = jitter(n), missing(n)
    fps = float(n.fps) if n.fps else np.nan
    drop, sd = noise_effect(rel, fps, miss)
    return Score(score_dtw=float(100.0 * np.exp(-d / scale_deg)),
                 score_cos=float(100.0 * max(0.0, mc)) if cos else np.nan,
                 cos_angle_deg=float(np.degrees(np.arccos(np.clip(mc, -1, 1)))) if cos else np.nan,
                 dtw_deg=d, lockstep_deg=lock, reference=ref.name, jitter_px=float(rel * n.torso_px),
                 jitter_rel=rel, missing=miss, noise_drop=drop, score_sd=sd, fps=fps)


def make_reference(poses: list[NormalizedPose], name: str = "reference") -> Reference:
    """何本かのショットの平均のお手本。2 本目からは 1 本目に DTW で合わせて、1 本目の時刻ごとに平均する。"""
    if not poses:
        raise ValueError("お手本にするショットがありません")
    t0, a0, v0 = prepare(poses[0])
    sum_a, sum_v = np.nan_to_num(a0), np.nan_to_num(v0)
    cnt_a, cnt_v = np.isfinite(a0).astype(float), np.isfinite(v0).astype(float)
    for n in poses[1:]:
        _, a, v = prepare(n)
        _, path = dtw(a0, a, band=int(round(BAND_S / STEP_S)))
        for i, j in path:
            sum_a[i] += np.nan_to_num(a[j]); cnt_a[i] += np.isfinite(a[j])
            sum_v[i] += np.nan_to_num(v[j]); cnt_v[i] += np.isfinite(v[j])
    with np.errstate(invalid="ignore", divide="ignore"):
        A = np.where(cnt_a > 0, sum_a / cnt_a, np.nan)
        V = np.where(cnt_v > 0, sum_v / cnt_v, np.nan)
    return Reference(t=t0, angles=A, vectors=V, name=name, sources=[str(n.meta.get("shot_id", "")) for n in poses])


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    return r


def reference_sensitivity(table: dict[str, dict[str, float]]) -> dict[str, Any]:
    """お手本ごとの点（``{お手本: {ショット: 点}}``）の違い：お手本ごとの平均・標準偏差と、
    お手本どうしの順位の相関（Spearman）。お手本で点が変わっても順位が同じなら、比べる目的には差し支えない。"""
    refs = list(table)
    shots = sorted(set.intersection(*(set(v) for v in table.values()))) if refs else []
    out: dict[str, Any] = {"n_shots": len(shots), "per_reference": {}, "rank_correlation": {}}
    for r in refs:
        x = np.array([table[r][s] for s in shots], float)
        out["per_reference"][r] = {"mean": float(np.mean(x)) if len(x) else None,
                                   "sd": float(np.std(x)) if len(x) else None}
    for i, r1 in enumerate(refs):
        for r2 in refs[i + 1:]:
            x = np.array([table[r1][s] for s in shots]); y = np.array([table[r2][s] for s in shots])
            rho = float(np.corrcoef(_rank(x), _rank(y))[0, 1]) if len(shots) >= 3 else None
            out["rank_correlation"][f"{r1} / {r2}"] = rho
    return out


def score_dir(form_dir: str | Path, refs: list[Reference]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """``form/poses/*.npz`` をすべてのお手本と比べる。1 行 1 ショット × お手本。"""
    d = Path(form_dir)
    rows, table = [], {r.name: {} for r in refs}
    for p in sorted((d / "poses").glob("*.npz")):
        n = NormalizedPose.load(p)
        for r in refs:
            s = score(n, r)
            rows.append({"shot_id": p.stem, **s.to_dict()})
            table[r.name][p.stem] = s.score_dtw
    return rows, reference_sensitivity(table)


def _synth_pose(p, fps: float, noise_rel: float, seed: int, drop: float = 0.0, run: int = 1) -> NormalizedPose:
    """合成のスイング（横 7 m・1080p）の正規化した姿勢。揺れは胴体の長さに対する割合、抜けは隠れる側の 6 関節。"""
    from smash_speed.pose_prep import normalize
    from smash_speed.synth_pose import project_swing, side_camera, swing_times

    rng = np.random.default_rng(seed)
    t = swing_times(fps, 1.5, 0.8)
    clean = project_swing(p, side_camera(), t)
    torso = normalize(clean, 0.0).torso_px
    seq = project_swing(p, side_camera(), t, noise_px=noise_rel * torso, rng=rng)
    if drop > 0:
        hidden = [KP[k] for k in ("left_shoulder", "left_elbow", "left_wrist", "left_hip", "left_knee", "left_ankle")]
        for j in hidden:
            k = 0
            while k < len(t):
                if rng.random() < drop / run:
                    seq.xy[k:k + run, j] = np.nan
                    seq.score[k:k + run, j] = 0.0
                    k += run
                else:
                    k += 1
    return normalize(seq.slice(-1.3, 0.8), 0.0)


def noise_table(fps_list: tuple[float, ...] = (30.0, 60.0, 120.0), rels: tuple[float, ...] = NOISE_REL,
                n: int = 48, seed: int = 0, miss_runs_s: tuple[float, ...] = (0.05, 0.1, 0.2)) -> dict[str, Any]:
    """合成のスイングで、関節の揺れごとの同じスイングの点（きれいなお手本と比べる）の下がり方・標準偏差と、
    揺れの見積もり（``jitter``）、関節の欠けの割合ごとの下がり方・ばらつきを測る。
    ``NOISE_DROP``・``NOISE_SD``・``MISS_DROP``・``MISS_SD`` はこれで作った（n = 48）。"""
    from smash_speed.synth_pose import SwingParams

    p = SwingParams()
    out: dict[str, Any] = {"rel": list(rels), "fps": {}}
    for fps in fps_list:
        ref = reference_from(_synth_pose(p, fps, 0.0, 0), "clean")
        drops, sds, est = [], [], []
        for r in rels:
            ss, js = [], []
            for k in range(n):
                pose = _synth_pose(p, fps, r, seed + 1000 * k + 1)
                s = score(pose, ref)
                ss.append(s.score_dtw); js.append(s.jitter_rel)
            drops.append(round(100.0 - float(np.mean(ss)), 2))
            sds.append(round(float(np.std(ss)), 2))
            est.append(round(float(np.mean(js)), 4))
        out["fps"][int(fps)] = {"drop": drops, "sd": sds, "jitter_est": est}
    # 欠け：揺れ 1% の点からさらに下がる分と、増えるばらつき。欠けの長さ・fps ごとの線を MISS_FRAC の点で読む
    curves_d, curves_s = [], []
    for fps in fps_list:
        ref = reference_from(_synth_pose(p, fps, 0.0, 0), "clean")
        base = np.array([score(_synth_pose(p, fps, 0.01, seed + 1000 * k + 1), ref).score_dtw for k in range(n)])
        for run_s in miss_runs_s:
            run = max(1, int(round(run_s * fps)))
            mf, xd, xs = [0.0], [0.0], [0.0]
            for drop in (0.1, 0.2, 0.3, 0.45):
                ss, ms = [], []
                for k in range(n):
                    pose = _synth_pose(p, fps, 0.01, seed + 1000 * k + 1, drop=drop, run=run)
                    s = score(pose, ref)
                    ss.append(s.score_dtw); ms.append(s.missing)
                mf.append(float(np.mean(ms)))
                xd.append(float(base.mean() - np.mean(ss)))
                xs.append(float(np.sqrt(max(np.var(ss) - np.var(base), 0.0))))
            order = np.argsort(mf)
            curves_d.append(np.interp(MISS_FRAC, np.array(mf)[order], np.array(xd)[order]))
            curves_s.append(np.interp(MISS_FRAC, np.array(mf)[order], np.array(xs)[order]))
    # 長い欠けほど下がるので、平均ではなく最大をとる（平均では 30 fps・0.2 秒の欠けで同じ形の 12% を「上がった」とした）
    out["miss"] = {"frac": list(MISS_FRAC), "drop": [round(float(v), 2) for v in np.max(curves_d, axis=0)],
                   "sd": [round(float(v), 2) for v in np.max(curves_s, axis=0)]}
    return out


def main(argv: list[str] | None = None) -> int:
    from smash_speed.form import FORM_DIR, write_rows

    p = argparse.ArgumentParser(description="お手本との類似度スコア")
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-ref", help="ショット（正規化した姿勢の .npz）からお手本を作る")
    m.add_argument("out")
    m.add_argument("poses", nargs="+")
    m.add_argument("--name", default=None)
    s = sub.add_parser("score", help="出力先のショットをお手本と比べ、form/scores.csv に書き出す")
    s.add_argument("out_dir")
    s.add_argument("--ref", action="append", required=True)
    nt = sub.add_parser("noise-table", help="合成のスイングで、関節の揺れごとの点の下がり方・ばらつきを測る")
    nt.add_argument("--n", type=int, default=48)
    c = sub.add_parser("compare", help="form/scores.csv の 2 本の点の差が、関節の揺れより大きいかを出す")
    c.add_argument("out_dir")
    c.add_argument("shot_a")
    c.add_argument("shot_b")
    c.add_argument("--ref-name", default=None, help="お手本の名前（なければ最初のお手本）")
    args = p.parse_args(argv)
    if args.cmd == "compare":
        from smash_speed.form import read_rows

        d = Path(args.out_dir)
        d = d / FORM_DIR if (d / FORM_DIR).is_dir() else d
        rows = read_rows(d / "scores.csv")
        names = [r["reference"] for r in rows]
        use = args.ref_name if args.ref_name in names else (names[0] if names else None)
        by_id = {str(r["shot_id"]): r for r in rows if r["reference"] == use}
        miss = [x for x in (args.shot_a, args.shot_b) if x not in by_id]
        if miss:
            print(f"scores.csv に見つかりません: {', '.join(miss)}")
            return 1
        res = compare(by_id[args.shot_a], by_id[args.shot_b])
        print(f"{args.shot_a} → {args.shot_b}（お手本 {use}）：{res['diff']:+.1f} 点、"
              f"揺れで動く幅 ±{res['margin']:.1f} 点 → {res['verdict']}")
        return 0
    if args.cmd == "noise-table":
        print(json.dumps(noise_table(n=args.n), ensure_ascii=False, indent=1))
        return 0
    if args.cmd == "make-ref":
        ref = make_reference([NormalizedPose.load(x) for x in args.poses], args.name or Path(args.out).stem)
        ref.save(args.out)
        print(f"お手本を作りました（{len(args.poses)} 本の平均）: {args.out}")
        return 0
    d = Path(args.out_dir)
    d = d / FORM_DIR if (d / FORM_DIR).is_dir() else d
    rows, sens = score_dir(d, [Reference.load(r) for r in args.ref])
    write_rows(d / "scores.csv", rows, SCORE_FILE_COLUMNS)
    (d / "scores_sensitivity.json").write_text(json.dumps(sens, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} 行を書き出しました: {d / 'scores.csv'}")
    for r, v in sens["per_reference"].items():
        print(f"  {r}: 平均 {v['mean']:.1f} 点、ばらつき {v['sd']:.1f}" if v["mean"] is not None else f"  {r}: —")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
