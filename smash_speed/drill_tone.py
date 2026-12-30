"""打球音の音色から、打った音らしさを出す（ROADMAP N20）。

``drill_pick`` の点は、音については強さしか見ない。落ちた音・拾う音・構える音は打球音と強さが重なるので、打ち合いの外の余分な打球が残っていた。
音色は、ラケット・シャトル・会場・録音の機器で変わるので、**動画ごとに、その動画の音だけで**覚える（正解・ほかの動画・大きなモデルは使わない）。

1. ``sound_shapes``：音の始まりと、そのすぐ後の、周波数の帯ごとの強さの形。全体の強さは抜く（強さは ``drill_pick`` が見ている）。
2. ``tone_scores``：はっきりした打球の音（点が高く、選ばれた候補）と、はっきり打球でない音（点が低く、選ばれなかった候補）を分ける 1 次式を作り、
   すべての音の対数オッズを返す。音を時刻の順の塊に分け、その塊を使わずに作った式で点を付ける（自分の音を覚えただけの点にしない）。
   学ぶ音が足りない・音色で分けられない動画では None（今までどおり、音色を使わない）。
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

BANDS_HZ = np.geomspace(200.0, 20000.0, 17)   # 帯の境
WINDOW_S = 0.012           # 1 つの窓の長さ [s]
CLEAR_HIT = 4.0            # 点がこれより高く、選ばれた候補の音を「はっきりした打球」とする
CLEAR_OTHER = -4.0         # 点がこれより低く、選ばれなかった候補の音を「はっきり打球でない」とする
MIN_EACH = 30              # どちらかがこれより少なければ使わない
MIN_AUC = 0.85             # 学ぶのに使わない音で、2 つを分ける力がこれより低ければ使わない
N_FOLDS = 5
FOLD_BLOCK = 40            # 続いた候補をこの数ずつ同じ組に入れる（同じ打ち合いの音を、学ぶ側と確かめる側に分けない）
RIDGE = 3.0


def _band_power(x: np.ndarray, start: int, n: int, k: int, rate: int, bands: list[np.ndarray]) -> np.ndarray | None:
    """``start`` から長さ ``n`` の窓 ``k`` 個の、帯ごとの平均の強さ。はみ出すなら None。"""
    if start < 0 or start + k * n > len(x):
        return None
    p = np.abs(np.fft.rfft(x[start:start + k * n].reshape(k, n) * np.hanning(n), axis=1)) ** 2
    m = p.mean(0)
    return np.array([m[b].mean() if len(b) else 0.0 for b in bands])


def sound_shapes(x: np.ndarray, rate: int, times: np.ndarray) -> np.ndarray:
    """音の始まりの時刻 ``times`` ごとの音色（帯の数 × 2 列）。測れない所は NaN。"""
    n = int(WINDOW_S * rate)
    f = np.fft.rfftfreq(n, 1.0 / rate)
    bands = [np.flatnonzero((f >= a) & (f < b)) for a, b in zip(BANDS_HZ[:-1], BANDS_HZ[1:])]
    near = int(0.004 * rate)
    out = np.full((len(times), 2 * len(bands)), np.nan)
    for k, t in enumerate(times):
        i = int(t * rate) if np.isfinite(t) else -1
        if i < near or i + near > len(x):
            continue
        i += int(np.argmax(np.abs(x[i - near:i + near]))) - near      # いちばん大きく振れた所
        quiet = _band_power(x, i - int(0.065 * rate), n, 4, rate, bands)
        first = _band_power(x, i - int(0.002 * rate), n, 1, rate, bands)
        later = _band_power(x, i + n, n, 2, rate, bands)
        if quiet is None or first is None or later is None:
            continue
        floor = 1e-12 + 1e-3 * float(first.max())
        a, b = (np.log(np.maximum(p - quiet, 0.0) + floor) for p in (first, later))
        out[k] = np.r_[a - a.mean(), b - a.mean()]
    return out


def _fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """2 つの組の重みをそろえたロジスティック回帰の係数（最後が切片）。"""
    w = np.where(y > 0, 0.5 / y.sum(), 0.5 / (1 - y).sum()) * len(y)
    a = np.c_[x, np.ones(len(x))]

    def loss(c: np.ndarray) -> tuple[float, np.ndarray]:
        s = a @ c
        p = 1.0 / (1.0 + np.exp(-np.clip(s, -50, 50)))
        return (float(np.sum(w * (np.logaddexp(0, s) - y * s)) + RIDGE * np.sum(c[:-1] ** 2)),
                a.T @ (w * (p - y)) + np.r_[2 * RIDGE * c[:-1], 0.0])

    return minimize(loss, np.zeros(a.shape[1]), jac=True, method="L-BFGS-B").x


def _auc(a: np.ndarray, b: np.ndarray) -> float:
    s = np.sort(b)
    return float((np.searchsorted(s, a, "left") + np.searchsorted(s, a, "right")).mean() / (2 * len(s)))


def tone_scores(shapes: np.ndarray, score: np.ndarray, picked: np.ndarray) -> np.ndarray | None:
    """候補ごとの、打球音らしさ（対数オッズ。0 が半々）。音のない候補は 0。使えない動画では None。

    Args:
        shapes: ``sound_shapes``（候補の時刻の順。音のない候補は NaN）
        score: 候補の点（``PickModel.score``）
        picked: 音色を使わずに選んだ候補か
    """
    ok = np.isfinite(shapes).all(axis=1)
    hit = ok & picked & (score > CLEAR_HIT)
    other = ok & ~picked & (score < CLEAR_OTHER)
    if min(hit.sum(), other.sum()) < MIN_EACH:
        return None
    train = hit | other
    mean, scale = shapes[train].mean(0), shapes[train].std(0) + 1e-6
    x = np.clip((np.where(ok[:, None], shapes, mean) - mean) / scale, -4.0, 4.0)
    fold = (np.arange(len(x)) // FOLD_BLOCK) % N_FOLDS
    out = np.zeros(len(x))
    for k in range(N_FOLDS):
        use = train & (fold != k)
        if min((use & hit).sum(), (use & other).sum()) < MIN_EACH // 2:
            return None
        c = _fit(x[use], hit[use].astype(float))
        out[fold == k] = x[fold == k] @ c[:-1] + c[-1]
    if _auc(out[hit], out[other]) < MIN_AUC:
        return None
    return np.where(ok, out, 0.0)
