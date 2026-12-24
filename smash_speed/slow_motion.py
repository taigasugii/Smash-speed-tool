"""印のないスローモーションを、シャトルの画面の上の速さから見分ける（ROADMAP P の P1 の残り）。

240 fps で撮って 30 fps で書き出した動画は、ふつうの 30 fps の動画と同じに見え、そのまま解析すると速さ・テンポが 1/4〜1/8 に出る。
撮影の fps が書かれていれば ``video_io`` が知らせるが、書かれていない（編集アプリを通したものなど）ことがある。

動いているコマの上から 10% の速さ [画面の幅/秒] で決める。手元の実動画 8 本では 0.5〜1.7、合成の練習 4 種類 × カメラ 4 か所では
いちばん遠い角のカメラで 0.33（30〜240 fps）。240 fps を 8 倍に延ばすと、実動画 1 本で 0.09（4 倍で 0.15）、合成で 0.10〜0.29。4 倍（120 → 30 fps）では
0.12〜0.57 で、ふつうの動画と重なる。まちがって言わない方を大事にして線を引いたので、8 倍はほぼ見つかり、4 倍は遠くから撮ったものだけ見つかる。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

SLOW_P90 = 0.25        # 動いているコマの上から 10% の速さがこれより遅ければ、スローモーションとみなす [画面の幅/秒]
MIN_STEPS = 150        # これより動いているコマが少なければ決めない
MIN_LEN = 5            # つながりの長さの下限 [コマ]
MIN_SPREAD = 0.03      # つながりの広がりの下限 [画面の幅]（止まっている物・検出の揺れを外す）
MAX_STEP = 0.10        # 1 コマにこれより動いたら、別の物へ飛んだとみなして切る [画面の幅]
BASE_S = 0.03          # 速さを測る間隔 [s]（fps が高い動画で、検出の揺れが速さに出ないように）


def shuttle_speeds(det: pd.DataFrame, width: int) -> np.ndarray:
    """1 コマ 1 点の検出（``frame, timestamp, x_px, y_px, visible``）から、動いているシャトルの画面の上の速さ [画面の幅/秒]。"""
    d = det[det.visible > 0].sort_values("frame")
    if len(d) < MIN_LEN or d.frame.duplicated().any():      # 1 コマに何点もある検出（差分の検出）では測らない
        return np.empty(0)
    f, t, p = d.frame.to_numpy(), d.timestamp.to_numpy(float), d[["x_px", "y_px"]].to_numpy(float) / width
    cut = np.flatnonzero((np.diff(f) > 2) | (np.hypot(*np.diff(p, axis=0).T) > MAX_STEP)) + 1
    out = []
    for k in np.split(np.arange(len(d)), cut):
        if len(k) < MIN_LEN or np.hypot(*np.ptp(p[k], axis=0)) < MIN_SPREAD:
            continue
        n = int(np.clip(round(BASE_S / max(float(np.median(np.diff(t[k]))), 1e-6)), 1, len(k) - 1))
        out.append(np.hypot(*(p[k][n:] - p[k][:-n]).T) / (t[k][n:] - t[k][:-n]))
    return np.concatenate(out) if out else np.empty(0)


def slow_motion_warning(det: pd.DataFrame, width: int) -> str | None:
    """スローモーションらしければ、使う人に出す文を返す。"""
    v = shuttle_speeds(det, width)
    if len(v) < MIN_STEPS:
        return None
    p90 = float(np.percentile(v, 90))
    if p90 >= SLOW_P90:
        return None
    return ("シャトルの動きがとても遅いので、スローモーションの動画かもしれません。そうなら、速さは実際より遅く、打つ間隔は長く出ます。"
            "撮影したときの 1 秒のコマ数（240 など）を、ホームの「スロー動画の場合」（コマンドでは --capture-fps）に入れて、解析し直してください。")


def warn_if_slow(det: pd.DataFrame, meta: Any, progress: Callable[[str], None] = print) -> None:
    """撮影の fps が指定されていない動画なら確かめ、らしければ ``[注意]`` を出して ``meta.warnings`` に足す。"""
    if abs(meta.time_scale - 1.0) > 0.01:
        return
    w = slow_motion_warning(det, meta.width)
    if w and w not in meta.warnings:
        meta.warnings.append(w)
        progress(f"[注意] {w}")
