"""解析する区間の途中でカメラが動いたかを調べる（ROADMAP P17）。

コート合わせは 1 コマで決めて動画の全部に使うので、途中で三脚が動く・倒れる・向きを変えると、その後の位置と初速は気づかないまま
ずれる。区間から等間隔に取ったコマを、コート合わせをしたコマ（同じ動画のとき。分からなければ区間の最初のコマ）と比べ、動かない
背景の特徴点（ORB）の対応から画面全体の動きを求める。選手やシャトルの動きは、全体の動きと合わない対応として捨てられる。

目安（合成のカメラ 4 つ）：画面の幅の 1%（横 1920 で 19 px）ずれると、床の位置は横のずれで 0.2〜0.3 m、縦のずれで 0.6〜1.3 m、初速は
1〜2% 変わる。その半分から知らせる。動いていない本物の動画 4 本の測りのゆれは 0.12%（17 分）まで。
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

WIDTH = 960                # 比べるときの画像の幅 [px]
MIN_SHIFT = 0.005          # これより大きく動いたら知らせる（画面の幅に対する割合）
MIN_MATCHES = 25           # 全体の動きと合う対応がこれより少なければ、そのコマは判定しない
STEP_S = 30.0              # コマの間隔 [s]
MAX_FRAMES = 20            # 調べるコマの数の上限
_MARKS = np.array([[0.2, 0.35], [0.8, 0.35], [0.5, 0.6], [0.2, 0.9], [0.8, 0.9]])     # 動きを測る画面の上の点（割合）


def _features(img: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    h, w = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if w > WIDTH:
        g = cv2.resize(g, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_AREA)
    kp, des = cv2.ORB_create(2000, fastThreshold=7).detectAndCompute(g, None)
    return np.float32([k.pt for k in kp]).reshape(-1, 2) / g.shape[1], des


def frame_shift(a: tuple[np.ndarray, np.ndarray | None], b: tuple[np.ndarray, np.ndarray | None], aspect: float) -> float | None:
    """2 コマの間の画面の動きの大きさ（幅に対する割合、画面の 5 か所の中央値）。対応が足りなければ None。"""
    if a[1] is None or b[1] is None or min(len(a[0]), len(b[0])) < MIN_MATCHES:
        return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(a[1], b[1])
    if len(m) < MIN_MATCHES:
        return None
    p, q = a[0][[x.queryIdx for x in m]], b[0][[x.trainIdx for x in m]]
    M, ok = cv2.estimateAffinePartial2D(p * WIDTH, q * WIDTH, method=cv2.RANSAC, ransacReprojThreshold=2.0,
                                        maxIters=5000, confidence=0.999)
    if M is None or int(ok.sum()) < MIN_MATCHES:
        return None
    marks = _MARKS * [WIDTH, WIDTH * aspect]
    return float(np.median(np.linalg.norm(marks @ M[:, :2].T + M[:, 2] - marks, axis=1)) / WIDTH)


def sample_times(t0: float, t1: float) -> list[float]:
    n = int(np.clip(np.ceil((t1 - t0) / STEP_S) + 1, 5, MAX_FRAMES))
    return [float(t) for t in np.linspace(t0, t1, n)]


def moved_span(times: list[float], shifts: list[float | None], min_shift: float = MIN_SHIFT) -> dict[str, float] | None:
    """動いた区間：``min_shift`` を超えたコマが 2 つ以上続く所（最後のコマだけのときは、録画を止める動作とみなして数えない）。

    Returns:
        ``after_s``・``before_s``（この間に動いた）、``until_s``（元に戻ったコマ。戻らなければ None）、``shift``（その間の中央値）
    """
    seen = [(t, s) for t, s in zip(times, shifts) if s is not None]
    i = 0
    while i < len(seen):
        if seen[i][1] <= min_shift:
            i += 1
            continue
        j = i
        while j < len(seen) and seen[j][1] > min_shift:
            j += 1
        if j - i >= 2:
            return {"after_s": round(seen[i - 1][0], 1) if i else None, "before_s": round(seen[i][0], 1),
                    "until_s": round(seen[j][0], 1) if j < len(seen) else None,
                    "shift": round(float(np.median([s for _, s in seen[i:j]])), 4)}
        i = j
    return None


def camera_moved(video: str | Path, times: Iterable[float], ref_s: float | None = None, cfg: dict[str, Any] | None = None,
                 meta: Any = None) -> dict[str, Any] | None:
    """区間の途中でカメラが動いていれば、``moved_span`` の中身。動いていない・分からないときは None。"""
    from smash_speed.video_io import VideoReader, probe

    meta = meta or probe(video, cfg=cfg)
    times = list(times)
    aspect = meta.height / meta.width
    with VideoReader(meta) as r:
        ref = _features(r.read_at(times[0] if ref_s is None else ref_s)[1])
        shifts = [frame_shift(ref, _features(r.read_at(t)[1]), aspect) for t in times]
    return moved_span(times, shifts)


def moved_text(m: dict[str, Any]) -> str:
    """画面・レポートに出す文。"""
    when = f"{m['before_s']:.0f} 秒より前" if m["after_s"] is None else f"{m['after_s']:.0f}〜{m['before_s']:.0f} 秒の間"
    back = "" if m["until_s"] is None else f"（{m['until_s']:.0f} 秒ごろには元に戻っています）"
    return (f"動画の途中（{when}）でカメラが動いています{back}。画面の幅の {100 * m['shift']:.1f}% ずれているので、"
            "その間の位置と初速は合っていません。動いた後の部分は、区間を分けて、コートを合わせ直してから解析してください。")


def check_camera(meta: Any, calib: str | Path, start_s: float | None = None, end_s: float | None = None) -> dict[str, Any] | None:
    """ショットの一覧の解析から呼ぶ。動いていれば ``moved_span`` に文（``text``）を足したもの、動いていなければ None。"""
    import json

    from smash_speed.calibration.io import frame_time_for

    data = json.loads(Path(calib).read_text(encoding="utf-8"))
    same = data.get("video") and Path(str(data["video"])).name == Path(meta.path).name
    t0 = float(meta.timestamps[0]) if start_s is None else start_s
    t1 = float(meta.timestamps[-1]) if end_s is None else min(end_s, float(meta.timestamps[-1]))
    ref = frame_time_for(data, meta) if same else None
    try:
        m = camera_moved(meta.path, sample_times(t0, t1), ref, meta=meta)
    except (cv2.error, OSError, RuntimeError, ValueError):       # 読めないコマがあっても、解析は止めない
        return None
    return None if m is None else {**m, "text": moved_text(m)}
