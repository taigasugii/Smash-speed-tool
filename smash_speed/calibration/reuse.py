"""ほかの動画で作ったコート合わせの中から、この動画とカメラの位置が同じものを探す。

三脚を動かさずに何本も撮ると、コート合わせは 1 回で済むはずだが、どの合わせが使えるかを人が覚えておくのは難しい。
合わせを作った動画が残っていれば、そのコマとこの動画のコマの背景が重なるかで見分ける（三脚が同じなら、画面の動きは 0 に近い）。
残っていなければ、合わせのコートをこの動画のコマに描き、描いた位置に本当にラインが写っているかを数える。ラインの多い体育館では、
違う位置の合わせでも 6〜7 本が偶然に重なる（ずれは大きい）ので、ずれの小さいものだけにする。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from smash_speed.calibration.io import calib_hints, load_calibration
from smash_speed.calibration.snap import LINES, CourtSnapper
from smash_speed.camera_shift import MIN_SHIFT, _features, frame_shift

MIN_LINES = 4            # 描いた位置に写っているラインの数の下限
MAX_OFF_PX = 1.25        # 描いた位置からのずれの上限 [px]（1920 px 換算。同じ位置では 0.5〜1.2 px、違う位置では 1.3〜4.9 px だった）
MAX_RMSE_PX = 8.0        # 点のずれがこれより大きい合わせは、元が正しくないので候補にしない（1920 px 換算）
WORK_WIDTH = 1920        # 調べる画像の横幅 [px]


def court_lines_seen(img: np.ndarray, camera: Any) -> dict[str, float]:
    """``camera``（画像の大きさは ``img`` と同じ縦横比）で描いたコートの位置に写っているラインと、そのずれ [px]。"""
    k = img.shape[1] / camera.width
    X = np.array([[x, y, 0.0] for x in np.linspace(-6.7, 6.7, 15) for y in np.linspace(-3.05, 3.05, 9)])
    uv = camera.project(X) * k
    seen = ((X - camera.center) @ camera.R[2] > 0.3) & (uv >= 0).all(axis=1) & (uv < (img.shape[1], img.shape[0])).all(axis=1)
    if seen.sum() < 8:
        return {}
    Hm, _ = cv2.findHomography(X[seen][:, :2], uv[seen], 0)
    return CourtSnapper().lines_at(img, Hm / Hm[2, 2], X[seen][0, :2]) if Hm is not None else {}


def _source_frame(data: dict[str, Any], folder: Path | None) -> np.ndarray | None:
    """合わせを作った動画の、合わせたコマ。動画が元の場所になければ ``folder``（今の動画のフォルダ）でも探す。読めなければ None。"""
    v = data.get("video")
    if not v:
        return None
    name = str(v).replace("\\", "/")
    for p in [Path(name), *([folder / Path(name).name] if folder else [])]:
        if not p.is_file():
            continue
        cap = cv2.VideoCapture(str(p))
        cap.set(cv2.CAP_PROP_POS_MSEC, 1000.0 * float(data.get("frame_time_s") or 0.0))     # 背景を見るだけなので、数コマずれてもよい
        ok, img = cap.read()
        cap.release()
        if ok:
            return img
    return None


def find_reusable(img: np.ndarray, paths: list[Path], folder: Path | None = None) -> dict[str, Any] | None:
    """``paths`` の合わせのうち、画像 ``img`` にいちばんよく合うもの（なければ None）。

    Returns:
        ``path``・``video``・``by``（"background" 背景が重なった / "lines" ラインが重なった）・
        ``lines``（写っていたラインの数。背景で決めたときは None）・``off_px``（ずれの中央値、1920 px 換算。"background" では画面の動き）・
        ``points``（クリックした点を ``img`` の大きさに直したもの）・``hints``・``view``
    """
    h, w = img.shape[:2]
    small = cv2.resize(img, (WORK_WIDTH, round(h * WORK_WIDTH / w)), interpolation=cv2.INTER_AREA) if w > WORK_WIDTH else img
    here = _features(small)
    best: dict[str, Any] | None = None
    for p in paths:
        try:
            cam, data = load_calibration(p)
            pts = {q["name"]: q["image_px"] for q in data.get("points", []) if not q.get("excluded")}
            rmse = float(data.get("rmse_px") or 0.0) / max(1.0, cam.width / 1920)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if abs(cam.width / cam.height - w / h) > 0.01 or len(pts) < 6 or rmse > MAX_RMSE_PX:
            continue
        src = _source_frame(data, folder)
        if src is not None:
            shift = frame_shift(_features(src), here, h / w) if abs(src.shape[1] / src.shape[0] - w / h) <= 0.01 else None
            if shift is None or shift > MIN_SHIFT:
                continue
            by, n, off, rank = "background", None, shift * WORK_WIDTH, (1, -shift)
        else:
            seen = court_lines_seen(small, cam)
            off = float(np.median(list(seen.values()))) if seen else np.inf
            both = {LINES[n][0] for n in seen} == {"x", "y"}      # 縦・横の両方のラインが重なること（床板の継ぎ目は片方の向きにそろう）
            if len(seen) < MIN_LINES or not both or off > MAX_OFF_PX:
                continue
            by, n, rank = "lines", len(seen), (0, len(seen) - off)
        if best and rank <= best["rank"]:
            continue
        k = w / cam.width
        best = {"path": str(p), "video": data.get("video"), "by": by, "rank": rank, "lines": n, "off_px": round(off, 1),
                "points": {n: [round(float(v) * k, 1) for v in uv] for n, uv in pts.items()},
                "hints": calib_hints(data, k), "view": (data.get("meta") or {}).get("view")}
    if best:
        best.pop("rank")
    return best
