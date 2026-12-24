"""打球の正解を、付け方とは別に確かめるための道具（画像は Git に入れない場所に書く）。

時刻の前後のコマの「動いた所」を 1 枚に重ねる：打つ前は赤→黄、その瞬間は緑、打った後は水色→青。打球なら、赤い点の列が
ラケットの所で折り返して青い点の列になるので、打球かどうかと打った側が 1 枚で分かる（IMG_528x の確かめに使った。A1）。

使い方（``--out`` は ``outputs/`` の下など。人が写るので画像は公開しない）::

    python agent/truth/hit_sheets.py IMG_5286 --labels --out outputs/truth/sheets          # 正解の時刻（側は出さない）
    python agent/truth/hit_sheets.py IMG_5286 --range 260.3 267.6 --out outputs/truth/gap  # 続けて見る（見落とし探し）
    python agent/truth/hit_sheets.py IMG_5286 --times 618.94 639.73 --out outputs/truth/x

動画は ``.agent/config.json`` の ``videos_dir`` か ``--videos`` から探す。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HALF = 7          # 前後に重ねるコマの数（30 fps で ±0.23 秒）
DIFF = 22         # 動いた所とみなす明るさの差
STEP_S = 0.47     # ``--range`` の刻み。±HALF コマで切れ目なく見える [s]


def motion_overlay(frames: np.ndarray, center: int) -> np.ndarray:
    """白黒のコマ（(n, 高さ, 幅)）の動いた所を、``center`` 番目を境に色を変えて 1 枚の BGR 画像に重ねる。"""
    g = np.asarray(frames, np.int16)
    n_side = max(center, len(g) - 1 - center, 1)
    background = np.median(g, axis=0)
    out = np.repeat((g[center] * 0.45)[..., None], 3, axis=2).astype(np.float32)
    for i, f in enumerate(g):
        k = (i - center) / n_side
        moved = cv2.dilate((np.abs(f - background) > DIFF).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        color, alpha = ((60, 255, 60), 1.0) if k == 0 else ((0, int(200 * (1 + k)), 255), 0.75) if k < 0 \
            else ((255, int(200 * (1 - k)), 0), 0.75)
        out[moved] = out[moved] * (1 - alpha) + np.array(color, np.float32) * alpha
    return out.clip(0, 255).astype(np.uint8)


def read_gray(cap: cv2.VideoCapture, fps: float, t: float, width: int) -> tuple[np.ndarray, int] | None:
    """時刻 ``t`` の前後 ``HALF`` コマを縮めた白黒で読む。（コマ, 真ん中の番号）。"""
    first = max(0, int(round(t * fps)) - HALF)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    out = []
    for _ in range(2 * HALF + 1):
        ok, img = cap.read()
        if not ok:
            break
        size = (width, round(width * img.shape[0] / img.shape[1]))
        out.append(cv2.cvtColor(cv2.resize(img, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
    center = int(round(t * fps)) - first
    return (np.stack(out), center) if len(out) > center else None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name", help="動画の名前（拡張子なし）")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--labels", action="store_true", help="agent/truth/<名前>_hits.csv の時刻")
    ap.add_argument("--times", type=float, nargs="*", default=[])
    ap.add_argument("--range", type=float, nargs=2, metavar=("始め", "終わり"))
    ap.add_argument("--videos", type=Path)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--columns", type=int, default=3)
    a = ap.parse_args(argv)
    times = list(a.times)
    if a.labels:
        rows = (ROOT / "agent" / "truth" / f"{a.name}_hits.csv").read_text(encoding="utf-8").splitlines()[1:]
        times += [float(r.split(",")[0]) for r in rows if r.strip()]
    if a.range:
        times += list(np.arange(a.range[0], a.range[1], STEP_S))
    cfg = ROOT / ".agent" / "config.json"
    folder = a.videos or Path(json.loads(cfg.read_text(encoding="utf-8"))["videos_dir"])
    video = next(p for p in sorted(folder.glob(a.name + ".*")) if p.suffix.lower() in (".mov", ".mp4"))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    a.out.mkdir(parents=True, exist_ok=True)
    tiles: list[np.ndarray] = []
    per_sheet = a.columns * 4
    for i, t in enumerate(times):
        got = read_gray(cap, fps, t, a.width * 2)
        if got is not None:
            img = motion_overlay(*got)
            img = cv2.resize(img, (a.width, round(a.width * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
            cv2.putText(img, f"{t:.2f}", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            tiles.append(img)
        if tiles and (len(tiles) == per_sheet or i == len(times) - 1):
            tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % a.columns)
            sheet = np.vstack([np.hstack(tiles[k:k + a.columns]) for k in range(0, len(tiles), a.columns)])
            path = a.out / f"{a.name}_{i // per_sheet:02d}.jpg"
            ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                path.write_bytes(buf.tobytes())    # 日本語の場所でも書けるように
                print(path)
            tiles = []


if __name__ == "__main__":
    main()
