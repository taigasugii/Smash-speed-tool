"""動画の全コマを、いくつかの区間に分けて同時に読む（結果は順に読んだときと同じ）。

4K の動画では、1 コマを画像の配列に直すところ（色の変換）と縮小が 1 本の流れで進み、CPU のほとんどが空いている。
区間ごとに動画を開いて別のスレッドで読むと、その待ちがなくなる（OpenCV は計算の間 GIL を放す）。

区間の頭は ``VideoReader.iter_range`` がコマの時刻を確かめて探すので、読むコマは順に読んだときと同じ。どこかの区間で
コマが足りなかった（途中が壊れている動画など）ときは、最初から順に読み直す。
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from smash_speed.video_io import VideoMeta, VideoReader

MIN_CHUNK = 150          # 区間の長さの下限 [コマ]（頭を探す手間より短くしない）
MAX_READERS = 6          # 同時に開く数の上限（4K の 1 本で 0.2〜0.3 GB のメモリを使う）


def n_readers(n_frames: int, cpus: int | None = None) -> int:
    """同時に読む数。CPU の 4 スレッドに 1 つまで（1 つの読み込みの中でも、復号は並んで動く）。"""
    cpus = cpus or os.cpu_count() or 1
    return max(1, min(MAX_READERS, cpus // 4, n_frames // MIN_CHUNK))


def read_into(meta: VideoMeta, i0: int, i1: int, convert: Callable[[np.ndarray], np.ndarray], out: np.ndarray,
              readers: int | None = None, progress: Callable[[int], None] | None = None) -> int:
    """コマ ``i0``〜``i1``（両端を含む）を ``convert`` した画像を ``out[0]`` から順に入れ、頭から続けて読めたコマの数を返す。

    ``progress`` には、読んだコマの数を 600 コマごとに渡す。
    """
    n = i1 - i0 + 1
    readers = n_readers(n) if readers is None else max(1, min(readers, n))
    ts = meta.timestamps
    lock, stop = threading.Lock(), threading.Event()
    total = [0]

    def run(a: int, b: int, alone: bool = False) -> int:
        k = a
        with VideoReader(meta) as reader:
            for i, _, img in reader.iter_range(float(ts[a]) - 1e-6, float(ts[b]) + 1e-6):
                if stop.is_set() or (i != k and not alone):
                    break
                if i > k:                        # 読めずに飛んだコマは、直前のコマで埋める
                    out[k - i0:i - i0] = out[max(k - 1, i0) - i0]
                out[i - i0] = convert(img)
                k = i + 1
                with lock:
                    total[0] += 1
                    if progress and total[0] % 600 == 0:
                        progress(total[0])
        if k <= b:
            stop.set()       # ほかの区間も止めて、順に読む方へ
        return k - a

    if readers > 1:
        edges = np.linspace(i0, i1 + 1, readers + 1).round().astype(int)
        with ThreadPoolExecutor(readers) as ex:
            try:
                got = list(ex.map(run, edges[:-1], edges[1:] - 1))
            except (OSError, RuntimeError):      # 動画をいくつも開けないとき
                got = [0]
        if sum(got) == n:
            return n
        stop.clear()
        total[0] = 0
    return run(i0, i1, alone=True)
