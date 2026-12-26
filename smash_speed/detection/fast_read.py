"""動画の全コマを、いくつかの区間に分けて同時に読む（結果は順に読んだときと同じ）。

4K の動画では、1 コマを画像の配列に直すところ（色の変換）と縮小が 1 本の流れで進み、CPU のほとんどが空いている。
区間ごとに動画を開いて別のスレッドで読むと、その待ちがなくなる（OpenCV は計算の間 GIL を放す）。

区間の頭は ``VideoReader.iter_range`` がコマの時刻を確かめて探すので、読むコマは順に読んだときと同じ。どこかの区間で
コマが足りなかった（途中が壊れている動画など）ときは、最初から順に読み直す。
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from smash_speed.video_io import VideoMeta, VideoReader

MIN_CHUNK = 150          # 区間の長さの下限 [コマ]（頭を探す手間より短くしない）
MAX_READERS = 4          # 同時に開く数の上限（6 本にしても、4K で 2 割ほどしか速くならない）
READER_GB = 0.7          # 4K の動画 1 本を開いて読むのに使うメモリ [GB]（測った値は 0.6）
KEEP_FREE_GB = 2.0       # ほかのアプリのために残すメモリ [GB]


def free_memory_gb() -> float | None:
    """いま使えるメモリ [GB]（Windows のコミットの残り。ほかの OS・調べられないときは None）。"""
    if sys.platform != "win32":
        return None

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("phys", "phys_free", "commit", "commit_free", "virt", "virt_free", "ext")]

    st = Status()
    st.length = ctypes.sizeof(Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return None
    return min(st.phys_free, st.commit_free) / 2**30


def n_readers(n_frames: int, cpus: int | None = None, free_gb: float | None = None) -> int:
    """同時に読む数。CPU の 4 スレッドに 1 つまで（1 つの読み込みの中でも、復号は並んで動く）で、空きメモリに入るだけ。"""
    cpus = cpus or os.cpu_count() or 1
    n = min(MAX_READERS, cpus // 4, n_frames // MIN_CHUNK)
    if n > 1:
        free_gb = free_memory_gb() if free_gb is None else free_gb
        if free_gb is not None:
            n = min(n, int((free_gb - KEEP_FREE_GB) / READER_GB))
    return max(1, n)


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
            except (OSError, RuntimeError, MemoryError, cv2.error):      # 動画をいくつも開けないとき
                got = [0]
        if sum(got) == n:
            return n
        stop.clear()
        total[0] = 0
    return run(i0, i1, alone=True)
