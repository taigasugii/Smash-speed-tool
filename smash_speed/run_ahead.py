"""用意 → モデル → 後始末 を、順番と結果を変えずに重ねて進める（GPU を待たせない）。

モデルは 1 つのスレッドで、渡された順に 1 つずつ動かす。用意（縮小・並べ替え）と後始末（枠の取り出し・保存）だけを別の
スレッドで先に・後から進めるので、結果は 1 つずつ順に進めたときと同じになる。numpy・OpenCV は計算の間 GIL を放すので、
スレッドで並ぶ。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any


def run_ahead(items: Iterable[Any], prepare: Callable[[Any], Any], run: Callable[[Any], Any],
              finish: Callable[[Any, Any], Any], ahead: int = 6, workers: int = 3) -> Iterator[Any]:
    """``finish(item, run(prepare(item)))`` を、``items`` の順に返す。

    ``items`` は別の 1 つのスレッドで順に取り出す（動画の読み込みも先に進む）。``run`` は、この関数を呼んだスレッドで順に呼ぶ。
    先に進めるのは ``ahead`` 個まで（メモリにためすぎない）。どこかで起きた例外は、そのまま呼んだ側に出る。
    """
    end = object()
    it = iter(items)

    def take() -> Any:
        return next(it, end)

    with ThreadPoolExecutor(1) as reader, ThreadPoolExecutor(workers) as pool:
        try:
            reading = deque(reader.submit(take) for _ in range(ahead))
            ready: deque = deque()
            done: deque = deque()
            more = True
            while more or ready:
                while more and len(ready) < ahead:
                    item = reading.popleft().result()
                    if item is end:
                        more = False
                        break
                    reading.append(reader.submit(take))
                    ready.append((item, pool.submit(prepare, item)))
                    if reading and not reading[0].done():
                        break                      # 次がまだ読めていなければ、用意のできたものを先にモデルへ
                if ready:
                    item, x = ready.popleft()
                    done.append(pool.submit(finish, item, run(x.result())))
                while len(done) > ahead or (done and done[0].done()):
                    yield done.popleft().result()
            while done:
                yield done.popleft().result()
        finally:
            for f in (*reading, *(x for _, x in ready), *done):
                f.cancel()
