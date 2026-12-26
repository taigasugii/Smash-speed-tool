"""基礎打ちの打球の正解を増やす区間を、くじで決める（N13b。``drill_n16_windows.json`` は N16）。

動画を 40 秒ずつに切り、前からある正解の区間（``drill_windows.json``）と ±5 秒以内で重なるものを除いて、決めた乱数の種で引く。
見つけた打球・音・コマは使わない（どんな所が当たるかを見て選び直さない）::

    python agent/truth/pick_windows.py      # drill_extra_windows.json を書く
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SEED = 20261226
LENGTH_S, MARGIN_S = 40.0, 5.0
DURATION_S = {"IMG_5286": 679.6, "IMG_5287": 438.0, "IMG_5288": 1026.7, "IMG_5289": 860.3}
COUNT = {"IMG_5286": 2, "IMG_5287": 2, "IMG_5288": 2, "IMG_5289": 6}    # 画面の外で打つ IMG_5289 を多めにする


# N16：前の 2 回の区間を除いて、別の種で引く（240 秒。動画の割合は同じ）
N16_SEED = 20261227
N16_COUNT = {"IMG_5286": 1, "IMG_5287": 1, "IMG_5288": 1, "IMG_5289": 3}


def draw(seed: int = SEED, count: dict[str, int] = COUNT, skip: tuple[str, ...] = ("drill_windows.json",)
         ) -> dict[str, list[list[float]]]:
    """動画ごとの新しい区間（時刻の順）。``skip`` のファイルの区間と重なる所は引かない。"""
    files = [json.loads((HERE / f).read_text(encoding="utf-8")) for f in skip]
    used = {name: [w for f in files for w in f[name]] for name in count}
    rng = np.random.default_rng(seed)
    out = {}
    for name, n in count.items():
        free = [[a, a + LENGTH_S] for a in np.arange(0.0, DURATION_S[name] - LENGTH_S, LENGTH_S).tolist()
                if all(a + LENGTH_S + MARGIN_S <= lo or a - MARGIN_S >= hi for lo, hi in used[name])]
        out[name] = [free[i] for i in sorted(rng.choice(len(free), n, replace=False))]
    return out


def write(name: str, windows: dict[str, list[list[float]]]) -> None:
    rows = ",\n".join(f'  "{k}": {json.dumps(v)}' for k, v in windows.items())
    (HERE / name).write_text("{\n" + rows + "\n}\n", encoding="utf-8")


if __name__ == "__main__":
    write("drill_extra_windows.json", draw())
    write("drill_n16_windows.json", draw(N16_SEED, N16_COUNT, ("drill_windows.json", "drill_extra_windows.json")))
