"""基礎打ちの打球の正解を増やす区間を、くじで決める（N13b）。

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


def draw() -> dict[str, list[list[float]]]:
    """動画ごとの新しい区間（時刻の順）。"""
    used = json.loads((HERE / "drill_windows.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(SEED)
    out = {}
    for name, n in COUNT.items():
        free = [[a, a + LENGTH_S] for a in np.arange(0.0, DURATION_S[name] - LENGTH_S, LENGTH_S).tolist()
                if all(a + LENGTH_S + MARGIN_S <= lo or a - MARGIN_S >= hi for lo, hi in used[name])]
        out[name] = [free[i] for i in sorted(rng.choice(len(free), n, replace=False))]
    return out


if __name__ == "__main__":
    rows = ",\n".join(f'  "{k}": {json.dumps(v)}' for k, v in draw().items())
    (HERE / "drill_extra_windows.json").write_text("{\n" + rows + "\n}\n", encoding="utf-8")
