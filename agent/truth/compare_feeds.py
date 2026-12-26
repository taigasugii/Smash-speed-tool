"""増やした仮の正解（N13b の打球 + N15 の球出し）で、基礎打ちの打ち合いの区切りを測る（N15）。

正解は AI が付けた仮のもの：打球は ``IMG_528x_extra_hits.csv``、とぎれは ``drill_extra_feeds.csv``（間が 1.15 秒以上か、同じ人が続く所だけを
見て付けた。ほかの間は続きとする）。区間は ``drill_extra_windows.json``。``extra_streaks`` が、``drill.score_drill_segments`` に渡せる形にする。
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from smash_speed.drill import IGNORE_NOTE

HERE = Path(__file__).parent
UNSURE = "決められない"
# 「決められない」とぎれの扱い
MODES = ("数えない", "とぎれとする", "続きとする")


def extra_streaks(mode: str = MODES[0]) -> dict[str, tuple[pd.DataFrame, list[list[float]]]]:
    """動画ごとの（``rally`` の付いた打球の正解, 区間）。数えない扱いでは、決められないとぎれの前後の打ち合いを「つなぎ」にして外す。"""
    feeds = pd.read_csv(HERE / "drill_extra_feeds.csv")
    out = {}
    for name, windows in json.loads((HERE / "drill_extra_windows.json").read_text(encoding="utf-8")).items():
        d = pd.read_csv(HERE / f"{name}_extra_hits.csv").astype({"note": object})
        d["note"] = d.note.fillna("")
        d.loc[d.note.str.contains(UNSURE, regex=False), "note"] = IGNORE_NOTE
        f = feeds[feeds.video == name]
        verdict = dict(zip(f.t_next.round(2), f.verdict))
        d["rally"], rally, skip = float("nan"), 0, set()
        for k, w in enumerate(windows):
            rally += 1
            for i in d.index[(d.t_s >= w[0]) & (d.t_s <= w[1])]:
                v = verdict.get(round(d.t_s[i], 2))
                if v == "とぎれ" or (v == UNSURE and mode != MODES[2]):
                    rally += 1
                    if v == UNSURE and mode == MODES[0]:
                        skip |= {rally - 1, rally}
                if d.note[i] != IGNORE_NOTE:
                    d.loc[i, "rally"] = rally
        d.loc[d["rally"].isin(skip), ["note", "rally"]] = [IGNORE_NOTE, float("nan")]
        out[name] = d, windows
    return out
