"""打球の正解を確かめる重ね図（agent/truth/hit_sheets.py）と、確かめた結果の表。"""

import csv
import importlib.util
from pathlib import Path

import numpy as np

TRUTH = Path(__file__).resolve().parents[1] / "agent" / "truth"


def _tool():
    spec = importlib.util.spec_from_file_location("hit_sheets", TRUTH / "hit_sheets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_overlay_colors_before_red_contact_green_after_blue():
    frames = np.full((15, 60, 200), 80, np.uint8)
    for i in range(15):                         # 右へ動く明るい点
        frames[i, 28:32, 10 + 12 * i:14 + 12 * i] = 240
    img = _tool().motion_overlay(frames, 7)
    b, g, r = (img[30, 11 + 12 * i].astype(int) for i in (0, 7, 14))
    assert b[2] > 150 and b[0] < 100            # 打つ前は赤
    assert g[1] > 200 and g[0] < 100 and g[2] < 100    # その瞬間は緑
    assert r[0] > 150 and r[2] < 100            # 打った後は青
    assert np.ptp(img[5, 100]) == 0             # 動かない所は灰色のまま


def test_check_table_covers_every_drill_label():
    with open(TRUTH / "drill_hits_check.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for name in ("IMG_5286", "IMG_5287", "IMG_5288", "IMG_5289"):
        with open(TRUTH / f"{name}_hits.csv", encoding="utf-8") as f:
            truth = [r["t_s"] for r in csv.DictReader(f)]
        assert [r["t_s"] for r in rows if r["video"] == name and r["kind"] == "label"] == truth
    assert {r["verdict"] for r in rows} <= {"agree", "disagree", "cant_tell"}
