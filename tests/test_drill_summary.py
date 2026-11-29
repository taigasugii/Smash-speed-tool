"""基礎打ちのまとめと時間の中の変化（drill.py の G5）とレポートのテスト。"""

import json

import numpy as np
import pandas as pd

from smash_speed.drill import (DETECT_INFO_FILE, HITS_FILE, SEGMENTS_FILE, STATS_FILE, load_drill_kind, summarize,
                               summarize_dir)
from smash_speed.rally_report import REPORT_FILE, build_drill_report, trend_svg


def _session(intervals: list[float], n_hits: int = 10, pause: float = 6.0, n_streaks: int = 12):
    """``n_streaks`` 回の打ち合い（それぞれ ``n_hits`` 本、i 回目は間隔 ``intervals[i % len]``）と、その hits・segments。"""
    rows, segs, t = [], [], 0.0
    for k in range(n_streaks):
        dt = intervals[k % len(intervals)]
        ts = t + dt * np.arange(n_hits)
        rows += [(float(x), "ho"[j % 2]) for j, x in enumerate(ts)]
        segs.append((k, ts[0], ts[-1], n_hits, (n_hits + 1) // 2, n_hits // 2, "", "gap"))
        t = ts[-1] + pause
    hits = pd.DataFrame(rows, columns=["t", "side"])
    seg = pd.DataFrame(segs, columns=["segment", "t_start", "t_end", "n_hits", "n_h", "n_o", "end", "reason"])
    return hits, seg, t


def test_summarize_tempo_streaks_and_active_time():
    hits, seg, dur = _session([0.6])
    st = summarize(hits, seg, dur, kind="drive")
    assert st["n_hits"] == 120 and st["n_streaks"] == 12
    assert st["tempo"]["median_s"] == 0.6 and st["tempo"]["cv"] == 0.0
    assert st["streak_hits"]["median"] == 10 and st["streak_hits"]["share_10_plus"] == 1.0
    # 打ち合っていた時間：1 回 9 間隔 + 1 間隔 = 6.0 秒 × 12
    assert abs(st["active_s"] - 72.0) < 0.1 and 0 < st["active_share"] < 1
    assert st["tempo_by_side"]["h"]["median_s"] == 0.6


def test_trend_words_say_tempo_dropped():
    # はじめ 0.6 秒、終わり 0.66 秒（10% 遅い）
    hits, seg, dur = _session([0.6] * 6 + [0.63] * 3 + [0.66] * 6, n_streaks=30, pause=8.0)
    st = summarize(hits, seg, dur)
    assert len(st["trend"]) >= 3
    words = " ".join(st["trend_words"])
    assert "打つ間隔が" in words and "長くなった" in words


def test_steady_session_says_no_change():
    hits, seg, dur = _session([0.6], n_streaks=30, pause=8.0)
    words = summarize(hits, seg, dur)["trend_words"]
    assert any("あまり変わらない" in w for w in words)


def test_report_has_drill_section_and_charts():
    hits, seg, dur = _session([0.6] * 6 + [0.7] * 6, n_streaks=30, pause=8.0)
    st = summarize(hits, seg, dur, kind="smash")
    html = build_drill_report(st, title="test")
    assert "<h2>基礎打ち</h2>" in html and "<h2>時間の中の変化</h2>" in html
    assert "練習の種類：スマッシュ" in html and html.count("<svg") == 3
    assert 'name="viewport"' in html and "<script" not in html


def test_trend_svg_skips_missing_bins():
    trend = [{"t_start": 0.0, "v": 1.0}, {"t_start": 120.0, "v": None}, {"t_start": 240.0, "v": 1.2},
             {"t_start": 360.0, "v": 1.1}]
    svg = trend_svg(trend, "v", "x")
    assert svg.count("<polyline") == 1 and svg.count("<circle") == 3
    assert trend_svg(trend[:1], "v", "x") == ""


def test_summarize_dir_writes_stats_and_report(tmp_path):
    hits, seg, dur = _session([0.6], n_streaks=5)
    hits.to_csv(tmp_path / HITS_FILE, index=False)
    seg.to_csv(tmp_path / SEGMENTS_FILE, index=False)
    (tmp_path / DETECT_INFO_FILE).write_text(json.dumps({"duration_s": dur, "video": "x/IMG_5286.MOV"}),
                                             encoding="utf-8")
    st = summarize_dir(tmp_path, progress=lambda s: None)
    saved = json.loads((tmp_path / STATS_FILE).read_text(encoding="utf-8"))
    assert saved["n_hits"] == st["n_hits"] == 50
    assert saved["kind"] == load_drill_kind("IMG_5286") == "drive"
    assert (tmp_path / REPORT_FILE).read_text(encoding="utf-8").startswith("<!doctype html>")


def test_alternating_drill_uses_mean_as_headline():
    # 打った後は短く（0.5 秒）、レシーブの後は長い（1.5 秒）間が交互：側ごとの中央値が 3 倍違う
    t, rows = 0.0, []
    for j in range(400):
        rows.append((t, "ho"[j % 2]))
        t += 0.5 if j % 2 == 0 else 1.5
    hits = pd.DataFrame(rows, columns=["t", "side"])
    seg = pd.DataFrame([(0, 0.0, rows[-1][0], 400, 200, 200, "", "gap")],
                       columns=["segment", "t_start", "t_end", "n_hits", "n_h", "n_o", "end", "reason"])
    st = summarize(hits, seg, t, kind="smash")
    assert st["tempo"]["alternating"] is True
    html = build_drill_report(st, title="test")
    assert "交互なので平均" in html and "打つ間隔の平均" in html
    # ふつうの練習は中央値のまま
    hits2, seg2, dur2 = _session([0.6])
    assert summarize(hits2, seg2, dur2)["tempo"]["alternating"] is False
