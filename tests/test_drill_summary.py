"""基礎打ちのまとめと時間の中の変化（drill.py の G5）とレポートのテスト。"""

import json

import numpy as np
import pandas as pd

from smash_speed import drill
from smash_speed.drill import (DETECT_INFO_FILE, HITS_FILE, HITS_VERSION, SEGMENTS_FILE, STATS_FILE, load_drill_kind, summarize,
                               summarize_dir)
from smash_speed.rally_report import REPORT_FILE, build_drill_report, trend_svg
from smash_speed.shot_list import DETECTIONS_FILE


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


def test_trend_time_is_counted_from_the_start_of_the_video():
    # 100 秒たってから打ち始めた 5 分の動画。始めの 2 分に入るのは 20 秒分だけで、打球は動画の終わりまである
    t = 100.0 + np.arange(200)
    hits = pd.DataFrame({"t": t, "side": ["h", "o"] * 100})
    seg = pd.DataFrame([(0, t[0], t[-1], 200, 100, 100, "", "")],
                       columns=["segment", "t_start", "t_end", "n_hits", "n_h", "n_o", "end", "reason"])
    trend = summarize(hits, seg, 300.0)["trend"]
    assert [b["t_start"] for b in trend] == [0.0, 120.0, 240.0]
    assert [b["n_hits"] for b in trend] == [20, 120, 60]
    # 途中から（1000 秒から）解析したときは、解析した所の始まりから数える
    late = summarize(hits.assign(t=hits.t + 1000), seg.assign(t_start=seg.t_start + 1000, t_end=seg.t_end + 1000), 300.0,
                     start_s=1000.0)["trend"]
    assert [b["n_hits"] for b in late] == [20, 120, 60]
    # 始まりを書いていない前の結果でも、打球がグラフの外へ落ちない
    old = summarize(hits.assign(t=hits.t + 1000), seg.assign(t_start=seg.t_start + 1000, t_end=seg.t_end + 1000), 300.0)["trend"]
    assert sum(b["n_hits"] for b in old) == 200


def test_trend_streak_length_counts_missed_hits_like_the_summary():
    # 12 本続いた打ち合いのうち 3 本を見落とした動画。まとめの本数（見落としを足した 12 本）と、2 分ごとの本数がそろう
    rows, segs = [], []
    for k in range(40):
        t = k * 15 + np.arange(12.0)
        rows += [(t[j], "ho"[j % 2]) for j in range(12) if j not in (3, 7, 10)]
        segs.append((k, t[0], t[-1], 9, 5, 4, "", ""))
    seg = pd.DataFrame(segs, columns=["segment", "t_start", "t_end", "n_hits", "n_h", "n_o", "end", "reason"])
    st = summarize(pd.DataFrame(rows, columns=["t", "side"]), seg, 600.0)
    assert st["streak_hits"]["median"] == 12
    assert [b["streak_hits_median"] for b in st["trend"]] == [12.0] * 5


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


def _alternating_dir(tmp_path):
    """打った後 0.5 秒・レシーブの後 1.5 秒の交互の練習（中央値と平均が違う）を書いた出力先。"""
    t, rows = 0.0, []
    for j in range(400):
        rows.append((t, "ho"[j % 2]))
        t += 0.5 if j % 2 == 0 else 1.5
    pd.DataFrame(rows, columns=["t", "side"]).to_csv(tmp_path / HITS_FILE, index=False)
    pd.DataFrame([(0, 0.0, rows[-1][0], 400, 200, 200, "", "gap")],
                 columns=["segment", "t_start", "t_end", "n_hits", "n_h", "n_o", "end", "reason"]
                 ).to_csv(tmp_path / SEGMENTS_FILE, index=False)
    (tmp_path / DETECT_INFO_FILE).write_text(json.dumps({"duration_s": t, "video": "x/IMG_5288.MOV",
                                                         "hits_version": HITS_VERSION}), encoding="utf-8")


def test_progress_and_cli_tempo_match_the_report_for_an_alternating_drill(tmp_path, monkeypatch, capsys):
    """S42：交互の練習で、進行の表示・CLI の最後の行・レポート・画面のテンポが同じ数字（平均）になる。"""
    import re

    from smash_speed import drill

    _alternating_dir(tmp_path)
    msgs: list[str] = []
    st = summarize_dir(tmp_path, kind="smash", progress=msgs.append)
    t = st["tempo"]
    assert t["alternating"] is True and abs(t["mean_s"] - t["median_s"]) > 0.1
    headline = f"{t['mean_s']:.2f}"
    report = (tmp_path / REPORT_FILE).read_text(encoding="utf-8")
    tile = re.search(r'打つ間隔（テンポ）</div><div class="v">([0-9.]+) 秒', report)
    assert tile and tile.group(1) == headline
    assert re.search(r"テンポ ([0-9.]+) 秒", msgs[-1]).group(1) == headline and "（平均）" in msgs[-1]
    # CLI の最後の行（検出は済み、打った側だけを出し直す形で動かす）
    (tmp_path / drill.DRILL_PEOPLE_FILE).write_text("t\n", encoding="utf-8")
    monkeypatch.setattr(drill, "sides_for_dir", lambda out: {"n_sided": 400, "n_hits": 400, "by_side": {"h": 200, "o": 200}})
    monkeypatch.setattr(drill, "segments_for_dir", lambda out: pd.read_csv(out / SEGMENTS_FILE))
    drill.main(["x/IMG_5288.MOV", "--out", str(tmp_path), "--sides-only", "--kind", "smash"])
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith("練習のまとめ：") and re.search(r"テンポ ([0-9.]+) 秒", last).group(1) == headline
    # ふつうの練習は中央値で、レポートの数字と同じ
    hits, seg, _ = _session([0.6])
    plain = summarize(hits, seg, 100.0)["tempo"]
    assert drill.tempo_headline(plain) == "テンポ 0.60 秒"
    assert drill.tempo_headline({"median_s": None, "mean_s": None, "alternating": False}) == "テンポ — 秒"


def _with_singles(n: int):
    """12 回の打ち合い（10 本ずつ）の前に、1 本だけの打球を ``n`` 回（10 秒おき）。"""
    hits, seg, dur = _session([0.6])
    shift = 10.0 * n
    t = 1.0 + 10.0 * np.arange(n)
    one = seg.iloc[[0] * n].assign(t_start=t, t_end=t, n_hits=1, n_h=1, n_o=0)
    hits = pd.concat([pd.DataFrame({"t": t, "side": "h"}), hits.assign(t=hits.t + shift)], ignore_index=True)
    seg = pd.concat([one, seg.assign(t_start=seg.t_start + shift, t_end=seg.t_end + shift)], ignore_index=True)
    return hits, seg, dur + shift


def test_single_hits_are_not_counted_as_streaks():
    hits, seg, dur = _with_singles(10)
    st = summarize(hits, seg, dur)
    assert st["n_single"] == 10 and st["n_streaks"] == 12 and st["n_hits"] == 130
    assert st["streak_hits"]["median"] == 10 and st["streak_hits"]["share_10_plus"] == 1.0
    assert len(st["streaks"]) == 12 and sum(v["n"] for v in st["ends"].values()) == 12
    c = st["change"]["streak_hits"]
    assert c is None or not c["changed"]                       # 始めの 1 本だけの打球を「短かった」と数えない
    plain = summarize(*_session([0.6]))
    assert st["tempo"] == plain["tempo"] and st["active_s"] == plain["active_s"] and plain["n_single"] == 0


def test_only_single_hits():
    hits, seg, dur = _with_singles(3)
    st = summarize(hits[:3], seg[:3], 30.0)
    assert st["n_streaks"] == 0 and st["n_single"] == 3 and st["streak_hits"]["median"] is None and st["streaks"] == []


def test_summarize_dir_brings_an_older_output_up_to_date(tmp_path, monkeypatch):
    # 種類を変えるなどでまとめだけ書き直しても、区切り・数え方と版がずれない。検出がなければ版は変えない
    monkeypatch.setattr(drill, "SEGMENTS_ONLY_SINCE", 2)         # 版 2 と、打球の見つけ方は同じとする
    hits, seg, dur = _session([0.6], n_streaks=2)
    path = tmp_path / DETECT_INFO_FILE
    hits.to_csv(tmp_path / HITS_FILE, index=False)
    seg.to_csv(tmp_path / SEGMENTS_FILE, index=False)
    path.write_text(json.dumps({"duration_s": dur, "frame_size": [1920, 1080], "hits_version": 2}), encoding="utf-8")
    summarize_dir(tmp_path, progress=lambda s: None)
    assert json.loads(path.read_text(encoding="utf-8"))["hits_version"] == 2
    t = np.arange(int(dur * 30)) / 30
    pd.DataFrame({"frame": np.arange(len(t)), "timestamp": t, "x_px": 900 + 300 * np.sin(np.pi * t), "y_px": 500.0, "visible": 1,
                  "confidence": 1.0, "track_id": 0}).to_csv(tmp_path / DETECTIONS_FILE, index=False)
    summarize_dir(tmp_path, progress=lambda s: None)
    assert json.loads(path.read_text(encoding="utf-8"))["hits_version"] == HITS_VERSION
