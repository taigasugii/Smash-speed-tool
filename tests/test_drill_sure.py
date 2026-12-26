"""基礎打ちの続いた本数を目安とみる動画の見分け方（drill_sure.py）と、その出し方のテスト。"""

import json

import numpy as np
import pandas as pd
import pytest

from smash_speed import drill, drill_sure


def _tables(hidden: int, n: int = 20):
    """0.8 秒ごとに ``n`` 本の打ち合い 1 回と、離れた 1 本。はじめの ``hidden`` 本は音だけ。"""
    t = np.r_[1.0 + 0.8 * np.arange(n), 1.0 + 0.8 * n + 20]
    hits = pd.DataFrame({"t": t, "side": ["ho"[k % 2] for k in range(n + 1)],
                         "method": ["audio"] * hidden + ["audio+track"] * (n - hidden) + ["audio"]})
    seg = pd.DataFrame({"segment": [0, 1], "t_start": [t[0], t[-1]], "t_end": [t[n - 1], t[-1]], "n_hits": [n, 1],
                        "n_h": [n // 2, 1], "n_o": [n // 2, 0], "end": ["", ""]})
    return hits, seg


def _write(d, hidden, at="2026-11-10", kind="drive", n=20):
    d.mkdir(parents=True)
    hits, seg = _tables(hidden, n)
    hits.to_csv(d / drill.HITS_FILE, index=False)
    seg.to_csv(d / drill.SEGMENTS_FILE, index=False)
    (d / drill.DETECT_INFO_FILE).write_text(json.dumps(
        {"video": f"{d.name}.mp4", "duration_s": 60.0, "recorded_at": f"{at}T10:00:00+0900", "hits_version": drill.HITS_VERSION,
         "detector": "baseline", "frame_size": [640, 360]}), encoding="utf-8")
    drill.summarize_dir(d, kind=kind, progress=lambda m: None)
    return d


def test_share_counts_only_hits_inside_streaks():
    assert drill_sure.hidden_share(*_tables(5)) == 0.25            # 打ち合いの外の 1 本（音だけ）は数えない
    assert drill_sure.hidden_share(*_tables(5, n=8)) is None       # 打球が少ない
    hits, seg = _tables(5)
    assert drill_sure.hidden_share(hits.drop(columns="method"), seg) is None
    assert drill_sure.hidden_share(hits, seg.iloc[:0]) is None


@pytest.mark.parametrize("hidden, rough", [(5, False), (10, True)])
def test_report_says_rough_only_when_hits_are_hidden(tmp_path, hidden, rough):
    d = _write(tmp_path / "a", hidden)
    stats = json.loads((d / drill.STATS_FILE).read_text(encoding="utf-8"))
    marked = drill_sure.mark({**stats, "trend_words": ["続いた本数が、増えた", "打つ間隔が、短くなった"]}, d)
    assert bool(marked.get("rough_share")) == rough
    assert marked["n_streaks"] == stats["n_streaks"] and marked["streak_hits"] == stats["streak_hits"]      # 数は変えない
    assert (len(marked["trend_words"]) == 1) == rough
    for f in ("report.html", "drill_summary.html"):
        assert ("（目安）" in (d / f).read_text(encoding="utf-8")) == rough, f
    assert ("カメラを離すか向きを変えて" in (d / "report.html").read_text(encoding="utf-8")) == rough
    assert "rough_share" not in stats                              # 結果のファイルには書かない


def test_history_does_not_judge_rough_streaks(tmp_path):
    """目安の回は、月の平均に入れず、前の月との差も出さない。図では線でつながない。"""
    from smash_speed.history import drill_history_rows, drill_monthly_rows, drill_section, find_drill_sessions

    _write(tmp_path / "a", 0, "2026-09-10")
    _write(tmp_path / "b", 0, "2026-10-10", n=12)
    _write(tmp_path / "c", 20, "2026-10-20", n=30)
    _write(tmp_path / "d", 15, "2026-11-10")
    rows = drill_history_rows(find_drill_sessions(tmp_path))
    assert [r["rough"] for r in rows] == [False, False, True, True]
    m = {x["month"]: x for x in drill_monthly_rows(rows) if x["kind"] == "drive"}
    assert m["2026-10"]["streak_median"] == 12 and m["2026-10"]["d_streak_median"] == -8
    assert m["2026-11"]["streak_rough"] and m["2026-11"]["d_streak_median"] is None
    assert m["2026-11"]["d_tempo_s"] is not None
    html = drill_section(rows, drill_monthly_rows(rows))
    assert "2 回は、打つ所が画面に写っていない" in html and html.count('class="pt p1r"') == 4       # 広い・せまい画面の図に 2 つずつ


def test_previous_practice_is_not_compared_by_rough_streaks(tmp_path):
    from smash_speed.session_compare import compare_streaks, compare_with_previous

    a, b = _write(tmp_path / "a", 0, "2026-09-10"), _write(tmp_path / "b", 20, "2026-10-10")
    for d, n in ((a, 5), (b, 20)):                                # 比べるのに足りる数の打ち合い
        p = d / drill.STATS_FILE
        s = json.loads(p.read_text(encoding="utf-8"))
        s["streaks"] = [{"t": 10.0 * k, "n": n + k % 3, "tempo": 0.8 + 0.01 * (k % 3)} for k in range(12)]
        p.write_text(json.dumps(s), encoding="utf-8")
    streaks = [json.loads((d / drill.STATS_FILE).read_text(encoding="utf-8"))["streaks"] for d in (a, b)]
    assert compare_streaks(*streaks)["n"]["changed"]              # 目安でなければ「増えた」と言うところ
    r = compare_with_previous(b)
    assert r["n"] is None and drill_sure.NOT_COMPARED in r["words"] and not any("増えた" in w for w in r["words"])
