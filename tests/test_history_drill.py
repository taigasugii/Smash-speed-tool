"""基礎打ちの記録の推移（練習の種類ごと・月ごと。history.py の G7）のテスト。"""

import csv
import json

import numpy as np
import pandas as pd
import pytest

from smash_speed.drill import DETECT_INFO_FILE, STATS_FILE, summarize
from smash_speed.history import (DRILL_HISTORY_CSV, DRILL_MONTHLY_CSV, HISTORY_HTML, drill_chart, drill_history_rows,
                                 drill_monthly_rows, find_drill_sessions, find_sessions, write_history)

# 3 か月 × 4 回（ドライブ 2 回・スマッシュ 2 回）。テンポは月ごとに速くなり、続いた本数は増える
MONTHS = ("2026-09", "2026-10", "2026-11")
TEMPO = {"drive": (0.60, 0.56, 0.52), "smash": (0.90, 0.86, 0.80)}
STREAK = {"drive": (8, 10, 12), "smash": (6, 7, 9)}


def _stats(dt: float, n_hits: int, n_streaks: int = 10, pause: float = 6.0, kind: str = "drive") -> dict:
    rows, segs, t = [], [], 0.0
    for k in range(n_streaks):
        ts = t + dt * np.arange(n_hits)
        rows += [(float(x), "ho"[j % 2]) for j, x in enumerate(ts)]
        segs.append((k, ts[0], ts[-1], n_hits, (n_hits + 1) // 2, n_hits // 2, "", "gap"))
        t = ts[-1] + pause
    hits = pd.DataFrame(rows, columns=["t", "side"])
    seg = pd.DataFrame(segs, columns=["segment", "t_start", "t_end", "n_hits", "n_h", "n_o", "end", "reason"])
    return summarize(hits, seg, t, kind)


def _write(root, name, date, st):
    d = root / "drills" / name
    d.mkdir(parents=True)
    st = {**st, "video": f"C:/videos/{name}.MOV"}
    (d / STATS_FILE).write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
    (d / DETECT_INFO_FILE).write_text(json.dumps({"video": st["video"], "recorded_at": f"{date}T10:00:00"}),
                                      encoding="utf-8")


@pytest.fixture()
def three_months(tmp_path):
    expect = []
    for m, month in enumerate(MONTHS):
        for j, kind in enumerate(("drive", "smash", "drive", "smash")):
            day = f"{month}-{3 + 7 * j:02d}"
            st = _stats(TEMPO[kind][m], STREAK[kind][m], kind=kind)
            _write(tmp_path, f"IMG_{m}{j}", day, st)
            expect.append((day, kind, st))
    return tmp_path, expect


def test_sessions_rows_and_dates(three_months):
    root, expect = three_months
    rows = drill_history_rows(find_drill_sessions(root))
    assert len(rows) == 12 and [r["date"] for r in rows] == [e[0] for e in expect]
    assert [r["kind"] for r in rows] == [e[1] for e in expect]
    assert rows[0]["tempo_s"] == pytest.approx(0.60) and rows[0]["streak_median"] == 8
    assert rows[-1]["tempo_s"] == pytest.approx(0.80) and rows[-1]["streak_median"] == 9
    assert find_sessions(root) == []      # ショットの一覧（C4）には入らない


def test_monthly_table_numbers(three_months):
    root, expect = three_months
    rows = drill_history_rows(find_drill_sessions(root))
    m = {(r["month"], r["kind"]): r for r in drill_monthly_rows(rows)}
    assert len(m) == 9   # 3 か月 × （すべて・ドライブ・スマッシュ）
    for i, month in enumerate(MONTHS):
        a = m[(month, "all")]
        st = [e[2] for e in expect if e[0].startswith(month)]
        assert a["n_sessions"] == 4 and a["n_hits"] == sum(s["n_hits"] for s in st)
        assert a["minutes"] == pytest.approx(sum(round(s["duration_s"] / 60, 1) for s in st), abs=0.15)
        for kind in ("drive", "smash"):
            k = m[(month, kind)]
            assert k["n_sessions"] == 2
            assert k["tempo_s"] == pytest.approx(TEMPO[kind][i], abs=1e-3)
            assert k["streak_median"] == STREAK[kind][i]
            if i == 0:
                assert k["d_tempo_s"] is None and k["prev_month"] is None
            else:
                assert k["prev_month"] == MONTHS[i - 1]
                assert k["d_tempo_s"] == pytest.approx(TEMPO[kind][i] - TEMPO[kind][i - 1], abs=1e-3)
                assert k["d_streak_median"] == pytest.approx(STREAK[kind][i] - STREAK[kind][i - 1])
                assert k["d_n_sessions"] == 0
    assert m[("2026-11", "all")]["tempo_s"] == pytest.approx((0.52 + 0.80) / 2, abs=1e-3)


def test_write_history_adds_drill_tables_and_page(three_months):
    root, _ = three_months
    rows, csv_path, html_path = write_history(root)
    assert rows == []                       # ショットの一覧の日ごとの記録は空のまま
    with (root / DRILL_MONTHLY_CSV).open(encoding="utf-8-sig") as f:
        monthly = list(csv.DictReader(f))
    assert len(monthly) == 9 and monthly[0]["month"] == "2026-09" and monthly[0]["kind"] == "all"
    with (root / DRILL_HISTORY_CSV).open(encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == 12
    html = html_path.read_text(encoding="utf-8")
    assert html_path.name == HISTORY_HTML and "基礎打ち 12 回" in html
    assert "<h2>基礎打ち：月ごとのまとめ</h2>" in html
    assert "<h2>基礎打ちの推移：ドライブ</h2>" in html and "<h2>基礎打ちの推移：スマッシュ</h2>" in html
    # 種類ごとに 3 つの図（テンポ・続いた本数・ばらつき）× 広い画面とスマホ。ばらつきは 0 なので平らな線
    assert html.count('class="chart"') == 2 * 3 * 2
    assert "（-0.04 秒）" in html and "（+2.0 本）" in html     # ドライブの 11 月：前の月との差
    assert "<h2>日ごとの数字</h2>" not in html                # ショットの一覧がないときは日ごとの表を出さない


def test_drill_chart_needs_two_points():
    rows = [{"date": "2026-09-03", "tempo_s": 0.6}, {"date": "2026-09-10", "tempo_s": None}]
    assert drill_chart(rows, "tempo_s", "テンポ") == ""
    rows.append({"date": "2026-09-17", "tempo_s": 0.5})
    svg = drill_chart(rows, "tempo_s", "テンポ")
    assert svg.count("<circle") == 2 and svg.count("<path") == 1


def test_no_drills_keeps_shot_history_page(tmp_path):
    rows, _, html_path = write_history(tmp_path)
    html = html_path.read_text(encoding="utf-8")
    assert rows == [] and "<h2>日ごとの数字</h2>" in html and "基礎打ち" not in html
    assert not (tmp_path / DRILL_MONTHLY_CSV).exists()


def test_gui_history_counts_drills(three_months, tmp_path, monkeypatch):
    """GUI の「記録の推移」：基礎打ちだけでも数を返し、ページに練習の月ごとのまとめが出る。"""
    from smash_speed.webapp import server

    root, _ = three_months
    monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(server, "S", server.Session())
    server.S.state = {"out_root": str(root)}
    client = server.app.test_client()
    h = client.post("/api/history").get_json()
    assert h["ok"] and h["n_days"] == 0 and h["n_drills"] == 12 and h["n_drill_months"] == 3
    page = client.get("/report/history").get_data(as_text=True)
    assert "基礎打ち：月ごとのまとめ" in page
