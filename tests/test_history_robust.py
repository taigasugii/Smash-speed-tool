"""記録の推移（history.py）の丈夫さ（ROADMAP M2）：壊れた・途中で止まった・古い版の出力、同じ動画の解析し直し、
日付のない動画が混ざっても止まらず、二重に数えず、飛ばした理由がページに出る。"""

import json
import os

import numpy as np
import pandas as pd

from smash_speed.drill import DETECT_INFO_FILE, STATS_FILE, summarize
from smash_speed.history import (HISTORY_HTML, MIN_RECORDED_YEAR, Skipped, build_history_page, drill_history_rows,
                                 find_drill_sessions, find_sessions, history_rows, main, write_history)
from smash_speed.shots import Rally, Shot, write_rallies, write_shots


def _session(root, name, kmh, recorded_at="2026-10-01T10:00:00", video=None, start=None, end=None, age_s=0):
    """ショットの一覧の出力先 1 つ。``age_s`` 秒だけ前に解析したことにする（新しい方を残すかの確かめ）。"""
    d = root / name
    d.mkdir(parents=True)
    write_shots(d / "shots.csv", [Shot(t_hit_s=float(i), shot_type="smash", speed_kmh=v) for i, v in enumerate(kmh)])
    write_rallies(d / "rallies.csv", [Rally(1, 0.0, 1.0, len(kmh))])
    info = {"video": video or f"C:/videos/{name}.MOV", "start_s": start, "end_s": end}
    if recorded_at:
        info["recorded_at"] = recorded_at
    p = d / "shot_list.json"
    p.write_text(json.dumps(info), encoding="utf-8")
    if age_s:
        t = p.stat().st_mtime - age_s
        os.utime(p, (t, t))
    return d


def _reasons(skipped):
    return {x.where: x.reason for x in skipped}


def test_broken_and_stopped_shot_lists_are_skipped_with_reasons(tmp_path):
    _session(tmp_path, "good_shots", [300.0, 280.0])
    bad = _session(tmp_path, "badjson_shots", [400.0], video="C:/videos/B.MOV")
    (bad / "shot_list.json").write_text('{"video": "C:/videos/B.MOV", "recor', encoding="utf-8")   # 書きかけ
    notdict = _session(tmp_path, "list_shots", [410.0], video="C:/videos/L.MOV")
    (notdict / "shot_list.json").write_text("[1, 2]", encoding="utf-8")
    cut = _session(tmp_path, "cut_shots", [420.0, 430.0], video="C:/videos/C.MOV")
    text = (cut / "shots.csv").read_text(encoding="utf-8-sig")
    (cut / "shots.csv").write_text(text[: text.rindex("\n", 0, len(text) - 1) + 8], encoding="utf-8-sig")  # 行の途中で切れた
    nocsv = _session(tmp_path, "nocsv_shots", [440.0], video="C:/videos/N.MOV")
    (nocsv / "shots.csv").unlink()
    # 途中で止まった解析：検出・ショット・ラリーはあるが shot_list.json がない
    stop = _session(tmp_path, "stop_shots", [450.0], video="C:/videos/S.MOV")
    (stop / "shot_list.json").unlink()
    (stop / "detections.csv").write_text("frame,t,x,y\n", encoding="utf-8")
    # 合成のラリーの正解（shots.csv・rallies.csv だけ）・スマッシュの一括解析（shots.csv だけ）は理由を出さずに入れない
    truth = _session(tmp_path, "synth/manual_rally", [460.0], video="C:/videos/T.MOV")
    (truth / "shot_list.json").unlink()

    skipped = []
    sessions = find_sessions(tmp_path, skipped)
    assert [s.path.name for s in sessions] == ["good_shots"]
    r = _reasons(skipped)
    assert set(r) == {"badjson_shots", "list_shots", "cut_shots", "nocsv_shots", "stop_shots"}
    assert "壊れていて読めません" in r["badjson_shots"] and "形が違います" in r["list_shots"]
    assert "shots.csv" in r["cut_shots"] and "ありません" in r["nocsv_shots"]
    assert "途中で止まった" in r["stop_shots"]
    rows, _, html_path = write_history(tmp_path)
    assert len(rows) == 1 and rows[0]["smash_max_kmh"] == 300.0
    html = html_path.read_text(encoding="utf-8")
    assert "入れなかった記録 5 か所" in html and "<code>stop_shots</code>" in html and "途中で止まった" in html


def test_reanalysed_video_is_counted_once(tmp_path):
    """同じ動画を別の場所で解析し直した・出力をコピーした記録は、いちばん新しい解析だけを数える。"""
    _session(tmp_path, "old/IMG_1_shots", [300.0, 250.0], video="C:/videos/IMG_1.MOV", age_s=3600)
    _session(tmp_path, "IMG_1_shots", [310.0], video="C:/videos/IMG_1.MOV")
    # ダウンロードし直して「 (1)」が付いた同じ動画（撮った日時が同じ）
    _session(tmp_path, "IMG_1 (1)_shots", [500.0], video="D:/dl/IMG_1 (1).MOV", age_s=7200)
    # 同じ日の別の動画は別に数える
    _session(tmp_path, "IMG_2_shots", [280.0], video="C:/videos/IMG_2.MOV", recorded_at="2026-10-01T11:00:00")
    skipped = []
    sessions = find_sessions(tmp_path, skipped)
    assert sorted(s.path.name for s in sessions) == ["IMG_1_shots", "IMG_2_shots"]
    assert all("新しく解析した記録（IMG_1_shots）" in x.reason for x in skipped) and len(skipped) == 2
    row, = history_rows(sessions)
    assert row["n_videos"] == 2 and row["n_shots"] == 2 and row["smash_max_kmh"] == 310.0


def test_separate_parts_of_one_video_are_both_counted(tmp_path):
    """同じ動画の重ならない区間は別々に数え、重なる区間は新しい方だけ。"""
    v = "C:/videos/IMG_3.MOV"
    _session(tmp_path, "a", [300.0], video=v, start=0.0, end=60.0, age_s=30)
    _session(tmp_path, "b", [310.0], video=v, start=60.0, end=120.0, age_s=20)
    _session(tmp_path, "c", [320.0], video=v, start=100.0, end=None)       # b と重なる、いちばん新しい
    skipped = []
    sessions = find_sessions(tmp_path, skipped)
    assert sorted(s.path.name for s in sessions) == ["a", "c"]
    assert _reasons(skipped)["b"].endswith("（c）があるので、数えていません")


def test_videos_without_a_date(tmp_path):
    """撮った日時がない・カメラの時計の仮の値（1904 年など）の動画は、解析した日で並べ、そのことがページに出る。"""
    d = _session(tmp_path, "nodate_shots", [300.0], recorded_at="1904-01-01T00:00:00Z", video="C:/nowhere/N.MOV")
    _session(tmp_path, "zero_shots", [290.0], recorded_at="not a date", video="C:/nowhere/Z.MOV")
    _session(tmp_path, "ok_shots", [280.0], recorded_at="2026-10-01T10:00:00+0900", video="C:/nowhere/O.MOV")
    t = 1767225600  # 2026-01-01 00:00 UTC
    os.utime(d / "shot_list.json", (t, t))
    sessions = {s.path.name: s for s in find_sessions(tmp_path)}
    assert MIN_RECORDED_YEAR > 1970
    assert sessions["nodate_shots"].date_source == "file_mtime"
    assert sessions["nodate_shots"].date.startswith(("2025-12-31", "2026-01-01"))
    assert sessions["zero_shots"].date_source == "file_mtime"
    assert sessions["ok_shots"].date_source == "recorded_at" and sessions["ok_shots"].date == "2026-10-01"
    # 撮った日時のない 2 本は別の動画として数える（同じ動画と見なさない）
    assert len(sessions) == 3
    _, _, html_path = write_history(tmp_path)
    html = html_path.read_text(encoding="utf-8")
    assert "撮った日が分からない動画（N.MOV・Z.MOV）は、解析した日" in html


def test_nan_speed_and_blank_rally_count_do_not_break_numbers(tmp_path):
    d = _session(tmp_path, "nan_shots", [300.0, 280.0])
    text = (d / "shots.csv").read_text(encoding="utf-8-sig").replace("300.0", "nan")
    (d / "shots.csv").write_text(text, encoding="utf-8-sig")
    (d / "rallies.csv").write_text("rally_id,t_start_s,n_shots\n1,0.0,\n2,5.0,4\n", encoding="utf-8")
    row, = history_rows(find_sessions(tmp_path))
    assert row["smash_n"] == 1 and row["smash_max_kmh"] == 280.0 and row["max_kmh"] == 280.0
    assert row["n_rallies"] == 2 and row["rally_mean_shots"] == 4.0


# -----------------------------------------------------------------------------
# 基礎打ち
# -----------------------------------------------------------------------------
def _drill_stats(dt=0.6, n_hits=10, kind="drive"):
    rows, segs, t = [], [], 0.0
    for k in range(6):
        ts = t + dt * np.arange(n_hits)
        rows += [(float(x), "ho"[j % 2]) for j, x in enumerate(ts)]
        segs.append((k, ts[0], ts[-1], n_hits, (n_hits + 1) // 2, n_hits // 2, "", "gap"))
        t = ts[-1] + 6.0
    hits = pd.DataFrame(rows, columns=["t", "side"])
    seg = pd.DataFrame(segs, columns=["segment", "t_start", "t_end", "n_hits", "n_h", "n_o", "end", "reason"])
    return summarize(hits, seg, t, kind)


def _drill(root, name, stats, date="2026-09-03", video=None, age_s=0):
    d = root / name
    d.mkdir(parents=True)
    video = video or f"C:/videos/{name.split('/')[-1]}.MOV"
    if isinstance(stats, dict):
        stats = {**stats, "video": video}
    p = d / STATS_FILE
    p.write_text(stats if isinstance(stats, str) else json.dumps(stats), encoding="utf-8")
    (d / DETECT_INFO_FILE).write_text(json.dumps({"video": video, "recorded_at": f"{date}T10:00:00"}), encoding="utf-8")
    if age_s:
        t = p.stat().st_mtime - age_s
        os.utime(p, (t, t))
    return d


def test_broken_old_and_stopped_drills_are_skipped_with_reasons(tmp_path):
    _drill(tmp_path, "drills/IMG_A", _drill_stats())
    _drill(tmp_path, "drills/IMG_B", '{"kind": "drive", "tem')                     # 書きかけ
    _drill(tmp_path, "drills/IMG_C", "[]")
    _drill(tmp_path, "drills/IMG_D", {"kind": "drive", "duration_s": 300.0})       # テンポも打球の数もない
    stop = tmp_path / "drills" / "IMG_E"                                         # 検出だけで止まった
    stop.mkdir(parents=True)
    (stop / DETECT_INFO_FILE).write_text(json.dumps({"video": "C:/videos/IMG_E.MOV"}), encoding="utf-8")
    # 検出の記録だけ壊れている：まとめは使い、日付はファイルの日時
    f = _drill(tmp_path, "drills/IMG_F", _drill_stats(0.5))
    (f / DETECT_INFO_FILE).write_text("{", encoding="utf-8")

    skipped = []
    sessions = find_drill_sessions(tmp_path, skipped)
    assert sorted(s.path.name for s in sessions) == ["IMG_A", "IMG_F"]
    assert {s.path.name: s.date_source for s in sessions}["IMG_F"] in ("file_mtime", "video_mtime")
    r = _reasons(skipped)
    assert set(r) == {"drills/IMG_B", "drills/IMG_C", "drills/IMG_D", "drills/IMG_E"}
    assert "壊れていて読めません" in r["drills/IMG_B"] and "古い版" in r["drills/IMG_C"] and "古い版" in r["drills/IMG_D"]
    assert "まとめがまだありません" in r["drills/IMG_E"]
    _, _, html_path = write_history(tmp_path)
    html = html_path.read_text(encoding="utf-8")
    assert "基礎打ち 2 回" in html and "入れなかった記録 4 か所" in html


def test_odd_values_in_old_drill_stats(tmp_path):
    """前の版・手で直した出力の、文字列・null・NaN の値でも止まらない。"""
    st = _drill_stats()
    st["duration_s"], st["n_hits"], st["kind"] = "300", None, None
    st["tempo"] = {"median_s": "0.6", "cv": float("nan")}
    st["streak_hits"] = "10"
    _drill(tmp_path, "drills/IMG_O", st)
    row, = drill_history_rows(find_drill_sessions(tmp_path))
    assert row["tempo_s"] == 0.6 and row["minutes"] == 5.0 and row["n_hits"] is None
    assert row["tempo_cv"] is None and row["streak_median"] is None and row["kind"] == ""
    write_history(tmp_path)
    assert "基礎打ち 1 回" in (tmp_path / HISTORY_HTML).read_text(encoding="utf-8")


def test_reanalysed_drill_is_counted_once(tmp_path):
    _drill(tmp_path, "drills/IMG_7", _drill_stats(0.6), age_s=600)
    _drill(tmp_path, "drills_copy/IMG_7", _drill_stats(0.55))
    _drill(tmp_path, "drills/IMG_8", _drill_stats(0.5), date="2026-09-03")
    skipped = []
    rows = drill_history_rows(find_drill_sessions(tmp_path, skipped))
    assert sorted(r["tempo_s"] for r in rows) == [0.5, 0.55]
    assert _reasons(skipped) == {"drills/IMG_7": "同じ動画（IMG_7.MOV）を新しく解析した記録（drills_copy/IMG_7）があるので、"
                                                 "数えていません"}


def test_skipped_list_is_capped_and_cli_prints_reasons(tmp_path, capsys):
    html = build_history_page([], skipped=[Skipped(f"x{i}", "理由") for i in range(35)])
    assert html.count("<li><code>") == 30 and "ほか 5 か所" in html
    _session(tmp_path, "good_shots", [300.0])
    bad = _session(tmp_path, "bad_shots", [300.0], video="C:/videos/B.MOV")
    (bad / "shot_list.json").write_text("{", encoding="utf-8")
    main([str(tmp_path)])
    out = capsys.readouterr().out
    assert "1 日分" in out and "入れなかった記録 1 か所" in out and "bad_shots：記録のファイル" in out
