"""練習の動画の打球の正解との比べ方と、見つけすぎの後始末（G2b）、打球のチェック（G2c）のテスト。"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from smash_speed.drill import (IGNORE_NOTE, OFFSCREEN_NOTE, clean_drill_hits, hits_table, load_drill_truth,
                               print_scores, score_drill_hits)
from smash_speed.hits import Hit


def _truth(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["t_s", "side", "note"])


def test_score_counts_matches_misses_and_extras():
    truth = _truth([(10.0, "h", None), (11.0, "o", "ネット"), (12.0, "h", None), (30.0, "o", None)])
    hits = [Hit(10.02, "h"), Hit(11.1, "h"), Hit(11.2), Hit(14.0), Hit(30.0)]   # 30 秒は区間の外
    r = score_drill_hits(hits, truth, [[9.0, 20.0]])
    assert (r["n_true"], r["n_found"], r["tp"]) == (3, 4, 2)
    assert r["missed"] == [12.0] and r["extra"] == [11.2, 14.0]
    assert (r["side_n"], r["side_correct"]) == (2, 1)
    assert r["dt_median_s"] == pytest.approx(0.06) and r["recall"] == pytest.approx(2 / 3)


def test_score_ignores_touches_between_rallies():
    truth = _truth([(10.0, "o", f"{IGNORE_NOTE}（すくい上げる）"), (11.0, "o", None)])
    # つなぎは、見つけても見つけなくても数えない
    found = score_drill_hits([Hit(10.05), Hit(11.0)], truth, [[9.0, 20.0]])
    none = score_drill_hits([Hit(11.0)], truth, [[9.0, 20.0]])
    assert (found["n_true"], found["n_found"], found["tp"], found["ignored"]) == (1, 1, 1, 1)
    assert (none["n_true"], none["n_found"], none["tp"], none["ignored"]) == (1, 1, 1, 0)


def test_score_at_window_edge_counts_only_matches_outside():
    truth = _truth([(10.0, "h", None)])
    # 区間のすぐ外の打球は、正解と組めれば数え、組めなければ見つけすぎにしない
    r = score_drill_hits([Hit(9.9), Hit(20.1)], truth, [[10.0, 20.0]])
    assert (r["n_found"], r["tp"], r["extra"]) == (1, 1, [])


def test_score_counts_offscreen_hits_separately():
    truth = _truth([(10.0, "o", None), (11.0, "h", f"{OFFSCREEN_NOTE}・球出し"), (12.0, "o", None),
                    (13.0, "h", OFFSCREEN_NOTE)])
    r = score_drill_hits([Hit(10.0), Hit(11.0), Hit(15.0)], truth, [[9.0, 20.0]])
    # 再現率は画面に写る打球だけ。画面の外の打球を見つけたものは、適合率では正しい打球
    assert (r["n_true"], r["tp"], r["off_true"], r["off_tp"], r["n_found"]) == (2, 1, 2, 1, 3)
    assert r["recall"] == pytest.approx(0.5) and r["precision"] == pytest.approx(2 / 3)
    assert r["missed"] == [12.0] and r["extra"] == [15.0]


def test_drill_hits_check_compares_with_baseline_and_skips(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "agent" / "checks" / "check_drill_hits.py"
    spec = importlib.util.spec_from_file_location("check_drill_hits", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "BASELINE", tmp_path / "baseline.json")
    ctx = {"root": tmp_path, "config": {}}
    assert mod.run(ctx)["skipped"]                         # 保存した検出がない
    d = tmp_path / "outputs" / "drills" / "IMG_5286"
    d.mkdir(parents=True)
    for name in ("detections.csv", "onsets.csv"):
        (d / name).write_text("a,1", encoding="utf-8")
    counts = {"n_true": 100, "n_found": 125, "tp": 98, "off_true": 0, "off_tp": 0}
    monkeypatch.setattr(mod, "analyze_video", lambda *a: dict(counts))
    assert mod.run(ctx, make_baseline=True)["ok"] and mod.run(ctx)["ok"]
    assert "音色を使わずに測った：IMG_5286" in mod.run(ctx)["summary"]
    (d / "audio.wav").write_bytes(b"")
    assert "音色" not in mod.run(ctx)["summary"]
    counts.update(tp=96)                                   # 0.02 下がっても通る
    assert mod.run(ctx)["ok"]
    counts.update(tp=90)
    assert not mod.run(ctx)["ok"]
    (d / "onsets.csv").write_text("a,2", encoding="utf-8")   # 検出が変わったら比べない
    assert mod.run(ctx)["skipped"]


def test_drill_sides_check_compares_with_baseline_and_skips(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "agent" / "checks" / "check_drill_sides.py"
    spec = importlib.util.spec_from_file_location("check_drill_sides", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "BASELINE", tmp_path / "baseline.json")
    ctx = {"root": tmp_path, "config": {}}
    d = tmp_path / "outputs" / "drills" / "IMG_5286"
    d.mkdir(parents=True)
    for name in ("detections.csv", "onsets.csv"):
        (d / name).write_text("a,1", encoding="utf-8")
    assert mod.run(ctx)["skipped"]                         # 人の枠がない
    (d / "people.csv").write_text("a,1", encoding="utf-8")
    counts = {"n_true": 100, "side_n": 98, "side_correct": 95}
    monkeypatch.setattr(mod, "analyze_video", lambda *a: dict(counts))
    assert mod.run(ctx, make_baseline=True)["ok"] and mod.run(ctx)["ok"]
    assert "音色を使わずに測った：IMG_5286" in mod.run(ctx)["summary"]
    (d / "audio.wav").write_bytes(b"")
    assert "音色" not in mod.run(ctx)["summary"]
    counts.update(side_correct=93)                         # 少し下がっても通る
    assert mod.run(ctx)["ok"]
    counts.update(side_correct=88)
    assert not mod.run(ctx)["ok"]
    counts.update(side_n=80, side_correct=80)              # 側が付く打球が減るのも失敗
    assert not mod.run(ctx)["ok"]
    (d / "people.csv").write_text("a,2", encoding="utf-8")   # 人の枠が変わったら比べない
    assert mod.run(ctx)["skipped"]


def test_clean_drops_near_duplicates_and_weak_moved_hits():
    hits = [Hit(1.00, method="track_gap", score=1.9),
            Hit(1.08, method="audio+track", score=2.5, audio_strength=40.0),
            Hit(2.00, method="track", score=1.1, audio_strength=15.0),     # 音と時刻が合わなかった弱い変化
            Hit(3.00, method="track", score=1.7, audio_strength=15.0),     # 同じでも変化が大きい
            Hit(4.00, method="track", score=3.2),                          # 音のない軌道の変化はそのまま
            Hit(5.00, method="audio", audio_strength=30.0),
            Hit(5.10, method="audio", audio_strength=90.0),
            Hit(6.00, method="audio+track", score=3.0, audio_strength=40.0),
            Hit(6.44, method="audio+track", score=3.0, audio_strength=40.0)]  # 打ち合いの速い 2 本は残す
    assert [h.t for h in clean_drill_hits(hits)] == [1.08, 3.0, 4.0, 5.1, 6.0, 6.44]
    assert clean_drill_hits([]) == []
    # 音と時刻が合わない弱い変化でも、打球音が中央値の 2 倍以上なら残す（強い音の球出し。G2d）
    loud = hits + [Hit(7.00, method="track", score=1.1, audio_strength=120.0)]
    assert 7.0 in [h.t for h in clean_drill_hits(loud)]
    assert 7.0 not in [h.t for h in clean_drill_hits(loud, loud_moved=0.0)]


def test_truth_files_are_consistent():
    truth = load_drill_truth()
    assert {"IMG_5286", "IMG_5287", "IMG_5288", "IMG_5289"} <= set(truth)
    for name, (tab, windows) in truth.items():
        t = tab.t_s.to_numpy(float)
        assert np.all(np.diff(t) > 0.25), name
        assert set(tab.side) <= {"h", "o"}, name
        assert all(any(a <= x <= b for a, b in windows) for x in t), name
        main = tab[~tab.note.fillna("").str.startswith(IGNORE_NOTE)]
        assert main.rally.notna().all() and main.rally.is_monotonic_increasing, name
        for _, g in main.groupby("rally"):     # 打ち合いの中は交互に打つ
            assert all(a != b for a, b in zip(g.side[:-1], g.side[1:])), name


def test_print_scores_reads_hits_files(tmp_path, capsys):
    tab, _ = load_drill_truth()["IMG_5286"]
    (tmp_path / "IMG_5286").mkdir()
    hits_table([Hit(float(t)) for t in tab.t_s]).to_csv(tmp_path / "IMG_5286" / "hits.csv", index=False)
    print_scores(tmp_path)
    out = capsys.readouterr().out
    assert "合計：再現率 1.000" in out and "適合率 1.000" in out and "飛ばしました" in out


def test_break_check_matches_blind_labels_and_is_well_formed():
    d = Path(__file__).resolve().parents[1] / "agent" / "truth"
    blind = pd.read_csv(d / "drill_breaks_blind.csv").set_index("番号")
    check = pd.read_csv(d / "drill_breaks_check.csv")
    assert sorted(check.blind_no) == list(blind.index) == list(range(66))
    assert check.groupby("group").size().to_dict() == {"short_missed": 20, "short_found": 20, "long": 6, "in_rally": 20}
    # 固定した印を、前の印と並べるときに書きかえていない
    names = {"break": "とぎれた", "rally": "続いている"}
    assert list(check.again.map(names)) == list(blind.判定.loc[check.blind_no])
    assert list(check.certainty.map({"sure": "確か", "likely": "たぶん"})) == list(blind.確かさ.loc[check.blind_no])
    assert ((check.group == "in_rally") == (check.label == "rally")).all()
    gap = check.t_next - check.t_prev
    assert (gap[check.group.str.startswith("short")] < 3).all() and (gap[check.group == "long"] >= 3).all()
    # README に書いた食いちがいは 1 か所
    assert list(check.t_prev[check.label != check.again]) == [683.72]
