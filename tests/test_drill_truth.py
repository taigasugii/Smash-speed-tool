"""練習の動画の打球の正解との比べ方と、見つけすぎの後始末（G2b）のテスト。"""

import numpy as np
import pandas as pd
import pytest

from smash_speed.drill import (IGNORE_NOTE, clean_drill_hits, hits_table, load_drill_truth, print_scores,
                               score_drill_hits)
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


def test_truth_files_are_consistent():
    truth = load_drill_truth()
    assert {"IMG_5286", "IMG_5288"} <= set(truth)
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
