"""基礎打ちの続いた打ち合いの区切り（drill.py の G4）のテスト。"""

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from smash_speed.config import load_config
from smash_speed import drill
from smash_speed.drill import (DETECT_INFO_FILE, HITS_VERSION, END_IN_VIEW, END_OUT_OF_VIEW, HITS_FILE, SEGMENT_COLUMNS,
                               SEGMENTS_FILE, SegmentOptions, clip_streaks, drop_floor_bounces, hits_table,
                               match_breaks, match_segments, score_drill_segments, segments_for_dir, split_streaks,
                               synthetic_segments_benchmark, truth_streaks)
from smash_speed.hits import Hit
from smash_speed.shot_list import DETECTIONS_FILE
from smash_speed.synth_drill import DrillOptions

CFG = load_config()
W, H, FPS = 1920, 1080, 30.0


def _det(t_end: float, visible: list[tuple[float, float]]) -> pd.DataFrame:
    """``visible`` の区間だけシャトルが見える検出（画面の中ほどを回る点）。"""
    t = np.arange(int(t_end * FPS)) / FPS
    vis = np.zeros(len(t), bool)
    for a, b in visible:
        vis |= (t >= a) & (t <= b)
    x = np.where(vis, 900.0 - 100 * np.cos(t), np.nan)
    y = np.where(vis, 800.0 - 100 * np.sin(t), np.nan)
    return pd.DataFrame({"frame": np.arange(len(t)), "timestamp": t, "x_px": x, "y_px": y, "visible": vis.astype(int),
                         "confidence": 1.0, "track_id": 0})


def _hits(times, sides=None):
    sides = sides or ["ho"[k % 2] for k in range(len(times))]
    return [Hit(float(t), side=s) for t, s in zip(times, sides)]


def test_long_gap_and_invisible_pause_split():
    # 0.6 秒ごとに 8 本 → 6 秒の空き（シャトルは見えない）→ 6 本
    a = 1.0 + 0.6 * np.arange(8)
    b = a[-1] + 6.0 + 0.6 * np.arange(6)
    det = _det(b[-1] + 2, [(a[0], a[-1] + 0.5), (b[0], b[-1] + 0.5)])
    seg = split_streaks(_hits(np.r_[a, b]), det, W, H)
    assert list(seg.columns) == SEGMENT_COLUMNS
    assert seg.n_hits.tolist() == [8, 6] and seg.reason.tolist() == ["gap", ""]
    assert seg.n_h.tolist() == [4, 3] and seg.n_o.tolist() == [4, 3]


def test_short_gap_with_shuttle_flying_does_not_split():
    # 1 本見落として 1.2 秒空いても、シャトルが見えていれば同じ打ち合い
    t = np.r_[1.0 + 0.6 * np.arange(5), 4.4 + 0.6 * np.arange(5)]
    det = _det(t[-1] + 1, [(0.9, t[-1] + 0.5)])
    seg = split_streaks(_hits(t), det, W, H)
    assert len(seg) == 1 and seg.n_hits.iloc[0] == 10


def test_same_side_twice_after_a_pause_splits():
    # 落ちた球を同じ人がすぐ出し直す（2.5 秒。シャトルは見えている）：同じ人が続けて打てば区切る
    t = [1.0, 1.6, 2.2, 4.7, 5.3, 5.9]
    sides = ["h", "o", "h", "h", "o", "h"]
    det = _det(7.0, [(0.9, 6.5)])
    seg = split_streaks(_hits(t, sides), det, W, H)
    assert seg.n_hits.tolist() == [3, 3] and seg.reason.iloc[0] == "same_side"


def test_a_loud_serve_right_after_a_pickup_sound_splits():
    # 打ち合いの後、同じ人が球を拾った弱い音のすぐ後に強い音で球を出し直す（S51）：区切り、拾った音は打ち合いに入れない
    def hits(spec):
        return [Hit(float(t), side=s, audio_strength=float(a)) for t, s, a in spec]

    rally = [(1.0 + 0.5 * k, "ho"[k % 2], 50.0) for k in range(9)]           # 1.0〜5.0 秒、最後は手前
    again = [(5.6, "o", 15.0), (6.1, "o", 150.0)] + [(6.6 + 0.5 * k, "ho"[k % 2], 50.0) for k in range(6)]
    det = _det(10.0, [(0.9, 9.5)])
    seg = split_streaks(hits(rally + again), det, W, H)
    assert seg.n_hits.tolist() == [9, 7] and seg.reason.iloc[0] == "serve"
    assert seg.t_end.iloc[0] == 5.0 and seg.t_start.iloc[1] == 6.1
    assert split_streaks(hits(rally + again), det, W, H, SegmentOptions(serve_louder=0.0)).n_hits.tolist() == [17]
    # 後が強くなければ（向きの取り違えのことが多い）区切らない
    same = [(5.6, "o", 50.0), (6.1, "o", 60.0)] + again[2:]
    assert split_streaks(hits(rally + same), det, W, H).n_hits.tolist() == [17]
    # 球出しの前の 1 本だけ（拾ってすくい上げる動き）も入れない
    lift = [(0.4, "h", 20.0), (1.0, "o", 15.0), (1.5, "o", 150.0)] + [(2.0 + 0.5 * k, "ho"[k % 2], 50.0) for k in range(8)]
    seg = split_streaks(hits(lift), _det(7.0, [(0.3, 6.5)]), W, H)
    assert seg.n_hits.tolist() == [9] and seg.t_start.iloc[0] == 1.5


def test_same_player_again_after_the_shuttle_hit_the_floor_splits_even_when_quick():
    # ネットに掛けて床に落ちた球を、同じ人がすぐ（ふだんの間ほどで）出し直す（S56）：間にシャトルが床の高さまで落ちていれば区切る
    first = 1.0 + 0.7 * np.arange(8)                       # 最後（5.9 秒）は奥の人
    again = first[-1] + 0.75 + 0.7 * np.arange(7)          # 6.65 秒に同じ奥の人が出し直す
    sides = ["ho"[k % 2] for k in range(8)] + ["oh"[k % 2] for k in range(7)]
    t = np.r_[first, again]
    det = _det(t[-1] + 1, [(0.9, t[-1] + 0.5)])
    det.loc[det.visible > 0, "y_px"] = 500.0
    fallen = det.copy()
    fallen.loc[det.timestamp.between(first[-1] + 0.1, again[0] - 0.1), "y_px"] = 1000.0
    seg = split_streaks(_hits(t, sides), fallen, W, H)
    assert seg.n_hits.tolist() == [8, 7] and seg.reason.iloc[0] == "same_side"
    # シャトルが高いままなら（相手の打球の見落とし）、決まりを切れば落ちても、区切らない
    assert split_streaks(_hits(t, sides), det, W, H).n_hits.tolist() == [15]
    assert split_streaks(_hits(t, sides), fallen, W, H, SegmentOptions(same_floor_margin=None)).n_hits.tolist() == [15]
    # 後が 1 本だけ（とぎれの間の拾う音など）なら区切らない
    short = len(first) + 1
    assert split_streaks(_hits(t[:short], sides[:short]), fallen, W, H).n_hits.tolist() == [short]


def test_a_lone_weak_sound_between_rallies_is_not_a_rally():
    # とぎれの間に、打球音だけで見つけた弱い 1 本（拾う音・隣のコートの音。シャトルは動いて写る）があっても、1 本だけの打ち合いにしない（S59）
    def hits(spec):
        return [Hit(float(t), side=s, audio_strength=float(a), method=m) for t, s, a, m in spec]

    a = [(1.0 + 0.6 * k, "ho"[k % 2], 60.0, "audio+track") for k in range(8)]
    b = [(20.0 + 0.6 * k, "ho"[k % 2], 60.0, "audio+track") for k in range(6)]
    lone = [(12.0, "h", 30.0, "audio")]
    det = _det(25.0, [(0.9, 24.0)])
    near = det.timestamp.between(11.4, 12.6)
    det.loc[near, "x_px"] = np.linspace(400.0, 1400.0, int(near.sum()))   # 音の前後にシャトルが動いて写る
    assert split_streaks(hits(a + lone + b), det, W, H).n_hits.tolist() == [8, 6]
    assert split_streaks(hits(a + lone + b), det, W, H, SegmentOptions(lone_audio=0.0)).n_hits.tolist() == [8, 1, 6]
    # 軌道の向きの変化もある 1 本（ネットに掛けた球出し）や、強い音の 1 本は残す
    for spec in ([(12.0, "h", 30.0, "audio+track")], [(12.0, "h", 90.0, "audio")]):
        assert split_streaks(hits(a + spec + b), det, W, H).n_hits.tolist() == [8, 1, 6]


def test_one_missed_hit_of_the_partner_does_not_split():
    # 相手の打球を 1 本見落として同じ人が続いて見えても、間が 2 本分ほどでシャトルが高いままなら続いている。床の近くまで落ちれば区切る
    t = np.r_[1.0 + 0.7 * np.arange(7), 5.2 + 1.4 + 0.7 * np.arange(6)]
    sides = list("hohohoh") + list("hohoho")
    det = _det(t[-1] + 1, [(0.9, t[-1] + 0.5)])
    mid = det.timestamp.between(5.2, 6.6)
    det.loc[mid, "y_px"] = 500.0
    seg = split_streaks(_hits(t, sides), det, W, H)
    assert seg.n_hits.tolist() == [13]
    assert len(split_streaks(_hits(t, sides), det, W, H, SegmentOptions(same_miss_factor=0.0))) == 2
    det.loc[mid, "y_px"] = 1000.0
    assert split_streaks(_hits(t, sides), det, W, H).n_hits.tolist() == [7, 6]


def test_end_kind_in_view_and_out_of_view():
    t = 1.0 + 0.6 * np.arange(4)
    det = _det(5.0, [(0.9, t[-1] + 0.8)])
    in_view = split_streaks(_hits(t), det, W, H)
    last = det.index[det.visible > 0][-1]
    det.loc[last, ["x_px", "y_px"]] = (5.0, 400.0)   # 最後の点が画面の左の端
    out = split_streaks(_hits(t), det, W, H)
    assert in_view.end.iloc[0] == END_IN_VIEW and out.end.iloc[0] == END_OUT_OF_VIEW


def test_shuttle_falling_to_the_floor_splits():
    # 打球の間は高い所（y 500）を飛び、5 本目の後だけ床の近く（y 950）まで落ちて、ふだん（0.6 秒）より少し長く 1 秒空く
    t = np.r_[1.0 + 0.6 * np.arange(5), 4.4 + 0.6 * np.arange(5)]
    det = _det(t[-1] + 1, [(0.9, t[-1] + 0.5)])
    det.loc[det.visible > 0, "y_px"] = 500.0
    fallen = det.copy()
    fallen.loc[(det.timestamp > t[4] + 0.4) & (det.timestamp < t[4] + 0.8), "y_px"] = 950.0
    seg = split_streaks(_hits(t), fallen, W, H)
    assert seg.n_hits.tolist() == [5, 5] and seg.reason.iloc[0] == "floor"
    # 同じ間でも落ちなければ続き、決まりを切れば落ちても続き
    assert len(split_streaks(_hits(t), det, W, H)) == 1
    assert len(split_streaks(_hits(t), fallen, W, H, SegmentOptions(floor_gap_factor=0.0))) == 1


def test_sounds_without_a_moving_shuttle_are_left_out_of_streak_ends():
    # 打ち合いの前後の、シャトルが写っていない所の打球音（拾う所・隣のコート）は打ち合いに入れず、音だけの打ち合いは消える
    t = 5.0 + 0.6 * np.arange(6)
    det = _det(20.0, [(4.5, t[-1] + 0.6)])
    rally = [Hit(float(x), side="ho"[k % 2], method="audio+track") for k, x in enumerate(t)]
    noise = [Hit(float(x), method="audio") for x in (3.8, t[-1] + 1.4, 15.0, 15.6)]
    seg = split_streaks(rally + noise, det, W, H)
    assert seg.n_hits.tolist() == [6] and seg.t_start.iloc[0] == 5.0 and seg.reason.tolist() == [""]
    assert split_streaks(rally + noise, det, W, H, SegmentOptions(silent_span=0.0)).n_hits.sum() == 10
    # 打ち合いの途中の打球音は残し、シャトルが動いて写っていれば音だけの打球も残す
    inside = [Hit(h.t, side=h.side, method="audio") for h in rally]
    assert split_streaks(inside, det, W, H, SegmentOptions(silent_span=0.01)).n_hits.tolist() == [6]


def test_offscreen_hits_at_the_ends_stay_in_the_rally():
    # 5.0〜8.0 の 6 本の前と後に、シャトルが写らない打球音。打った側が入れ替わり、間もふだんどおりなら画面の外の打球として残す
    rally = _hits(5.0 + 0.6 * np.arange(6))
    det = _det(20.0, [(4.95, 8.05)])
    det.loc[det.visible > 0, "x_px"] += 400 * (np.arange(int((det.visible > 0).sum())) % 20) / 20.0
    first, last = Hit(4.3, side="o", method="audio"), Hit(8.7, side="h", method="audio")
    assert (rally[0].side, rally[-1].side) == ("h", "o")
    seg = split_streaks([first, *rally, last], det, W, H)
    assert seg.n_hits.tolist() == [8] and seg.t_start.iloc[0] == 4.3 and seg.t_end.iloc[0] == 8.7
    assert split_streaks([first, *rally, last], det, W, H, SegmentOptions(silent_keep_factor=0.0)).n_hits.tolist() == [6]
    # 同じ側・打った側が分からない・間が長い・ほかに打球がない音は、今までどおり外す
    for h in (Hit(8.7, side="o", method="audio"), Hit(8.7, method="audio"), Hit(9.1, side="h", method="audio"),
              Hit(15.0, side="h", method="audio")):
        assert split_streaks([*rally, h], det, W, H).n_hits.tolist() == [6]


def test_floor_bounce_sounds_are_dropped():
    # 打球は y 500 で打球音が強い。床（y 950）で跳ねる音は弱い打球だけ外し、強い音の低い打球（下からの球出し）は残す
    t = 1.0 + 0.6 * np.arange(14)
    det = _det(12.0, [(0.5, 11.0)])
    det.loc[det.visible > 0, "y_px"] = 500.0
    hits = [Hit(float(x), audio_strength=50.0) for x in t]
    for k, strength in ((12, 15.0), (13, 80.0)):
        det.loc[(det.timestamp - t[k]).abs() <= 0.15, "y_px"] = 950.0
        hits[k].audio_strength = strength
    assert [h.t for h in drop_floor_bounces(hits, det)] == [h.t for k, h in enumerate(hits) if k != 12]
    # 打球音がなければ何も外さない
    silent = [Hit(h.t) for h in hits]
    assert drop_floor_bounces(silent, det) == silent


def _truth_rows() -> pd.DataFrame:
    rows = [(1.0 + 0.6 * k, "ho"[k % 2], 1, None) for k in range(5)]
    rows.append((5.0, "o", None, "つなぎ（すくい上げる）"))
    rows += [(10.0 + 0.6 * k, "ho"[k % 2], 2, None) for k in range(4)]
    return pd.DataFrame(rows, columns=["t_s", "side", "rally", "note"])


def test_truth_and_clipped_streaks():
    truth = _truth_rows()
    ref = truth_streaks(truth, [0.0, 11.3])
    assert ref.n_hits.tolist() == [5, 3] and ref.t_end.iloc[1] == pytest.approx(11.2)
    # つなぎに当たる打球と、区間の外の打球は数えない
    hits = _hits([1.0, 1.6, 5.05, 10.0, 10.6, 12.5])
    seg = pd.DataFrame({"t_start": [1.0, 5.05, 10.0], "t_end": [1.6, 5.05, 12.5]})
    clipped = clip_streaks(hits, seg, truth, [0.0, 11.3])
    assert clipped.t_start.tolist() == [1.0, 10.0] and clipped.t_end.tolist() == [1.6, 10.6]
    assert clipped.n_hits.tolist() == [2, 2]


def test_score_drill_segments_counts_both_kinds():
    truth = _truth_rows()
    hits = [Hit(float(r.t_s), side=r.side) for r in truth[truth.rally.notna()].itertuples()]
    det = _det(14.0, [(0.9, 3.9), (9.9, 12.3)])
    c = score_drill_segments(hits, det, truth, [[0.0, 14.0]], W, H)
    for mode in ("found", "truth_hits"):
        assert c[f"{mode}/segments"] == {"tp": 2, "fp": 0, "fn": 0}
        assert c[f"{mode}/breaks"] == {"tp": 1, "fp": 0, "fn": 0}


def test_drill_segments_check_compares_with_baseline_and_skips(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "agent" / "checks" / "check_drill_segments.py"
    spec = importlib.util.spec_from_file_location("check_drill_segments", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "BASELINE", tmp_path / "baseline.json")
    ctx = {"root": tmp_path, "config": {}}
    assert mod.run(ctx)["skipped"]
    d = tmp_path / "outputs" / "drills" / "IMG_5286"
    d.mkdir(parents=True)
    for name in ("detections.csv", "onsets.csv", "people.csv"):
        (d / name).write_text(name, encoding="utf-8")
    counts = {k: {"tp": 8, "fp": 2, "fn": 2} for k in mod.KEYS}
    monkeypatch.setattr(mod, "analyze_video", lambda *a: counts)
    assert mod.run(ctx, make_baseline=True)["ok"] and mod.run(ctx)["ok"]
    assert "音色を使わずに測った：IMG_5286" in mod.run(ctx)["summary"]
    (d / "audio.wav").write_bytes(b"")
    assert "音色" not in mod.run(ctx)["summary"]
    monkeypatch.setattr(mod, "analyze_video", lambda *a: {**counts, "found/breaks": {"tp": 7, "fp": 2, "fn": 3}})
    assert not mod.run(ctx)["ok"]
    (d / "people.csv").write_text("changed", encoding="utf-8")
    assert mod.run(ctx)["skipped"]


def test_normal_segments_check_notices_a_drop_the_model_check_cannot_see(tmp_path, monkeypatch):
    """ふつうの見つけ方の区切りだけが悪くなったら失敗にする。保存した検出がなければ飛ばす。"""
    path = Path(__file__).resolve().parents[1] / "agent" / "checks" / "check_drill_segments_normal.py"
    spec = importlib.util.spec_from_file_location("check_drill_segments_normal", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "BASELINE", tmp_path / "baseline.json")
    ctx = {"root": tmp_path, "config": {}}
    d, n = tmp_path / "outputs" / "drills" / "IMG_5286", tmp_path / "outputs" / "drills_normal" / "IMG_5286"
    for folder, names in ((d, ("detections.csv", "onsets.csv", "people.csv")), (n, ("detections.csv",))):
        assert mod.run(ctx)["skipped"]      # 片方だけでは比べられない
        folder.mkdir(parents=True)
        for name in names:
            (folder / name).write_text(name, encoding="utf-8")
    assert "IMG_5286（音がない）" in mod.run(ctx)["summary"]     # 音色を使わない数字を基準と比べない
    assert mod.run(ctx, make_baseline=True)["skipped"]
    (d / "audio.wav").write_bytes(b"")
    counts = {k: {"tp": 8, "fp": 2, "fn": 2} for k in mod.KEYS}
    used = []

    class Check:
        _sides_check = staticmethod(mod._model_check()._sides_check)

        @staticmethod
        def analyze_video(folder, truth, windows, size, detections):
            used.append((folder, detections, windows))
            return counts

    monkeypatch.setattr(mod, "_model_check", lambda: Check)
    assert mod.run(ctx, make_baseline=True)["ok"] and mod.run(ctx)["ok"]
    assert used[0][0] == d and used[0][1] == n / "detections.csv"
    assert len(used[0][2]) == 4             # 2 + 1 + 1 区間
    counts = {**counts, "found/segments": {"tp": 7, "fp": 2, "fn": 3}}
    assert not mod.run(ctx)["ok"]
    (n / "detections.csv").write_text("changed", encoding="utf-8")
    assert mod.run(ctx)["skipped"]


def test_normal_segments_check_keeps_the_rallies_of_each_truth_file_apart():
    path = Path(__file__).resolve().parents[1] / "agent" / "checks" / "check_drill_segments_normal.py"
    spec = importlib.util.spec_from_file_location("check_drill_segments_normal", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    truth = mod.load_truth()
    assert sum(len(w) for _, w in truth.values()) == 20
    for t, windows in truth.values():
        t = t.dropna(subset=["rally"])
        where = [next(i for i, (a, b) in enumerate(windows) if a <= x <= b) for x in t.t_s]
        assert (t.assign(where=where).groupby("rally")["where"].nunique() == 1).all()


def test_match_segments_and_breaks():
    truth = pd.DataFrame({"t_start": [0.0, 10.0, 20.0], "t_end": [5.0, 15.0, 25.0]})
    pred = pd.DataFrame({"t_start": [0.5, 10.2, 13.0, 20.0], "t_end": [5.2, 12.0, 15.0, 26.5]})
    m = match_segments(pred, truth)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 3, 2)
    b = match_breaks(pred, truth)
    assert (b["tp"], b["fp"], b["fn"]) == (2, 1, 0)


def test_segments_for_dir_writes_csv(tmp_path):
    a = 1.0 + 0.6 * np.arange(6)
    b = a[-1] + 7.0 + 0.6 * np.arange(4)
    _det(b[-1] + 2, [(a[0], a[-1] + 0.5), (b[0], b[-1] + 0.5)]).to_csv(tmp_path / DETECTIONS_FILE, index=False)
    hits_table(_hits(np.r_[a, b])).to_csv(tmp_path / HITS_FILE, index=False)
    (tmp_path / DETECT_INFO_FILE).write_text(json.dumps({"frame_size": [W, H]}), encoding="utf-8")
    seg = segments_for_dir(tmp_path, progress=lambda s: None)
    saved = pd.read_csv(tmp_path / SEGMENTS_FILE)
    assert saved.n_hits.tolist() == seg.n_hits.tolist() == [6, 4]


@pytest.mark.parametrize("before, after", [(None, None), (1, 1), (2, HITS_VERSION), (HITS_VERSION, HITS_VERSION)])
def test_remaking_segments_updates_the_version_only_when_hits_are_the_same(tmp_path, monkeypatch, before, after):
    # 版 2 から変わったのは区切りのつなぎ方だけ、とすると、区切りを作り直せば今の版になる。打球の見つけ方が違う版 1 はそのまま
    monkeypatch.setattr(drill, "SEGMENTS_ONLY_SINCE", 2)
    t = 1.0 + 0.6 * np.arange(6)
    _det(t[-1] + 2, [(t[0], t[-1] + 0.5)]).to_csv(tmp_path / DETECTIONS_FILE, index=False)
    hits_table(_hits(t)).to_csv(tmp_path / HITS_FILE, index=False)
    path = tmp_path / DETECT_INFO_FILE
    info = {"frame_size": [W, H], "video": "練習.mp4", **({} if before is None else {"hits_version": before})}
    path.write_text(json.dumps(info), encoding="utf-8")
    os.utime(path, (1_700_000_000, 1_700_000_000))
    segments_for_dir(tmp_path, progress=lambda s: None)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved.pop("hits_version", None) == after
    assert saved == {"frame_size": [W, H], "video": "練習.mp4"}
    assert path.stat().st_mtime == 1_700_000_000      # 画面に出す「解析した日時」は変えない


@pytest.fixture(scope="module")
def bench():
    small = DrillOptions(n_streaks=3, streak_hits=(3, 10), pause_s=(3.0, 6.0))
    return synthetic_segments_benchmark(("drive", "smash_receive"), n_scenes=1, opts=small, cfg=CFG)


def test_synthetic_drill_segments(bench):
    # 正解の打球の時刻なら、区切りの再現率・適合率 0.9 以上（±1 秒。完了の条件）
    r = bench["truth_hits/segments"]
    assert r["tp"] + r["fn"] >= 6
    assert r["recall"] >= 0.9 and r["precision"] >= 0.9
