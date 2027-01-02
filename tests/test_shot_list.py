"""動画 1 本のショットの一覧（検出 → 打球 → 軌道と初速 → 種類）のテスト。"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from smash_speed import shot_list
from smash_speed.config import load_config
from smash_speed.hits import Hit, find_hits
from smash_speed.physics import PhysicsParams
from smash_speed.shot_list import (DETECTIONS_FILE, SHOT_LIST_FILE, ShotListOptions, TrackFilter, analyze_hits,
                                   analyze_video, court_depth_range, main, one_per_frame, rally_groups,
                                   select_tracks, shuttle_tracks, summarize, track_table)
from smash_speed.shots import RALLIES_FILE, SHOTS_FILE, Shot, read_rallies, read_shots
from smash_speed.synth_rally import corner_rally_camera, make_rally, observe_rally, rally_camera, render_rally_video

CFG = load_config()
PHYS = PhysicsParams.from_config(CFG)
CAM = rally_camera(CFG)


def _match(est, truth, tol_s=0.05):
    """正解のショットごとに、時刻がいちばん近い推定のショット（なければ None）。"""
    out = []
    for s in truth:
        d = [abs(e.t_hit_s - s.t_hit_s) for e in est]
        out.append(est[int(np.argmin(d))] if d and min(d) <= tol_s else None)
    return out


def test_rally_groups_split_at_long_gaps():
    hits = [Hit(t) for t in (1.0, 1.8, 2.5, 7.0, 7.9, 20.0)]
    assert rally_groups(hits, 3.0) == [[0, 1, 2], [3, 4], [5]]
    assert rally_groups([], 3.0) == []


def test_summarize_counts_and_speeds_by_type():
    shots = [Shot(1.0, shot_type="smash", speed_kmh=200.0), Shot(2.0, shot_type="smash", speed_kmh=250.0),
             Shot(3.0, shot_type="net"), Shot(4.0, shot_type="clear", speed_kmh=150.0)]
    s = summarize(shots)
    assert list(s) == ["smash", "clear", "net"]
    assert s["smash"] == {"label": "スマッシュ", "n": 2, "n_reliable": 2, "mean_kmh": 225.0, "max_kmh": 250.0}
    assert s["net"]["n"] == 1 and s["net"]["max_kmh"] is None


def test_summary_speeds_round_like_the_single_shots():
    """まとめの最高・平均を整数にしても、1 本ずつの表（元の値をそのまま整数にする）と同じになる。"""
    from smash_speed.rally_stats import type_table

    for v in (66.508, 38.537, 66.46, 188.4951):
        one = [Shot(1.0, shot_type="drop", speed_kmh=v, confidence=0.9)]
        for t in (summarize(one), type_table(one)):
            assert f"{t['drop']['max_kmh']:.0f}" == f"{t['drop']['mean_kmh']:.0f}" == f"{v:.0f}"


def test_two_rallies_are_fitted_separately():
    """2 つのラリーの検出が 1 本につながっていても、ラリーごとに分けて当てはめ、種類と初速が出る。"""
    rng = np.random.default_rng(11)
    r1 = make_rally(rng, PHYS, n_shots=5, t_start=0.5)
    r2 = make_rally(rng, PHYS, n_shots=5, server_side="o", t_start=r1.t_end + 5.0)
    fps = 60.0
    det = pd.concat([observe_rally(r, CAM, fps, PHYS, np.random.default_rng(k)) for k, r in enumerate((r1, r2))],
                    ignore_index=True)
    det["frame"] = np.arange(len(det))
    segs = r1.segments + r2.segments
    onsets = [(s.t_hit + float(np.linalg.norm(CAM.center - s.p0)) / 343.0, 30.0) for s in segs]
    hits = find_hits(det, fps, onsets, camera=CAM)
    shots = analyze_hits(det, hits, CAM, PHYS, CFG, ci=False, progress=lambda m: None)
    assert [s.t_hit_s for s in shots] == sorted(s.t_hit_s for s in shots)
    assert {s.rally_id for s in shots} == {1, 2}
    truth = r1.to_shots(0.0, phys=PHYS) + r2.to_shots(0.0, phys=PHYS)
    found = _match(shots, truth)
    assert sum(f is not None for f in found) >= len(truth) - 1
    # ラリーの最初はサーブ、ラリーの番号は正解のラリーと同じ
    for f, s, r in zip(found, truth, [1] * len(r1.segments) + [2] * len(r2.segments)):
        if f is not None:
            assert f.rally_id == r
            assert (f.shot_type == "serve") == (s.shot_type == "serve")
    ok = [f.shot_type == s.shot_type for f, s in zip(found, truth) if f is not None]
    assert np.mean(ok) >= 0.85
    err = [abs(f.speed_kmh / s.speed_kmh - 1) for f, s in zip(found, truth) if f is not None and f.speed_kmh]
    assert len(err) >= len(truth) - 2 and np.median(err) < 0.05


def test_rallies_in_parallel_give_the_same_shots():
    """ラリーを同時に当てはめても（``rally_threads``）、1 ラリーずつと同じショットになる（ROADMAP F3b）。"""
    rng = np.random.default_rng(5)
    rallies = [make_rally(rng, PHYS, n_shots=3, t_start=0.5)]
    rallies.append(make_rally(rng, PHYS, n_shots=3, server_side="o", t_start=rallies[0].t_end + 5.0))
    fps = 30.0
    det = pd.concat([observe_rally(r, CAM, fps, PHYS, np.random.default_rng(k)) for k, r in enumerate(rallies)],
                    ignore_index=True)
    det["frame"] = np.arange(len(det))
    hits = find_hits(det, fps, None, camera=CAM)
    msgs: list[str] = []
    kw = dict(ci=False, workers=2)
    one = analyze_hits(det, hits, CAM, PHYS, CFG, progress=lambda m: None, rally_threads=1, **kw)
    two = analyze_hits(det, hits, CAM, PHYS, CFG, progress=msgs.append, rally_threads=2, **kw)
    assert len({s.rally_id for s in two}) == 2
    assert [(s.t_hit_s, s.shot_type, s.speed_kmh, s.hit_x_m) for s in two] == \
        [(s.t_hit_s, s.shot_type, s.speed_kmh, s.hit_x_m) for s in one]
    assert sum("ラリー" in m for m in msgs) == 2 and any("済み 2/2" in m for m in msgs)


def test_hidden_smash_toward_a_corner_camera_is_added_from_its_click():
    """角のカメラで奥からカメラへ向かうスマッシュは、前のロブの落ちる軌道と画面の上で同じ向きに動き、軌道から見つからない。
    打球にしなかった打球音（``hidden``）で 2 本に分けると、ずれが減って速さが跳ね上がるので足す。ロブの途中の音は足さない（S33）。"""
    cam = corner_rally_camera()
    rally = make_rally(np.random.default_rng(4), PHYS, n_shots=10)
    seg = rally.segments
    assert seg[6].shot_type == "lob" and seg[7].shot_type == "smash"
    det = observe_rally(rally, cam, 30.0, PHYS, np.random.default_rng(1), noise_px=1.5, dropout=0.0)
    det = det[det.timestamp >= seg[6].t_hit - 0.3].reset_index(drop=True)
    hits = [Hit(s.t_hit, s.side, "audio+track") for k, s in enumerate(seg) if k >= 6 and k != 7]
    # 強い方（先に確かめる）はロブの途中の音、弱い方がスマッシュの音
    hidden = [Hit(seg[6].t_hit + 1.0, method="audio", audio_strength=80.0, t_audio=seg[6].t_hit + 1.04),
              Hit(seg[7].t_hit, method="audio", audio_strength=50.0, t_audio=seg[7].t_hit + 0.04)]
    msgs: list[str] = []
    shots = analyze_hits(det, hits, cam, PHYS, CFG, ci=False, progress=msgs.append, hidden=hidden, workers=4)
    assert len(hits) == 4 and hits[1].t == seg[7].t_hit and hits[1].side == "o"
    truth = rally.to_shots(0.0, phys=PHYS)[6:]
    found = _match(shots, truth)
    assert all(f is not None for f in found) and len(shots) == 4
    assert found[1].side == "o" and abs(found[1].speed_kmh / truth[1].speed_kmh - 1) < 0.15
    assert abs(found[0].speed_kmh / truth[0].speed_kmh - 1) < 0.03     # 前のロブも 2 本をまたがなくなる
    assert any("打球を 1 本足しました" in m for m in msgs)


def test_unseen_shot_speed_is_bridged_from_its_neighbours():
    """打った後のシャトルが 1 コマも見えないショットは、前のショットの飛行を延ばした打点から次の打点までをつないで初速を推定する。
    確かさは低く（平均・最高に入れない）、打球の見つけすぎ・打った側と合わない打点・ありえない速さには入れない（S38）。"""
    cam = corner_rally_camera()
    truth = make_rally(np.random.default_rng(6), PHYS, n_shots=10).to_shots(0.0, phys=PHYS)
    assert truth[6].shot_type == "push"

    def unseen(i: int, **kw) -> Shot:
        return Shot(truth[i].t_hit_s, truth[i].side, note="audio", **kw)

    def hit(s: Shot, ta: float | None = None) -> Hit:
        return Hit(s.t_hit_s, s.side, "audio", t_audio=ta)

    # 打球音の時刻から、打点からマイクまでの音の遅れを引いて打った時刻にする
    ta = truth[6].t_hit_s + float(np.linalg.norm(cam.center - truth[6].hit_point)) / 343.0
    shots = [truth[5], Shot(ta - 0.02, "h", note="audio"), truth[7]]
    assert shot_list.bridge_unseen(shots, [hit(s) for s in shots[:1]] + [hit(shots[1], ta), hit(shots[2])],
                                   cam, PHYS) == [1]
    s = shots[1]
    assert abs(s.speed_kmh / truth[6].speed_kmh - 1) < 0.02 and abs(s.t_hit_s - truth[6].t_hit_s) < 0.002
    assert np.linalg.norm(s.hit_point - truth[6].hit_point) < 0.05 and s.confidence < 0.25
    assert "前後のショットから推定" in s.note and s.v0 is not None and s.land_x_m is not None
    # 打球音がなければ、見つけた時刻のまま
    shots = [truth[5], unseen(6), truth[7]]
    assert shot_list.bridge_unseen(shots, [hit(s) for s in shots], cam, PHYS) == [1]
    assert abs(shots[1].speed_kmh / truth[6].speed_kmh - 1) < 0.02

    # 見つけすぎ：前の飛行がそのまま次の打点に着く所の打球には入れない
    mid = 0.5 * (truth[5].t_hit_s + truth[6].t_hit_s)
    shots = [truth[5], Shot(mid, "h"), truth[6]]
    assert shot_list.bridge_unseen(shots, [hit(s) for s in shots], cam, PHYS) == []
    assert shots[1].speed_kmh is None
    # 打点が打った側と合わない・前後に初速がない・次の打点がネットの同じ側・ありえない速さには入れない
    assert truth[8].side == truth[6].side
    for shots, kw in (([truth[5], unseen(6, ), truth[7]], {"side": "o"}),
                      ([Shot(truth[5].t_hit_s, "o"), unseen(6), truth[7]], {}),
                      ([truth[5], unseen(6), truth[8]], {}),
                      ([truth[5], unseen(6), truth[7]], {"n_obs": [20, 7, 20]}),     # 見えていて当てはめが合わなかった
                      ([truth[5], unseen(6), replace(truth[7], hit_y_m=5.0)], {}),   # 次の打点がコートの外
                      ([truth[5], unseen(6), truth[7]], {"max_kmh": 40.0})):
        shots[1].side = kw.pop("side", shots[1].side)
        assert shot_list.bridge_unseen(shots, [hit(s) for s in shots], cam, PHYS, **kw) == []
        assert shots[1].speed_kmh is None


def test_hidden_push_gets_a_bridged_speed_in_the_shot_list():
    """角のカメラへまっすぐ飛ぶプッシュの検出を消しても、ショットの一覧に前後から推定した初速が出る（S38）。"""
    cam = corner_rally_camera()
    rally = make_rally(np.random.default_rng(6), PHYS, n_shots=10)
    seg = rally.segments
    det = observe_rally(rally, cam, 30.0, PHYS, np.random.default_rng(1), noise_px=0.5, dropout=0.0)
    det = det[(det.timestamp < seg[6].t_hit) | (det.timestamp > seg[7].t_hit)].reset_index(drop=True)
    hits = [Hit(s.t_hit, s.side, "audio+track" if k != 6 else "audio",
                t_audio=s.t_hit + float(np.linalg.norm(cam.center - s.p0)) / 343.0) for k, s in enumerate(seg)]
    msgs: list[str] = []
    shots = analyze_hits(det, hits, cam, PHYS, CFG, ci=False, progress=msgs.append, workers=4)
    truth = rally.to_shots(0.0, phys=PHYS)
    push = _match(shots, truth)[6]
    assert push is not None and push.speed_kmh is not None and "前後のショットから推定" in push.note
    assert abs(push.speed_kmh / truth[6].speed_kmh - 1) < 0.1 and push.shot_type == "push"
    assert sum("前後のショットから推定" in s.note for s in shots) == 1
    assert any("前後のショットから推定しました" in m for m in msgs)
    without = analyze_hits(det, hits, cam, PHYS, CFG, ci=False, progress=lambda m: None, bridge=False, workers=4)
    assert _match(without, truth)[6].speed_kmh is None


def test_quiet_break_inside_one_flight_is_merged_back():
    """音のある動画で、打球音のない向きの変化（``track``）だけで決めた打球が 1 本の飛行の途中にあれば、前後を 1 本で当てはめ直して
    ずれが増えないので外し、そのショットの初速を戻す。本当の打球は、1 本では合わないので外さない（S39）。"""
    cam = corner_rally_camera()
    rally = make_rally(np.random.default_rng(0), PHYS, n_shots=10)
    seg = rally.segments
    det = observe_rally(rally, cam, 30.0, PHYS, np.random.default_rng(1), noise_px=0.5, dropout=0.0)
    truth = rally.to_shots(0.0, phys=PHYS)
    k = max(range(1, len(seg) - 1), key=lambda i: seg[i + 1].t_hit - seg[i].t_hit)   # いちばん長い飛行の途中に置く
    t_mid = 0.5 * (seg[k].t_hit + seg[k + 1].t_hit)

    def hits_with(quiet: list[int]) -> list[Hit]:
        hs = [Hit(s.t_hit, s.side, "track" if i in quiet else "audio+track", audio_strength=0.0 if i in quiet else 40.0,
                  t_audio=None if i in quiet else s.t_hit + float(np.linalg.norm(cam.center - s.p0)) / 343.0)
              for i, s in enumerate(seg)]
        return sorted(hs + [Hit(t_mid, "o" if seg[k].side == "h" else "h", "track", score=1.5)], key=lambda h: h.t)

    msgs: list[str] = []
    hits = hits_with([])
    shots = analyze_hits(det, hits, cam, PHYS, CFG, ci=False, progress=msgs.append, merge_quiet=True, workers=4)
    assert len(hits) == len(seg) and all(abs(h.t - t_mid) > 0.05 for h in hits)
    assert len(shots) == len(seg) and any("打球を 1 本外しました" in m for m in msgs)
    found = _match(shots, truth)[k]
    assert found is not None and abs(found.speed_kmh / truth[k].speed_kmh - 1) < 0.05
    # 外さなければ、正解にない打球が 1 本残る（前の形）
    before = analyze_hits(det, hits_with([]), cam, PHYS, CFG, ci=False, progress=lambda m: None, workers=4)
    assert len(before) == len(seg) + 1
    # 本当の打球が音のない向きの変化だけでも、外さない
    hits = hits_with([k])
    analyze_hits(det, hits, cam, PHYS, CFG, ci=False, progress=lambda m: None, merge_quiet=True, workers=4)
    assert any(abs(h.t - seg[k].t_hit) < 0.05 for h in hits)


def test_bounce_after_the_last_landing_is_not_a_hit():
    """ラリーの最後に床に落ちて小さく跳ねたシャトルの向きの変化（打球音なし）は、後のショットがほとんど速さを持たないので、
    打球から外す。音のある打球は、遅くても外さない（S58）。"""
    from smash_speed.synth_rally import bounce_positions, observe_session

    rally = make_rally(np.random.default_rng(3), PHYS, n_shots=4, t_start=0.5)
    last = rally.segments[-1]
    assert not last.intercepted
    det = observe_session([rally], CAM, 30.0, PHYS, np.random.default_rng(0), noise_px=0.5, dropout=0.0, bounce=0.3)
    hop = bounce_positions(last, det.timestamp.to_numpy(float), PHYS, 0.3)
    seen = np.isfinite(hop).all(axis=1)
    assert seen.sum() >= 5 and (det.visible.to_numpy()[seen] == 1).all() and (hop[seen, 2] >= 0).all()
    onsets = [(s.t_hit + float(np.linalg.norm(CAM.center - s.p0)) / 343.0, 30.0) for s in rally.segments]
    found = find_hits(det, 30.0, onsets, camera=CAM)
    t_bounce = last.t_land
    assert any(abs(h.t - t_bounce) < 0.1 and h.method == "track" for h in found)   # 跳ねた所が打球になる（前の形）

    before = analyze_hits(det.copy(), list(found), CAM, PHYS, CFG, ci=False, progress=lambda m: None, merge_quiet=True,
                          workers=4)
    assert len(before) == len(rally.segments) + 1
    msgs: list[str] = []
    hits = list(found)
    d = det.copy()
    shots = analyze_hits(d, hits, CAM, PHYS, CFG, ci=False, progress=msgs.append, merge_quiet=True, drop_landing=True,
                         workers=4)
    assert not any(abs(h.t - t_bounce) < 0.1 for h in hits)
    assert not any(abs(s.t_hit_s - t_bounce) < 0.1 for s in shots)
    assert any("床に落ちて跳ねた所" in m for m in msgs)
    assert len(shots) == len(rally.segments)
    # 跳ねた後の点は見えなかったことにする
    after = seen & (det.timestamp.to_numpy(float) > t_bounce + 0.05)
    assert after.any() and (d.visible.to_numpy()[after] == 0).all()
    # 同じ所でも打球音があれば外さない
    loud = [replace(h, audio_strength=40.0) if abs(h.t - t_bounce) < 0.1 else h for h in found]
    analyze_hits(det.copy(), loud, CAM, PHYS, CFG, ci=False, progress=lambda m: None, merge_quiet=True,
                 drop_landing=True, workers=4)
    assert any(abs(h.t - t_bounce) < 0.1 for h in loud)


def test_joint_fit_with_one_long_flight_reports_the_terminal_velocity(monkeypatch):
    """終端速度を求められたショットが 1 本だけで不確かさが出なくても、つないだ当てはめの途中で止まらない。"""
    from smash_speed.rally_fit import JointOptions, VtEstimate, combine_vt

    vt = combine_vt([VtEstimate(6.6, 0.1)], PHYS.terminal_velocity)[1]
    assert vt["value_mps"] == 6.6 and vt["sigma_mps"] is None and not vt["used"]
    real = shot_list.fit_rallies
    monkeypatch.setattr(shot_list, "fit_rallies", lambda *a, **kw: (real(*a, **kw)[0], vt))
    rally = make_rally(np.random.default_rng(2), PHYS, n_shots=3, t_start=0.5)
    det = observe_rally(rally, CAM, 30.0, PHYS, np.random.default_rng(0))
    msgs: list[str] = []
    shots = analyze_hits(det, [Hit(s.t_hit, s.side) for s in rally.segments], CAM, PHYS, CFG, ci=False,
                         progress=msgs.append, joint=JointOptions(estimate_vt=False))
    assert len(shots) == 3 and any("終端速度：6.60 m/s" in m for m in msgs)


def test_removing_a_quiet_break_keeps_the_rally_together(monkeypatch):
    """音のない向きの変化を外して、前後の打球の間が ``rally_gap_s`` より空いても、ラリーは割れず最後まで解析できる
    （前は、当てはめ済みのラリーの番号とずれて KeyError で止まった）。"""
    rally = make_rally(np.random.default_rng(2), PHYS, n_shots=3, t_start=0.5)
    det = observe_rally(rally, CAM, 30.0, PHYS, np.random.default_rng(0))
    seg = rally.segments
    t_mid = 0.5 * (seg[1].t_hit + seg[2].t_hit)
    gap = 0.9 * (seg[2].t_hit - seg[1].t_hit)      # 間の打球があるうちは 1 つのラリー、外すと間が空く
    if seg[1].t_hit - seg[0].t_hit > gap:
        seg = seg[1:]
    hits = sorted([Hit(s.t_hit, s.side, "audio+track", audio_strength=40.0) for s in seg]
                  + [Hit(t_mid, "o", "track", score=1.5)], key=lambda h: h.t)
    k = next(i for i, h in enumerate(hits) if h.t == t_mid)
    assert len(shot_list.rally_groups(hits, gap)) == 1
    monkeypatch.setattr(shot_list, "_quiet_breaks", lambda *a, **kw: [(0, k, None)])
    shots = analyze_hits(det, hits, CAM, PHYS, CFG, gap, ci=False, progress=lambda m: None, merge_quiet=True)
    assert len(hits) == len(shots) == len(seg) and all(s.speed_kmh is not None for s in shots)


def test_checks_after_the_fit_use_the_same_backend(monkeypatch):
    """当てはめの後の確かめ（``hidden``・``merge_quiet``）も、指定した計算の仕方で当てはめる（前は 1 つずつ解く "cpu" に
    決まっていて、IMG_5109 の一覧の当てはめが 10 → 85 秒以上になっていた）。"""
    rally = make_rally(np.random.default_rng(2), PHYS, n_shots=3, t_start=0.5)
    det = observe_rally(rally, CAM, 30.0, PHYS, np.random.default_rng(0))
    seg = rally.segments
    t_mid = 0.5 * (seg[1].t_hit + seg[2].t_hit)
    used: list[str] = []
    real = shot_list.fit_shots

    def spy(*a, **kw):
        used.append(kw.get("backend", "cpu"))
        return real(*a, **kw)

    monkeypatch.setattr(shot_list, "fit_shots", spy)
    hits = sorted([Hit(s.t_hit, s.side, "audio+track", audio_strength=40.0) for s in seg]
                  + [Hit(t_mid, seg[1].side, "track", score=1.5)], key=lambda h: h.t)
    analyze_hits(det, hits, CAM, PHYS, CFG, ci=False, progress=lambda m: None, merge_quiet=True, fit_backend="batch")
    assert len(hits) == len(seg)                      # 確かめて外し、当てはめ直した
    assert len(used) >= 3 and set(used) == {"batch"}


def test_checks_after_the_fit_are_batched_without_changing_the_result(monkeypatch):
    """当てはめの後の確かめを何か所もまとめて解いても、ラリーの当てはめ直しで前の答えを使い回しても、一覧は
    1 か所ずつ全部解いたときと 1 ビットも違わず、解く当てはめの数は減る。"""
    from contextlib import contextmanager

    from smash_speed import fit_batch

    rally = make_rally(np.random.default_rng(2), PHYS, n_shots=6, t_start=0.5)
    det = observe_rally(rally, CAM, 30.0, PHYS, np.random.default_rng(0))
    seg = rally.segments
    quiet = [Hit(0.5 * (a.t_hit + b.t_hit), a.side, "track", score=1.5) for a, b in zip(seg[:-1], seg[1:])][::2]
    first = sorted([Hit(s.t_hit, s.side, "audio+track", audio_strength=40.0) for s in seg] + quiet, key=lambda h: h.t)
    solved: list[int] = []
    real = fit_batch._solve_jobs
    monkeypatch.setattr(fit_batch, "_solve_jobs", lambda js: solved.append(len(js)) or real(js))

    def run() -> tuple[list, int, int]:
        solved.clear()
        hits = [replace(h) for h in first]
        shots = analyze_hits(det, hits, CAM, PHYS, CFG, ci=False, progress=lambda m: None, merge_quiet=True,
                             fit_backend="batch", workers=1)
        assert len(hits) < len(first)                 # 外した打球があり、ラリーを当てはめ直した
        return [repr(s) for s in shots], sum(solved), len(solved)

    new, n_new, calls_new = run()

    @contextmanager
    def no_memo(known=None):
        yield {}

    monkeypatch.setattr(shot_list, "fit_memo", no_memo)
    monkeypatch.setattr(shot_list, "_recheck_fits", lambda calls, backend: lambda i: shot_list.fit_shots(**calls[i]))
    old, n_old, calls_old = run()
    assert new == old
    assert n_new < n_old and calls_new < calls_old


def test_quiet_break_right_after_a_serve_gives_the_serve_back_its_flight():
    """打球音のすぐ後の音のない向きの変化を打球にして、サーブに 5 コマ未満しか残らず当てはめられなかったときも、前後を 1 本で
    当てはめ直して外し、サーブの初速と打った側を戻す（合成の角 30 fps 乱数 0 の形。S40）。"""
    cam = corner_rally_camera()
    rally = make_rally(np.random.default_rng(0), PHYS, n_shots=10)
    seg = rally.segments
    det = observe_rally(rally, cam, 30.0, PHYS, np.random.default_rng(1), noise_px=0.5, dropout=0.0)
    truth = rally.to_shots(0.0, phys=PHYS)
    t_quiet = seg[0].t_hit + 0.11
    other = "o" if seg[0].side == "h" else "h"

    def hits_with() -> list[Hit]:
        # 1 本多く数えたので、サーブの側が反対になっている
        hs = [Hit(s.t_hit, other if i == 0 else s.side, "audio+track", audio_strength=40.0,
                  t_audio=s.t_hit + float(np.linalg.norm(cam.center - s.p0)) / 343.0) for i, s in enumerate(seg)]
        return sorted(hs + [Hit(t_quiet, seg[0].side, "track", score=1.5)], key=lambda h: h.t)

    before = analyze_hits(det, hits_with(), cam, PHYS, CFG, ci=False, progress=lambda m: None, workers=4)
    assert len(before) == len(seg) + 1 and before[0].speed_kmh is None   # サーブの飛行が後の打球に取られている
    msgs: list[str] = []
    hits = hits_with()
    shots = analyze_hits(det, hits, cam, PHYS, CFG, ci=False, progress=msgs.append, merge_quiet=True, workers=4)
    assert len(hits) == len(seg) and all(abs(h.t - t_quiet) > 0.05 for h in hits)
    assert hits[0].side == seg[0].side
    serve = _match(shots, truth)[0]
    assert serve is not None and serve.side == seg[0].side
    assert abs(serve.speed_kmh / truth[0].speed_kmh - 1) < 0.05


def test_sides_are_decided_again_after_removing_a_quiet_break():
    """音のない向きの変化を 1 本多く数えたために交互からずれた打った側を、外した後に残った打球だけで決め直す
    （前は、外した打球の前の側が反対のまま残っていた）。"""
    cam = corner_rally_camera()
    rally = make_rally(np.random.default_rng([1, 3]), PHYS, n_shots=10)
    seg = rally.segments
    det = observe_rally(rally, cam, 30.0, PHYS, np.random.default_rng([1, 4]), noise_px=1.0, dropout=0.05)
    onsets = [(s.t_hit + float(np.linalg.norm(cam.center - s.p0)) / 343.0, 40.0) for s in seg]
    # 余分な 1 本は飛行の頂点なので、S65 の決まりを切って作る（既定では、ここで先に消える）
    hits = find_hits(det, 30.0, onsets, camera=cam, quiet_smooth_score=0.0)
    first = list(hits)
    assert len(hits) == len(seg) + 1
    shots = analyze_hits(det, hits, cam, PHYS, CFG, ci=False, progress=lambda m: None, merge_quiet=True, fit_backend="batch")
    assert len(hits) == len(seg)
    wrong = [h for h in first if min(abs(h.t - s.t_hit) for s in seg if s.side == h.side) > 0.1]
    assert len(wrong) >= 3                                       # 外す前の側のままなら、ずれている（余分な 1 本と、本物の 2 本）
    truth = [s.side for s in seg]
    assert [h.side for h in hits] == truth and [s.side for s in shots] == truth


def test_hitter_feet_from_players_are_used(monkeypatch):
    """選手の位置（``players.csv`` の形）を渡すと、打球ごとの打つ人の足元を ``fit_shots`` に渡す（ROADMAP D3c）。"""
    rally = make_rally(np.random.default_rng(2), PHYS, n_shots=3, t_start=0.5)
    det = observe_rally(rally, CAM, 30.0, PHYS, np.random.default_rng(0))
    hits = [Hit(s.t_hit, s.side) for s in rally.segments]
    t = np.arange(0.0, rally.t_end + 0.5, 1 / 30)
    first = {side: next(s for s in rally.segments if s.side == side) for side in ("h", "o")}
    players = pd.DataFrame([{"t": ti, "side": side, "player": 0, "x": seg.p0[0], "y": seg.p0[1]}
                            for side, seg in first.items() for ti in t])
    seen = []
    real_fit_shots = shot_list.fit_shots

    def spy(*a, **kw):
        seen.append(kw.get("hitter_xy"))
        return real_fit_shots(*a, **kw)

    monkeypatch.setattr(shot_list, "fit_shots", spy)
    shots = analyze_hits(det, hits, CAM, PHYS, CFG, ci=False, progress=lambda m: None, players=players)
    assert len(seen[0]) == len(hits)
    for h, f in zip(hits, seen[0]):
        assert np.allclose(f, first[h.side].p0[:2])
    assert all(s.speed_kmh is not None for s in shots)
    analyze_hits(det, hits, CAM, PHYS, CFG, ci=False, progress=lambda m: None)
    assert seen[1] is None


@pytest.mark.parametrize("kw, why", [({"max_kmh": 1.0}, "ありえない速さ"), ({"max_rms_frac": 0.0}, "合わない")])
def test_failed_fits_are_dropped(kw, why):
    """ありえない初速・画像の上で検出と合わない軌道は、速さが出なかったもの（種類は不明）として扱う。"""
    rally = make_rally(np.random.default_rng(2), PHYS, n_shots=3, t_start=0.5)
    det = observe_rally(rally, CAM, 30.0, PHYS, np.random.default_rng(0))
    hits = find_hits(det, 30.0, None, camera=CAM)
    shots = analyze_hits(det, hits, CAM, PHYS, CFG, ci=False, progress=lambda m: None, **kw)
    assert shots and all(s.speed_kmh is None and s.v0 is None for s in shots)
    assert all(s.shot_type == "unknown" and why in s.note for s in shots)


def test_speed_from_an_impossible_hit_point_is_hidden(monkeypatch):
    """人が打てない所が打点になったショットは、初速を「出せず」にして打点も消し、種類と着地は残す。ほかのショットは変えない。"""
    rally = make_rally(np.random.default_rng(2), PHYS, n_shots=3, t_start=0.5)
    det = observe_rally(rally, CAM, 30.0, PHYS, np.random.default_rng(0))

    def run():
        hits = find_hits(det, 30.0, None, camera=CAM)
        return analyze_hits(det, hits, CAM, PHYS, CFG, ci=False, progress=lambda m: None)

    before = run()
    assert all(s.speed_kmh is not None for s in before)
    bad = before[1].hit_point
    monkeypatch.setattr(shot_list, "possible_hit", lambda p: not np.allclose(p, bad))
    after = run()
    assert after[1].speed_kmh is None and after[1].speed_ci_low_kmh is None and after[1].v0 is None
    assert after[1].shot_type == before[1].shot_type and "人の打てない所" in after[1].note
    assert f"{before[1].speed_kmh:.0f} km/h" in after[1].note
    assert after[1].hit_point is None and after[1].t_land_s == before[1].t_land_s and after[1].land_x_m == before[1].land_x_m
    assert [after[0], after[2]] == [before[0], before[2]]
    # 着地も範囲の外なら、着地の位置も消す（時刻は残す）
    monkeypatch.setattr(shot_list, "possible_hit", lambda p: not np.allclose(p, bad) and p[2] > 0)
    gone = run()[1]
    assert gone.speed_kmh is None and gone.land_x_m is None and gone.land_y_m is None
    assert gone.t_land_s == before[1].t_land_s


def test_simulate_skips_absurd_speeds_quickly():
    """最適化の途中の極端な初速（数十万 m/s）は積分せずに NaN を返す（以前は 1 回の当てはめが何十分もかかった）。"""
    import time

    from smash_speed.physics import simulate

    t0 = time.time()
    pos, vel = simulate(np.array([0.0, 0.0, 2.0]), np.array([4e5, 0.0, 0.0]), 0.0, np.linspace(0, 0.3, 10), PHYS)
    assert time.time() - t0 < 0.5
    assert np.isnan(pos).all() and np.isnan(vel).all()
    pos, _ = simulate(np.array([0.0, 0.0, 2.0]), np.array([90.0, 0.0, 0.0]), 0.0, np.linspace(0, 0.3, 10), PHYS)
    assert np.isfinite(pos).all()


def _track(tid, t, uv, conf=0.9):
    """検出の行（重なりのある形）。"""
    return pd.DataFrame({"frame": np.round(t * 30.0).astype(int), "timestamp": t, "x_px": uv[:, 0], "y_px": uv[:, 1],
                         "visible": 1, "confidence": conf, "track_id": tid})


def test_court_depth_range_finds_points_in_the_court_space():
    flt = TrackFilter()
    inside = CAM.project(np.array([[0.0, 0.0, 2.0], [-6.0, 2.5, 0.5], [5.0, -2.0, 8.0]]))
    lo, hi = court_depth_range(CAM, inside, CFG, flt)
    assert (hi > lo).all() and (lo >= 0).all()
    # 高さ 40 m の点の視線は、コートの空間（高さ 12 m まで）の上を通る
    lo, hi = court_depth_range(CAM, CAM.project(np.array([[0.0, 0.0, 40.0]])), CFG, flt)
    assert not (hi > lo).any()


def test_shuttle_tracks_keep_the_rally_and_drop_clutter():
    """合成ラリーのシャトルは全部残り、止まった物・飛び移る軌道・ゆっくり歩く人・コートの空間の外は落ちる。"""
    rally = make_rally(np.random.default_rng(3), PHYS, n_shots=6, t_start=0.5)
    obs = observe_rally(rally, CAM, 30.0, PHYS, np.random.default_rng(1))
    obs = obs[obs.visible == 1]
    shuttle = _track(0, obs.timestamp.to_numpy(), obs[["x_px", "y_px"]].to_numpy(), conf=0.8)
    shuttle["frame"] = obs.frame.to_numpy()
    t = np.arange(30, 90) / 30.0
    rng = np.random.default_rng(0)
    floor = CAM.project(np.array([[2.0, 1.0, 1.0]]))[0]
    still = _track(1, t, floor + rng.normal(0, 1.0, (len(t), 2)), conf=0.99)
    jump = _track(2, t[:8], np.where(np.arange(8)[:, None] % 2 == 0, floor, floor + [CAM.width * 0.4, 0]), conf=0.99)
    walk = _track(3, t, CAM.project(np.c_[np.linspace(-3, -2, len(t)), np.zeros(len(t)), np.full(len(t), 1.2)]),
                  conf=0.99)
    sky = _track(4, t, CAM.project(np.c_[np.linspace(-10, 10, len(t)), np.zeros(len(t)), np.full(len(t), 40.0)]),
                 conf=0.99)
    for d in (still, jump, walk, sky):
        d["frame"] = obs.frame.iloc[0] + np.arange(len(d))
        d["timestamp"] = obs.timestamp.iloc[0] + np.arange(len(d)) / 30.0
    det = pd.concat([shuttle, still, jump, walk, sky], ignore_index=True)
    tab = track_table(det, CAM, CFG).set_index("track_id")
    assert tab.keep.to_dict() == {0: True, 1: False, 2: False, 3: False, 4: False}
    assert tab.loc[2, "image_speed"] > 1.2 and tab.loc[3, "speed_max_mps"] < 3.0 and tab.loc[4, "inside"] == 0.0
    out, _ = shuttle_tracks(det, CAM, CFG)
    # 1 コマ 1 点で、シャトルの点はすべて残る（ほかの物の確からしさの方が高くても）
    assert out.frame.is_unique and set(out.track_id[out.visible == 1]) == {0}
    assert int(out.visible.sum()) == len(shuttle)


def _tab(rows):
    """``track_table`` の形の表（track_id, n, t_start, t_end, edge_start。すべて keep）。"""
    tab = pd.DataFrame(rows, columns=["track_id", "n", "t_start", "t_end", "edge_start"])
    tab["keep"] = True
    return tab


def test_select_tracks_drops_a_track_overlapping_the_rally():
    """同じ時間に重なった軌道からは、重ならない組で点の数の合計が多いもの（ラリーの続き）を選ぶ。"""
    # 0・1 はラリーのシャトル（打球の前と後）。2 は両方に重なる隣のコートのシャトル。3 は少しだけ重なる続き。
    # 4 はほかと重ならない（短くても残す）
    tab = _tab([(0, 13, 0.0, 0.40, False), (1, 12, 0.47, 0.83, False), (2, 11, 0.17, 0.53, False),
                (3, 10, 0.80, 1.10, False), (4, 5, 2.0, 2.15, False)])
    assert list(select_tracks(tab)) == [True, True, False, True, True]
    # 画面の左右の端から始まった軌道は軽い（点が多くても、重なったラリーの軌道に負ける）
    tab = _tab([(0, 9, 0.0, 0.27, False), (1, 12, 0.03, 0.40, True)])
    assert list(select_tracks(tab)) == [True, False]
    tab = _tab([(0, 9, 0.0, 0.27, False), (1, 12, 0.03, 0.40, False)])
    assert list(select_tracks(tab)) == [False, True]
    # keep でない軌道は選ばない
    tab.loc[1, "keep"] = False
    assert list(select_tracks(tab)) == [True, False]


def test_shuttle_tracks_skip_a_neighbor_track_with_higher_confidence():
    """確からしさの高い隣のコートの軌道が打球の所に重なっても、ラリーの軌道の点が 1 コマ 1 点に残る。"""
    t = np.arange(0, 24) / 30.0
    before = _track(0, t[:12], CAM.project(np.c_[np.linspace(4, -4, 12), np.zeros(12), np.linspace(5, 2.5, 12)]))
    after = _track(1, t[13:], CAM.project(np.c_[np.linspace(-4, 3, 11), np.zeros(11), np.linspace(2.5, 0.5, 11)]))
    W = CAM.width
    left = CAM.project(np.array([[-6.0, -1.0, 2.0]]))[0]
    side = _track(2, t[6:18], np.c_[np.linspace(0.005 * W, 0.12 * W, 12), np.full(12, left[1])], conf=0.99)
    det = pd.concat([before, after, side], ignore_index=True)
    # 合成のカメラでは画面の端がコートの空間の外なので、その条件は外して選び方だけを確かめる
    out, tab = shuttle_tracks(det, CAM, CFG, TrackFilter(min_inside=0.0, min_speed_mps=0.0))
    tab = tab.set_index("track_id")
    assert tab.keep.all() and bool(tab.loc[2, "edge_start"]) and not tab.loc[2, "selected"]
    assert set(out.track_id[out.visible == 1]) == {0, 1} and int(out.visible.sum()) == 23


def test_one_per_frame_prefers_the_more_confident_track():
    t = np.arange(10) / 30.0
    a = _track(0, t, np.c_[np.arange(10) * 10.0, np.zeros(10)], conf=0.5)
    b = _track(1, t[5:], np.c_[np.arange(5) * 10.0, np.ones(5)], conf=0.9)
    out = one_per_frame(pd.concat([a, b], ignore_index=True))
    assert list(out.track_id) == [0] * 5 + [1] * 5
    out = one_per_frame(pd.concat([a, b], ignore_index=True), keep=pd.Series([True] * 10 + [False] * 5))
    assert list(out.track_id) == [0] * 10
    # 点を使わないコマも、見えないコマとして残る
    out = one_per_frame(a, keep=pd.Series([True] * 5 + [False] * 5))
    assert len(out) == 10 and list(out.visible) == [1] * 5 + [0] * 5 and (out.track_id[5:] == -1).all()


@pytest.fixture(scope="module")
def rally_video(tmp_path_factory):
    d = tmp_path_factory.mktemp("rally")
    rally = make_rally(np.random.default_rng(6), PHYS, n_shots=5)
    render_rally_video(rally, CAM, CFG, PHYS, d / "rally.mp4", fps=30.0, pre_s=0.3, audio_path=d / "rally.wav")
    (d / "calibration.json").write_text(json.dumps({"camera": CAM.to_dict()}), encoding="utf-8")
    return d, rally.to_shots(0.3 - rally.t_start, phys=PHYS)


def test_analyze_video_writes_the_shot_list(rally_video, tmp_path):
    d, truth = rally_video
    out = tmp_path / "list"
    msgs = []
    info = analyze_video(ShotListOptions(d / "rally.mp4", d / "calibration.json", out, audio=d / "rally.wav"),
                         CFG, progress=msgs.append)
    for name in (SHOTS_FILE, RALLIES_FILE, DETECTIONS_FILE, SHOT_LIST_FILE):
        assert (out / name).exists()
    shots = read_shots(out / SHOTS_FILE)
    assert len(read_rallies(out / RALLIES_FILE)) == 1
    found = _match(shots, truth)
    assert all(f is not None for f in found)
    assert [f.shot_type for f in found] == [s.shot_type for s in truth]
    for f, s in zip(found, truth):
        # サーブは前の軌道がなく打点の時刻を直せないので、30 fps では大きくずれる（ROADMAP の提案）
        assert f.speed_kmh == pytest.approx(s.speed_kmh, rel=0.35 if s.shot_type == "serve" else 0.12)
        assert f.side == s.side
        assert f.source == "shot_list" and f.confidence is not None
    saved = json.loads((out / SHOT_LIST_FILE).read_text(encoding="utf-8"))
    assert saved["used_audio"] and saved["n_hits"] == len(shots) == info["n_hits"]
    assert sum(v["n"] for v in saved["by_type"].values()) == len(shots)
    assert saved["fps"] == pytest.approx(30.0)
    # 合成の動画にはシャトルしか動く物がないので、軌道は落とされない
    assert saved["n_tracks_kept"] == saved["n_tracks"] >= 1
    assert any("完了" in m for m in msgs) and any("検出中" in m for m in msgs)
    # ラリーの統計と着地点の分布図（C2）
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert stats["n_shots"] == len(shots) and stats["n_rallies"] == 1
    assert stats["rally_shots"]["max"] == len(shots)
    assert (out / "landing.svg").read_text(encoding="utf-8").startswith("<svg")
    # 1 枚のレポート（C3）
    assert "<h2>ラリーの一覧</h2>" in (out / "report.html").read_text(encoding="utf-8")
    assert "recorded_at" in saved
    # 段階ごとの時間（F3）：足すと全体の時間とほぼ同じ
    t = saved["timings_s"]
    assert {"probe", "audio", "shuttle_detect", "shuttle_tracks", "hits", "fit", "write"} <= set(t)
    assert all(v >= 0 for v in t.values())
    assert sum(t.values()) == pytest.approx(saved["elapsed_s"], abs=1.0)


def test_cli_without_audio(rally_video, tmp_path, capsys, monkeypatch):
    """音を使わなくても（軌道だけで打球を見つけて）一覧が出る。``--players`` で選手の位置も出す（D1b）。"""
    d, truth = rally_video
    calls = []

    stand = {"h": (-4.0, 0.5), "o": (4.0, -0.5)}

    def fake_players(video, calib, out_dir, cfg, o, start_s, end_s, capture_fps, progress):
        calls.append((Path(video), Path(out_dir), start_s, end_s))
        # 両側の選手が動かずに立っている players.csv（打つ人の足元は、打った側の選手の位置になる）
        t = np.arange(0, 60, 1 / 30)
        pd.concat([pd.DataFrame({"frame": np.arange(len(t)), "t": t, "side": side, "player": 0, "x": x, "y": y,
                                 "airborne": False}) for side, (x, y) in stand.items()]
                  ).to_csv(Path(out_dir) / "players.csv", index=False)
        return {"n_frames": 10, "coverage": {"h": 1.0, "o": 0.5}, "provider": "CPUExecutionProvider", "detect_s": 0.1}

    monkeypatch.setattr(shot_list, "analyze_players", fake_players)
    # 学習したモデルが置いてある PC でも、合成の動画は今の検出で探す（モデルの既定は test_default_tracknet_*）
    main([str(d / "rally.mp4"), "--calib", str(d / "calibration.json"), "--out", str(tmp_path), "--no-audio",
          "--players", "--baseline-detector"])
    assert json.loads((tmp_path / SHOT_LIST_FILE).read_text(encoding="utf-8"))["detector"] == "baseline"
    saved = json.loads((tmp_path / SHOT_LIST_FILE).read_text(encoding="utf-8"))
    assert not saved["used_audio"] and saved["n_onsets"] is None
    assert calls == [(d / "rally.mp4", tmp_path.resolve(), None, None)]
    assert saved["players"]["coverage"] == {"h": 1.0, "o": 0.5}
    shots = read_shots(tmp_path / SHOTS_FILE)
    found = _match(shots, truth)
    assert sum(f is not None for f in found) >= len(truth) - 1
    # 打つ人の足元（D3）
    sided = [f for f in shots if f.side]
    assert sided and saved["players"]["n_hitters"] == len(sided)
    for f in sided:
        assert (f.hitter_x_m, f.hitter_y_m) == stand[f.side]
    assert "本" in capsys.readouterr().out



def test_cli_doubles_writes_hitters_and_formations(rally_video, tmp_path, monkeypatch):
    """1 側に 2 人の選手がいると、打った人（P1〜P4）・陣形を ``shots.csv`` に入れ、``doubles.json`` とレポートの節を書く（D4）。"""
    from smash_speed.doubles import DOUBLES_FILE, FORMATION_FILE
    from smash_speed.movement import movement_brief, write_movement
    from smash_speed.synth_doubles import truth_players

    d, truth = rally_video
    seen = []
    # h の側は前後（P1 が前）、o の側は横並びで立っている
    stand = {"h0": (-2.0, -0.5), "h1": (-5.0, 0.5), "o0": (3.5, -1.5), "o1": (3.5, 1.5)}

    def fake_players(video, calib, out_dir, cfg, o, start_s, end_s, capture_fps, progress):
        seen.append((o.per_side, o.auto_each_side))
        t = np.arange(0, 20, 1 / 30)
        players = truth_players(t, {k: np.tile(np.array(v), (len(t), 1)) for k, v in stand.items()}, CAM)
        players.to_csv(Path(out_dir) / "players.csv", index=False)
        return {"n_frames": len(t), "coverage": {"h": 1.0, "o": 1.0}, "per_side": {"h": 2, "o": 2},
                "provider": "CPUExecutionProvider", "detect_s": 0.1,
                "movement": movement_brief(write_movement(out_dir, players, cfg.get("court")))}

    monkeypatch.setattr(shot_list, "analyze_players", fake_players)
    # 学習したモデルが置いてある PC でも、合成の動画は今の検出で探す
    main([str(d / "rally.mp4"), "--calib", str(d / "calibration.json"), "--out", str(tmp_path), "--no-audio",
          "--players", "--doubles", "on", "--baseline-detector"])
    assert seen == [(0, True)]
    saved = json.loads((tmp_path / SHOT_LIST_FILE).read_text(encoding="utf-8"))
    assert saved["players"]["doubles_mode"] == "on" and saved["players"]["per_side"] == {"h": 2, "o": 2}
    dbl = saved["players"]["doubles"]
    assert dbl["per_side"] == {"h": 2, "o": 2} and dbl["formation"]["h"]["attack"] == pytest.approx(1.0)
    assert dbl["formation"]["o"]["defence"] == pytest.approx(1.0)
    shots = read_shots(tmp_path / SHOTS_FILE)
    sided = [s for s in shots if s.side]
    assert sided and saved["players"]["n_hitters"] == len(sided) == dbl["hitters"]["n"]
    for s in sided:
        assert s.hitter_id in (("P1", "P2") if s.side == "h" else ("P3", "P4")) and 0.5 <= s.hitter_conf <= 1.0
        assert (s.hitter_x_m, s.hitter_y_m) == stand[{"P1": "h0", "P2": "h1", "P3": "o0", "P4": "o1"}[s.hitter_id]]
        assert (s.formation, s.opp_formation) == (("attack", "defence") if s.side == "h" else ("defence", "attack"))
    assert sum(p["n_shots"] for p in dbl["players"].values()) == len(sided)
    full = json.loads((tmp_path / DOUBLES_FILE).read_text(encoding="utf-8"))
    assert full["hitters"]["n"] == len(sided) and (tmp_path / FORMATION_FILE).exists()
    assert json.loads((tmp_path / "stats.json").read_text(encoding="utf-8"))["doubles"]["per_side"] == {"h": 2, "o": 2}
    assert "<h2>ダブルス</h2>" in (tmp_path / "report.html").read_text(encoding="utf-8")
    # 同じ出力先でシングルスとして解析し直すと、ダブルスのファイルと節は残らない
    monkeypatch.setattr(shot_list, "analyze_players", lambda video, calib, out_dir, cfg, o, *a, **k: (
        pd.read_csv(Path(out_dir) / "players.csv").query("player == 0").to_csv(Path(out_dir) / "players.csv", index=False),
        {"n_frames": 10, "coverage": {"h": 1.0, "o": 1.0}, "per_side": {"h": 1, "o": 1}, "detect_s": 0.1})[1])
    main([str(d / "rally.mp4"), "--calib", str(d / "calibration.json"), "--out", str(tmp_path), "--no-audio",
          "--players", "--doubles", "off", "--baseline-detector"])
    saved = json.loads((tmp_path / SHOT_LIST_FILE).read_text(encoding="utf-8"))
    assert "doubles" not in saved["players"] and not (tmp_path / DOUBLES_FILE).exists()
    assert all(not s.hitter_id and not s.formation for s in read_shots(tmp_path / SHOTS_FILE))
    assert "<h2>ダブルス</h2>" not in (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "doubles" not in json.loads((tmp_path / "stats.json").read_text(encoding="utf-8"))


def test_players_json_has_the_movement_of_this_analysis(rally_video, tmp_path, monkeypatch):
    """``players.json`` の動きのまとめ（1 ラリー平均の移動距離など）は、この解析で決まったラリーで計算した値になる
    （前は、初めての解析では空、同じ出力先での解析し直しでは前の解析のラリーの値になっていた）。"""
    from smash_speed.movement import MOVEMENT_FILE, movement_brief, write_movement
    from smash_speed.shots import Rally, write_rallies

    d, _ = rally_video

    def fake_players(video, calib, out_dir, cfg, o, *a, **k):
        t = np.arange(0, 20, 1 / 30)
        players = pd.concat([pd.DataFrame({"frame": np.arange(len(t)), "t": t, "side": side, "player": 0,
                                           "x": x + np.sin(t), "y": 0.0, "airborne": False})
                             for side, x in (("h", -4.0), ("o", 4.0))])
        players.to_csv(Path(out_dir) / "players.csv", index=False)
        info = {"n_frames": len(t), "coverage": {"h": 1.0, "o": 1.0}, "detect_s": 0.1,
                "movement": movement_brief(write_movement(out_dir, players, cfg.get("court")))}
        (Path(out_dir) / "players.json").write_text(json.dumps({**info, "video": "v"}), encoding="utf-8")
        before.append(info["movement"]["h0"]["rally_mean_distance_m"])
        return info

    before: list[float | None] = []
    monkeypatch.setattr(shot_list, "analyze_players", fake_players)
    got = []
    for k in range(2):
        if k:      # 前の解析のラリーの区切りが、今回と違って残っている
            write_rallies(tmp_path / RALLIES_FILE, [Rally(0, 0.0, 19.0)])
        info = analyze_video(ShotListOptions(d / "rally.mp4", d / "calibration.json", tmp_path, use_audio=False,
                                             players=True, tracknet=None), CFG, progress=lambda m: None)
        saved = json.loads((tmp_path / "players.json").read_text(encoding="utf-8"))
        full = json.loads((tmp_path / MOVEMENT_FILE).read_text(encoding="utf-8"))
        assert saved["movement"] == info["players"]["movement"] == movement_brief(full)
        assert saved["video"] == "v" and saved["detect_s"] == 0.1      # ほかの項目はそのまま
        got.append(saved["movement"]["h0"]["rally_mean_distance_m"])
    assert got[0] is not None and got[0] == got[1]
    assert before[0] is None and before[1] not in (None, got[1])


def test_analyze_video_with_external_detections(rally_video, tmp_path, monkeypatch):
    """自前の検出の代わりに、外の検出 CSV（学習したモデルの検出の形）や学習したモデルを使える（F1b）。

    時刻はコマの番号から付け直すので、CSV の時刻が違っていても（撮影の fps を知らない検出）同じ一覧になる。
    """
    d, truth = rally_video
    ref = analyze_video(ShotListOptions(d / "rally.mp4", d / "calibration.json", tmp_path / "ref", use_audio=False),
                        CFG, progress=lambda m: None)
    det = pd.read_csv(tmp_path / "ref" / DETECTIONS_FILE)
    ext = det[["frame", "timestamp", "x_px", "y_px", "visible", "track_id"]].copy()
    ext["timestamp"] *= 2.0
    ext.to_csv(tmp_path / "ext.csv", index=False)
    monkeypatch.setattr(shot_list, "detect_all", lambda *a, **k: pytest.fail("自前の検出を使った"))
    info = analyze_video(ShotListOptions(d / "rally.mp4", d / "calibration.json", tmp_path / "ext", use_audio=False,
                                         detections=tmp_path / "ext.csv"), CFG, progress=lambda m: None)
    assert info["detector"] == "file" and info["n_hits"] == ref["n_hits"] and info["n_visible"] == ref["n_visible"]
    a, b = read_shots(tmp_path / "ref" / SHOTS_FILE), read_shots(tmp_path / "ext" / SHOTS_FILE)
    assert [s.t_hit_s for s in a] == pytest.approx([s.t_hit_s for s in b])
    assert [s.speed_kmh for s in a] == pytest.approx([s.speed_kmh for s in b], rel=1e-6)
    assert sum(f is not None for f in _match(b, truth)) >= len(truth) - 1

    # 学習したモデル：detect_video が <出力先>/tracknet/detections.csv を書き、それを使う
    calls = []

    def fake_detect(video, ckpt, out_dir, start_s, end_s, threshold, **k):
        calls.append((Path(ckpt).name, threshold))
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        ext.to_csv(Path(out_dir) / "detections.csv", index=False)

    import smash_speed.train.tracknet_train as tt
    monkeypatch.setattr(tt, "detect_video", fake_detect)
    (tmp_path / "model.pt").write_bytes(b"")
    info = analyze_video(ShotListOptions(d / "rally.mp4", d / "calibration.json", tmp_path / "tn", use_audio=False,
                                         tracknet=tmp_path / "model.pt", tracknet_threshold=0.3),
                         CFG, progress=lambda m: None)
    assert calls == [("model.pt", 0.3)]
    assert info["detector"] == "tracknet" and info["tracknet_threshold"] == 0.3 and info["n_hits"] == ref["n_hits"]
    assert Path(info["detections"]) == (tmp_path / "tn" / "tracknet" / "detections.csv").resolve()


def test_default_tracknet_is_used_only_when_the_model_and_torch_are_there(tmp_path, monkeypatch):
    """設定の ``detection.shot_list_model`` は、ファイルがあり torch を動かせるときだけ既定になる（F1c）。"""
    import smash_speed.train.tracknet_train as tt
    from smash_speed.shot_list import choose_tracknet, default_tracknet

    model = tmp_path / "model.pt"
    cfg = {"detection": {"shot_list_model": str(model)}}
    monkeypatch.setattr(tt, "can_predict", lambda *a, **k: True)
    assert default_tracknet(cfg) is None                       # まだ置いていない
    model.write_bytes(b"")
    assert default_tracknet(cfg) == model
    assert default_tracknet({"detection": {"shot_list_model": None}}) is None
    assert default_tracknet({}) is None
    # 指定したモデル・検出 CSV・--baseline-detector が先。既定のモデルのときだけ、失敗したら今の検出に戻す
    assert choose_tracknet(None, None, False, cfg) == (model, True)
    assert choose_tracknet(None, None, True, cfg) == (None, False)
    assert choose_tracknet(tmp_path / "x.pt", None, False, cfg) == (tmp_path / "x.pt", False)
    assert choose_tracknet(None, tmp_path / "d.csv", False, cfg) == (None, False)
    monkeypatch.setattr(tt, "can_predict", lambda *a, **k: False)     # .venv-train がない PC
    assert default_tracknet(cfg) is None and choose_tracknet(None, None, False, cfg) == (None, False)


def test_default_tracknet_falls_back_to_the_baseline_detector(rally_video, tmp_path, monkeypatch):
    """既定のモデルで検出できなかったら（torch が動かないなど）、今の検出で一覧を作り、理由を残す。
    指定したモデルなら止める。"""
    import smash_speed.train.tracknet_train as tt
    from smash_speed.errors import AnalysisError

    d, truth = rally_video

    def broken(*a, **k):
        raise RuntimeError("熱の地図を作れませんでした：DirectML のエラー")

    monkeypatch.setattr(tt, "detect_video", broken)
    (tmp_path / "model.pt").write_bytes(b"")
    o = dict(video=d / "rally.mp4", calib=d / "calibration.json", use_audio=False, tracknet=tmp_path / "model.pt")
    info = analyze_video(ShotListOptions(out_dir=tmp_path / "fb", tracknet_fallback=True, **o), CFG,
                         progress=lambda m: None)
    assert info["detector"] == "baseline" and info["tracknet"] is None and "DirectML" in info["detector_note"]
    assert sum(f is not None for f in _match(read_shots(tmp_path / "fb" / SHOTS_FILE), truth)) >= len(truth) - 1
    with pytest.raises(RuntimeError):
        analyze_video(ShotListOptions(out_dir=tmp_path / "stop", **o), CFG, progress=lambda m: None)
    (tmp_path / "model.pt").unlink()   # ファイルがないときも同じ
    info = analyze_video(ShotListOptions(out_dir=tmp_path / "gone", tracknet_fallback=True, **o), CFG,
                         progress=lambda m: None)
    assert info["detector"] == "baseline" and "見つかりません" in info["detector_note"]
    with pytest.raises(AnalysisError):
        analyze_video(ShotListOptions(out_dir=tmp_path / "gone2", **o), CFG, progress=lambda m: None)


def test_model_that_finds_nothing_tells_to_try_the_ordinary_detector(rally_video, tmp_path, monkeypatch):
    """学習したモデルで何も見つからないとき（合成の動画など）は、印を外すことを画面に出す。今の検出のときは出さない。"""
    from smash_speed import drill, shot_list
    from smash_speed.errors import AnalysisError

    d, _ = rally_video
    empty = tmp_path / "none.csv"
    pd.DataFrame({"frame": np.arange(100), "x_px": np.nan, "y_px": np.nan, "visible": 0}).to_csv(empty, index=False)
    for m in (drill, shot_list):
        monkeypatch.setattr(m, "tracknet_detections", lambda *a, **k: empty)

    def run(name, **how):
        with pytest.raises(AnalysisError) as shots:
            analyze_video(ShotListOptions(d / "rally.mp4", d / "calibration.json", tmp_path / name, use_audio=False, **how),
                          CFG, progress=lambda m: None)
        with pytest.raises(AnalysisError) as hits:
            drill.detect(drill.DrillDetectOptions(d / "rally.mp4", tmp_path / f"{name}_drill", use_audio=False, **how),
                         CFG, progress=lambda m: None)
        return [shot_list.TRY_BASELINE_HINT in e.value.hints for e in (shots, hits)]

    assert run("model", tracknet=tmp_path / "model.pt") == [True, True]
    assert run("csv", detections=empty) == [False, False]


def test_load_detections_checks_columns_and_cuts_the_range(tmp_path):
    from smash_speed.errors import AnalysisError
    from smash_speed.shot_list import load_detections

    class Meta:
        timestamps = np.arange(100) / 30.0

    pd.DataFrame({"frame": [0, 1], "x_px": [1.0, 2.0]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(AnalysisError, match="visible"):
        load_detections(tmp_path / "bad.csv", Meta())
    pd.DataFrame({"frame": np.arange(0, 120, 10), "x_px": 1.0, "y_px": 2.0, "visible": 1}).to_csv(
        tmp_path / "ok.csv", index=False)
    det = load_detections(tmp_path / "ok.csv", Meta(), 0.5, 2.0)
    # 動画にないコマ（100 以上）と区間の外を落とし、時刻はコマの番号から、軌道は 1 本にする
    assert list(det.frame) == [20, 30, 40, 50, 60]
    assert det.timestamp.to_numpy() == pytest.approx(det.frame.to_numpy() / 30.0)
    assert (det.track_id == 0).all() and (det.confidence == 1.0).all()

def test_players_step_does_not_stop_the_shot_list(tmp_path, monkeypatch):
    """人の検出のモデルが取れなくても、ショットの一覧は止めず、理由を残す。"""
    def broken(*a, **k):
        raise OSError("ネットにつながりません")

    monkeypatch.setattr(shot_list, "analyze_players", broken)
    msgs = []
    o = ShotListOptions(tmp_path / "v.mp4", tmp_path / "c.json", tmp_path, players=True)
    assert shot_list.players_step(o, CFG, tmp_path, msgs.append) == {"error": "ネットにつながりません"}
    assert any("選手の位置は出せませんでした" in m for m in msgs)


def test_track_table_drops_a_slow_track_that_hardly_moves():
    """1 秒ほど写っていても少ししか動かない物（手に持って歩くシャトルなど）は落とし、飛んでいるシャトルは残す。"""
    t = np.arange(30) / 30.0
    W = CAM.width
    start = CAM.project(np.array([[-3.0, 0.0, 1.0]]))[0]
    slow = _track(0, t, np.c_[start[0] + np.linspace(0, 0.05 * W, 30), np.full(30, start[1])])
    fly = _track(1, t[:12] + 2.0, CAM.project(np.c_[np.linspace(-4, 0, 12), np.zeros(12), np.linspace(3, 2, 12)]))
    det = pd.concat([slow, fly], ignore_index=True)
    flt = TrackFilter(min_speed_mps=0.0)
    tab = track_table(det, CAM, CFG, flt).set_index("track_id")
    assert not tab.loc[0, "keep"] and tab.loc[1, "keep"]
    flt.min_image_speed = 0.0
    assert track_table(det, CAM, CFG, flt).keep.all()


def test_tracknet_hint_tells_how_to_export_the_onnx_model(tmp_path, monkeypatch):
    """既定のモデルのファイルはあるのに動かせない PC だけ、ONNX に書き出す手順を出す（K1）。"""
    import smash_speed.train.tracknet_train as tt
    from smash_speed.shot_list import tracknet_hint

    model = tmp_path / "model_ft1.pt"
    cfg = {"detection": {"shot_list_model": str(model)}}
    monkeypatch.setattr(tt, "can_predict", lambda *a, **k: False)
    assert tracknet_hint(cfg) is None                          # モデルがなければ何も言わない
    model.write_bytes(b"")
    hint = tracknet_hint(cfg)
    assert "model_ft1.onnx" in hint and "smash_speed.train.onnx_export" in hint and str(model) in hint
    monkeypatch.setattr(tt, "can_predict", lambda *a, **k: True)
    assert tracknet_hint(cfg) is None                          # 動かせるなら要らない
    assert tracknet_hint({}) is None
