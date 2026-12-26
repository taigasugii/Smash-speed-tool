"""いちばん速いスマッシュを探す（一括解析）のテスト。"""

import json

import cv2
import numpy as np
import pytest

from smash_speed import batch
from smash_speed.batch import (BatchOptions, Candidate, _back_extrapolate, analyze_selected, find_candidates,
                               load_candidates, save_candidates, select_candidates, strong_onsets)
from smash_speed.config import load_config
from smash_speed.shots import read_shots, side_of
from smash_speed.validate import make_synthetic_session


def test_strong_onsets_keeps_fast_exchanges_apart():
    ons = [(1.00, 100.0), (1.03, 40.0), (1.15, 80.0), (2.0, 10.0), (3.0, 60.0)]
    got = strong_onsets(ons, min_strength=0.25, merge_s=0.08)
    # 反響（0.03 s 後）はまとめるが、0.15 s 後の返球は別の候補として残す。弱すぎる音は除く
    assert [t for t, _ in got] == [1.00, 1.15, 3.0]


def test_back_extrapolate_decelerating_track():
    # 1 コマごとに移動量が 0.6 倍になる軌道を、2 コマ前まで戻す
    steps = 100 * 0.6 ** np.arange(5)
    x = np.r_[0, np.cumsum(steps)][1:] + 0.0
    t = np.arange(len(x)) / 30.0 + 2 / 30.0
    uv = np.column_stack([x, np.zeros_like(x)])
    u0, n = _back_extrapolate(t, uv, 0.0)
    assert n == pytest.approx(2.0)
    # 最初の点の 1 コマ前の移動は 60 / 0.6 = 100、その前は 100 / 0.6
    assert u0[0] == pytest.approx(x[0] - 100 - 100 / 0.6, abs=1e-6)


def test_shots_with_an_unreliable_rough_speed_are_added_to_the_top():
    """だいたいの初速が決まらなかった球は、本当に速いことがあるので、上位の数とは別に選ぶ（確かな球を押し出さない）。"""
    def c(i, kmh, **k):
        return Candidate(i, float(i), 1.0, 0.0, 1.0, **{"status": "ok", "rough_kmh": kmh, "rough_rms_px": 1.0, **k})
    cands = [c(i, 200.0 + i, smash_like=True) for i in range(10)]
    cands += [c(i, 600.0 + i, doubtful=True, too_fast=True) for i in range(10, 12)]
    cands += [c(i, 300.0 + i, smash_like=True, redone=True) for i in range(12, 16)]
    cands += [c(20, 612.0, doubtful=True), c(21, 90.0), c(22, 612.0, too_fast=True, status="fit_failed")]
    ranked = select_candidates(cands, 8)
    assert [x.id for x in ranked] == [15, 14, 13, 12, *range(9, -1, -1)]
    assert [x.id for x in cands if x.selected] == [*range(2, 10), 10, 11, 14, 15]    # 足すのは速い順に MAX_UNSURE 個まで
    assert batch.MAX_UNSURE == 4
    for x in cands:
        x.selected = False
    select_candidates(cands[8:], 8)                       # 確かな球が少なければ、空いた分も使う（合わせて 12 個まで）
    assert sum(x.selected for x in cands) == 8
    for x in cands:
        x.selected = False
    select_candidates(cands, 0)
    assert not any(x.selected for x in cands)


def _smash(eye=(-7.8, -5.3, 1.0), target=(0.0, 0.0, 1.7), f=840.0, v0=(95.0, 4.0, -14.0)):
    """（カメラ、設定、軌道の画面上の位置を返す関数、本当の初速 [km/h]）。"""
    from smash_speed.camera import look_at
    from smash_speed.physics import PhysicsParams, simulate_until_ground

    cfg = load_config()
    cam = look_at(np.array(eye), np.array(target), f, 1920, 1080)      # 既定は角の低い所（実動画に多い位置）
    v0 = np.array(v0)
    tr = simulate_until_ground(np.array([-4.0, 0.0, 2.5]), v0, 0.0, PhysicsParams.from_config(cfg), n_dense=2000)
    def uv(t):
        return cam.project(np.column_stack([np.interp(t, tr["t"], tr["pos"][:, k]) for k in range(3)]))
    return cam, cfg, uv, float(np.linalg.norm(v0) * 3.6), float(tr["t"][-1])


@pytest.mark.parametrize("fps, late, blind", [(240, 0.05, False), (30, 0.05, False), (30, 0.2, True)])
def test_blind_time_after_the_hit_does_not_depend_on_fps(fps, late, blind):
    """打ってから写るまでの長さは時間で見る（240 fps の 12 コマは 0.05 秒で、怪しくない）。軌道を選ぶときだけは、コマ数も見る。"""
    cam, cfg, uv, _, t_end = _smash((-10.0, -4.0, 3.0), (0.0, 0.0, 1.0), 1500.0, (60.0, 0.0, -8.0))
    t = np.arange(late, t_end, 1 / fps)
    r = batch.rough_estimate(t, uv(t), 0.02, cam, cfg)
    assert r["status"] == "ok" and ("写っていません" in r["note"]) == blind
    assert r["late"] == (blind or fps == 240)
    assert not (r["too_fast"] and r["smash_like"])


def test_rough_speed_ignores_the_track_after_the_shot():
    """打ち返された後までつながった軌道は、後ろを切って当てはめ直す。合っている軌道はそのまま。"""
    cam, cfg, uv, _, t_end = _smash()
    t = np.arange(0.01, t_end, 1 / 60)
    good, back = uv(t), uv(t)[::-1][1:]
    onset = float(np.linalg.norm(cam.center - np.array([-4.0, 0.0, 2.5]))) / 343.0
    r = batch.rough_estimate(t, good, onset, cam, cfg)
    assert batch._trimmed_estimate(r, t, good, onset, cam, cfg) is r
    tt, uu = np.concatenate([t, t[-1] + np.arange(1, len(back) + 1) / 60]), np.vstack([good, back])
    bad = batch.rough_estimate(tt, uu, onset, cam, cfg)
    assert bad["doubtful"] and not bad["smash_like"]
    fixed = batch._trimmed_estimate(bad, tt, uu, onset, cam, cfg)
    assert fixed["redone"] and fixed["smash_like"] and fixed["rough_kmh"] == pytest.approx(r["rough_kmh"], rel=0.15)


def test_short_track_is_searched_in_the_images():
    """数コマしかつながらず遅く見えた速い球は、画像から探し直す。シャトルが写っていなければ元のまま。"""
    cam, cfg, uv, kmh, t_end = _smash()
    rng = np.random.default_rng(0)
    base = rng.normal(110, 2, (540, 960))
    def frames(draw):
        out = []
        for k in range(-3, 22):
            t, img = k / 30 + 0.01, (base + rng.normal(0, 1, base.shape)).clip(0, 255).astype(np.uint8)
            if draw and 0 < t < t_end:
                p = uv(np.linspace(t - 0.002, t + 0.002, 5)) / 2
                cv2.polylines(img, [p.round().astype(np.int32)], False, 245, 3)
            out.append((k + 3, t, img))
        return out
    r = {"status": "ok", "t_impact": 0.0, "rough_kmh": 46.0, "rough_rms_px": 3.0, "n_frames": 4, "doubtful": False, "note": "",
         "smash_like": False, "too_fast": False, "hitter": {"x": -4.3, "y": 0.0}, "landing": {"x": -1.0, "y": 0.5}}
    got = batch._short_track_estimate(r, frames(True), 0.5, cam, cfg)
    assert got["redone"] and got["smash_like"] and got["rough_kmh"] == pytest.approx(kmh, rel=0.3)
    assert got["landing"]["x"] > 0
    assert batch._short_track_estimate(r, frames(False), 0.5, cam, cfg) is r
    for keep in ({"n_frames": 12}, {"rough_kmh": 260.0}, {"rough_kmh": 600.0, "too_fast": True, "doubtful": True}, {"status": "no_track"}):
        q = {**r, **keep}
        assert batch._short_track_estimate(q, frames(True), 0.5, cam, cfg) is q


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    cfg = load_config()
    cfg["synthetic"]["camera"].update(width=960, height=540, f_px=750.0)
    d = tmp_path_factory.mktemp("batch")
    info = make_synthetic_session(cfg, d, speed=75.0, fps=120.0)
    return cfg, d, info


def test_find_and_analyze_on_synthetic_video(session, tmp_path):
    cfg, d, info = session
    o = BatchOptions(video=d / "synthetic.mp4", calib=d / "calibration.json", out_dir=tmp_path / "b",
                     audio=d / "synthetic.wav")
    cands = find_candidates(o, cfg, progress=lambda m: None)
    ok = [c for c in cands if c.status == "ok"]
    assert len(ok) == 1
    c = ok[0]
    assert c.t_onset == pytest.approx(info["t_impact_video_s"], abs=0.05)
    # だいたいの初速（打つ人・着地点は推定）。この合成動画のカメラはコートの横から浅い角度で見ているので、
    # 打点の高さを決め打ちした奥行きがずれやすく、大まかにしか合わない（2 倍以内）。打つ人は 2.5 m 以内
    assert 0.5 * 270 < c.rough_kmh < 2.0 * 270
    assert np.hypot(c.hitter["x"] - info["hitter_xy"][0], c.hitter["y"] - info["hitter_xy"][1]) < 2.5
    assert c.thumb and (tmp_path / "b" / c.thumb).exists()
    c.selected = True  # だいたいの初速が速すぎると「推定が怪しい」になり、最初は選ばれない。利用者が選ぶ
    # 確認した値（正しい打つ人・着地点）で詳しく解析すると ±5%
    c.hitter = {"x": info["hitter_xy"][0], "y": info["hitter_xy"][1]}
    c.landing = {"x": info["landing_xy"][0], "y": info["landing_xy"][1]}
    c.confirmed = True
    save_candidates(tmp_path / "b", cands)
    analyze_selected(tmp_path / "b", cfg, overlay=False, progress=lambda m: None)
    back, _ = load_candidates(tmp_path / "b")
    r = [x for x in back if x.id == c.id][0].result
    assert r["kmh"] == pytest.approx(75.0 * 3.6, rel=0.05) and r["confirmed"]
    assert (tmp_path / "b" / "ranking.csv").exists()
    # 同じ結果がショットの形（shots.csv）でも出る
    shot, = read_shots(tmp_path / "b" / "shots.csv")
    assert shot.shot_type == "smash" and shot.speed_kmh == pytest.approx(r["kmh"])
    assert shot.side == side_of(info["hitter_xy"][0]) and shot.hit_z_m is not None and shot.land_x_m is not None
    json.loads((tmp_path / "b" / "candidates.json").read_text(encoding="utf-8"))  # NaN を含まない


def test_stopping_a_new_search_keeps_the_old_candidates(session, tmp_path):
    """候補の探し直しを途中で止めても、前の一覧の写真とシャトルの位置は書きかわらない。終われば入れかわる。"""
    cfg, d, _ = session
    out = tmp_path / "b"
    o = BatchOptions(video=d / "synthetic.mp4", calib=d / "calibration.json", out_dir=out, audio=d / "synthetic.wav")
    c, = [c for c in find_candidates(o, cfg, progress=lambda m: None) if c.status == "ok"]
    files = [out / c.thumb, out / c.detections]
    for f in files:
        f.write_text("前の回", encoding="utf-8")

    def stop(m: str) -> None:
        if "km/h" in m:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        find_candidates(o, cfg, progress=stop)
    assert all(f.read_text(encoding="utf-8") == "前の回" for f in files)
    find_candidates(o, cfg, progress=lambda m: None)
    assert all(f.read_bytes() != "前の回".encode() for f in files)
    assert not [f for f in (out / "_new").rglob("*") if f.is_file()]


def test_probe_ignores_discarded_packets(monkeypatch, tmp_path):
    """iPhone の動画の先頭にある、表示しないパケット（flags に D）を時刻に含めない。"""
    from smash_speed import video_io

    def fake(cmd):
        if "packet=pts_time,flags" in cmd:
            pk = [(-0.2, "KD_"), (-0.1, "_D_"), (-1 / 30, "_D_")] + [(k / 30, "___") for k in range(10)]
            return {"packets": [{"pts_time": str(t), "flags": f} for t, f in pk]}
        return {"streams": [{"codec_type": "video", "width": 1920, "height": 1080, "avg_frame_rate": "30/1",
                             "start_time": "0.000000"}, {"codec_type": "audio"}], "format": {"duration": "0.33"}}

    monkeypatch.setattr(video_io, "_run_json", fake)
    monkeypatch.setattr(video_io, "find_tool", lambda name, cfg=None: name)
    f = tmp_path / "v.mov"
    f.write_bytes(b"")
    m = video_io.probe(f)
    assert m.n_frames == 10 and m.timestamps[0] == 0.0 and m.timestamps[3] == pytest.approx(0.1)


class _FakePeople:
    """合成動画の打つ人（と相手）が、決まった足元に立っているように枠を返す人の検出。"""

    def __init__(self, camera, feet):
        self.camera = camera
        self.feet = [np.array([x, y], float) for x, y in feet]

    def detect(self, img):
        s = img.shape[1] / self.camera.width
        rows = []
        for xy in self.feet:
            foot, head = self.camera.project(np.array([[*xy, 0.0], [*xy, 1.7]]))
            hgt = foot[1] - head[1]
            rows.append([foot[0] - 0.2 * hgt, head[1], foot[0] + 0.2 * hgt, foot[1], 0.9])
        return np.array(rows) * np.array([s, s, s, s, 1.0])


def test_find_candidates_takes_the_hitter_from_players(session, tmp_path, monkeypatch):
    """``players=True`` では、打つ人の足元の初めの値を、打点に近い選手の足元にする（D3b）。"""
    from smash_speed import players
    from smash_speed.calibration.io import load_calibration

    cfg, d, info = session
    camera, _ = load_calibration(d / "calibration.json")
    hx, hy = info["hitter_xy"]
    opponent = (-np.sign(hx) * 4.0, 0.5)
    monkeypatch.setattr(players, "ensure_model", lambda *a, **k: "yolox_s.onnx")
    monkeypatch.setattr(players, "PersonDetector", lambda *a, **k: _FakePeople(camera, [(hx, hy), opponent]))
    o = BatchOptions(video=d / "synthetic.mp4", calib=d / "calibration.json", out_dir=tmp_path / "b",
                     audio=d / "synthetic.wav", players=True)
    cands = find_candidates(o, cfg, progress=lambda m: None)
    c, = [c for c in cands if c.status == "ok"]
    assert c.hitter_source == "players"
    assert np.hypot(c.hitter["x"] - hx, c.hitter["y"] - hy) < 0.05   # 大まかな推定（2.5 m 以内）より近い
    assert c.hitter_rough is not None and c.hitter_rough != c.hitter
    back, binfo = load_candidates(tmp_path / "b")
    assert back[c.id - 1].hitter_source == "players" and binfo["players"]["n_hitters"] == 1


def test_find_candidates_keeps_the_rough_hitter_when_players_fail(session, tmp_path, monkeypatch):
    """人の検出が動かないときは、候補探しを止めずに大まかな推定のまま残す。"""
    from smash_speed import players

    cfg, d, info = session

    def broken(*a, **k):
        raise RuntimeError("モデルを取れません")

    monkeypatch.setattr(players, "ensure_model", broken)
    o = BatchOptions(video=d / "synthetic.mp4", calib=d / "calibration.json", out_dir=tmp_path / "b",
                     audio=d / "synthetic.wav", players=True)
    cands = find_candidates(o, cfg, progress=lambda m: None)
    c, = [c for c in cands if c.status == "ok"]
    assert c.hitter_source == "" and c.hitter_rough is None and c.hitter is not None
    _, binfo = load_candidates(tmp_path / "b")
    assert "モデル" in binfo["players"]["error"]


def test_no_hitter_note_says_why_the_hitter_was_not_taken():
    import pandas as pd

    from smash_speed.batch import _no_hitter_note
    from smash_speed.hitter import HitterEstimate, HitterOptions

    o = HitterOptions()
    pl = pd.DataFrame({"t": [0.0, 0.1, 0.2], "side": ["h", "h", "o"], "player": [0, 0, 1],
                       "x": [-5.0, -3.0, 4.0], "y": [0.0, 0.0, 0.0]})
    assert "選手が見つからない" in _no_hitter_note(pl.iloc[:0], 0.1, "h", None, o)
    assert "足元がない" in _no_hitter_note(pl, 2.0, "h", None, o)
    assert "2 コマ" in _no_hitter_note(pl, 0.1, "h", None, o)
    amb = HitterEstimate(-5.0, 0.0, "h", 0, 3, False, 0.1, ambiguous=True)
    assert "2 人" in _no_hitter_note(pl, 0.1, "h", amb, o)


def test_real_video_check_retracks_the_baseline_hitters(session, tmp_path):
    """品質チェックの実動画の基準の打つ人の足元を、選手の追跡の足元に置き換える（D3d）。"""
    import importlib.util
    from pathlib import Path

    from smash_speed.calibration.io import load_calibration

    p = Path(__file__).resolve().parents[1] / "agent" / "checks" / "check_real_videos.py"
    spec = importlib.util.spec_from_file_location("check_real_videos", p)
    chk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chk)
    cfg, d, info = session
    camera, _ = load_calibration(d / "calibration.json")
    hx, hy = info["hitter_xy"]
    rough = {"x": hx + 1.0, "y": hy - 0.8}
    t = info["t_impact_video_s"]
    cand = {"id": 1, "t_onset": t, "strength": 1.0, "start_s": t - 0.3, "end_s": t + 1.0, "hitter": dict(rough),
            "landing": {"x": 5.0, "y": 0.0}, "confirmed": False, "kmh": 250.0}
    calib = json.loads((d / "calibration.json").read_text(encoding="utf-8"))
    entry = {"name": "S", "capture_fps": None, "calibration": calib,
             "candidates": [cand, {**cand, "id": 2, "hitter": {"x": -6.0, "y": 1.0}, "confirmed": True}]}
    det = _FakePeople(camera, [(hx, hy), (-np.sign(hx) * 4.0, 0.5)])
    assert chk.retrack_hitters(entry, d / "synthetic.mp4", cfg, det, tmp_path / "w") == 1
    c, confirmed = entry["candidates"]
    assert c["hitter_source"] == "players" and c["hitter_rough"] == rough and "hitter_note" not in c
    assert np.hypot(c["hitter"]["x"] - hx, c["hitter"]["y"] - hy) < 0.05
    # 確認済みの足元は変えない
    assert confirmed["hitter"] == {"x": -6.0, "y": 1.0} and confirmed["hitter_source"] == ""
    assert confirmed["hitter_note"]
    # 2 回目も元の大まかな推定（hitter_rough）から選び、hitter_rough は書き換えない
    chk.retrack_hitters(entry, d / "synthetic.mp4", cfg, det, tmp_path / "w2")
    assert entry["candidates"][0]["hitter_rough"] == rough


def _two_players(t_s=(0.9, 1.0, 1.1)):
    """手前（h。画像の左下の大きな枠）と奥（o。右上の小さな枠）の選手。"""
    import pandas as pd

    rows = []
    for t in t_s:
        rows.append({"t": t, "frame": int(round(t * 30)), "side": "h", "player": 0, "x": -5.0, "y": 0.0,
                     "x0": 400.0, "y0": 800.0, "x1": 700.0, "y1": 1600.0})
        rows.append({"t": t, "frame": int(round(t * 30)), "side": "o", "player": 1, "x": 5.0, "y": 0.0,
                     "x0": 2600.0, "y0": 600.0, "x1": 2750.0, "y1": 950.0})
    return pd.DataFrame(rows)


def _track(points, t0=1.0, fps=30.0):
    import pandas as pd

    return pd.DataFrame({"timestamp": t0 + np.arange(len(points)) / fps, "x_px": [p[0] for p in points],
                         "y_px": [p[1] for p in points], "visible": 1})


def test_shuttle_side_takes_the_player_next_to_the_shuttle_after_the_hit():
    from smash_speed.batch import shuttle_side

    pl = _two_players()
    # 手前の選手の頭の上から、奥へ速く飛ぶ（3 点目からは奥の選手の近く）。最初の 2 点で手前
    near_h = _track([(650, 760), (1200, 760), (2400, 700), (2650, 700)])
    assert shuttle_side(pl, near_h, 1.0) == "h"
    near_o = _track([(2700, 580), (2300, 640), (900, 800)])
    assert shuttle_side(pl, near_o, 1.0) == "o"
    # 両側から（枠の高さを単位に）同じくらいの所・軌道がない・打った後に見えていないなら決めない
    assert shuttle_side(pl, _track([(2020, 800), (2025, 800)]), 1.0) == ""
    assert shuttle_side(pl, None, 1.0) == ""
    assert shuttle_side(pl, near_h, 0.5) == ""


def test_candidate_hitters_use_the_shuttle_side_over_the_rough_side(monkeypatch):
    """大まかな推定の打点が逆の側（o）でも、打った直後のシャトルが手前の選手の近くなら手前の選手（IMG_5109 4.34 s）。"""
    import pandas as pd

    import smash_speed.players as players
    from smash_speed.batch import Candidate, candidate_hitters

    pl = _two_players(np.arange(0.0, 2.01, 1 / 30))
    monkeypatch.setattr(players, "detect_in_windows", lambda *a, **k: (pd.DataFrame(), pd.Series(dtype=float)))
    monkeypatch.setattr(players, "track_between", lambda *a, **k: pl)
    c = Candidate(id=1, t_onset=1.0, strength=1.0, start_s=0.5, end_s=2.0, status="ok", t_impact=1.0,
                  hitter={"x": 3.7, "y": -1.0})
    track = _track([(650, 760), (1200, 760), (2400, 700)])
    for shuttle, want in (({1: track}, -5.0), (None, 5.0)):
        cc = Candidate(**{**c.__dict__, "hitter": dict(c.hitter)})
        assert candidate_hitters([cc], None, None, {}, None, progress=lambda s: None, shuttle=shuttle) == 1
        assert cc.hitter["x"] == want


def test_edits_during_the_analysis_are_kept(tmp_path, monkeypatch):
    """詳しい解析の間に画面で直した内容は、解析が結果を書いても消えない。解析中の候補を直したら、その結果は直す前の値になる（N36）。"""
    from smash_speed import pipeline
    from smash_speed.batch import Candidate

    spot = {"x": 1.0, "y": 2.0}
    save_candidates(tmp_path, [Candidate(id=k, t_onset=float(k), strength=1.0, start_s=k - 0.3, end_s=k + 1.0, status="ok",
                                         hitter=dict(spot), landing=dict(spot), selected=k < 3) for k in (1, 2, 3)],
                    {"video": "v.mp4", "calib": "c.json"})
    used = {}

    def fake(o, cfg):
        used[o.name] = o.landing_xy
        if len(used) == 1:                       # 1 個目の解析の間に、画面で 3 個とも直す
            cands, _ = load_candidates(tmp_path)
            for c in cands:
                c.landing = {"x": 5.0, "y": 2.0}
                c.confirmed = True
            save_candidates(tmp_path, cands)
        return {"speed_initial_kmh": 200.0, "speed_initial_ci_low_kmh": 190.0, "speed_initial_ci_high_kmh": 210.0,
                "rms_px": 1.0, "n_frames_used": 9, "impact_method": "audio"}

    monkeypatch.setattr(pipeline, "analyze", fake)
    monkeypatch.setattr("smash_speed.shots.export_batch", lambda *a, **k: None)
    analyze_selected(tmp_path, load_config(), progress=lambda m: None)
    a, b, c = load_candidates(tmp_path)[0]
    assert all(x.confirmed and x.landing["x"] == 5.0 for x in (a, b, c))
    assert a.result["stale"] and "stale" not in b.result and c.result is None
    assert list(used.values()) == [(1.0, 2.0), (5.0, 2.0)]       # 2 個目は直した値で解析する
