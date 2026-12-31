"""印のないスローモーションの見分け（slow_motion.py）：合成の基礎打ちを遅く延ばして確かめる。"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from smash_speed.camera import look_at
from smash_speed.config import load_config
from smash_speed.physics import PhysicsParams
from smash_speed.slow_motion import (APEX_MIN_N_COURT, CENTER_M, GRAVITY_NORMAL, GRAVITY_SLOW, GRAVITY_SLOW_MPS, SLOW_MPS,
                                     SLOW_P90, apex_accels, apex_gravity, camera_px_per_m, camera_px_per_m_up,
                                     person_height_px, seen_center, shuttle_speeds, slow_motion_warning,
                                     warn_if_slow)
from smash_speed.synth_drill import DrillOptions, make_drill_scene, observe_drill
from smash_speed.synth_rally import named_rally_camera


@pytest.fixture(scope="module")
def scenes():
    """240 fps で見た合成の基礎打ち（シャトルだけ。1 コマ 1 点）と、画面の幅。"""
    cfg = load_config()
    ph = PhysicsParams.from_config(cfg)
    cam = named_rally_camera("oblique", cfg)
    out = {}
    for k, kind in enumerate(("drive", "push_receive", "smash")):
        o = DrillOptions(n_streaks=3, streak_hits=(5, 7), pause_s=(2.0, 3.0))
        ob = observe_drill(make_drill_scene(np.random.default_rng([k, 11]), ph, kind, o), cam, 240.0,
                           np.random.default_rng([k, 12]), o)
        d = ob.det
        d = d[(d.visible > 0) & (d.source == "shuttle")] if "source" in d else d[d.visible > 0]
        out[kind] = d.drop_duplicates("frame")
    return out, cam.width


def _slowed(det: pd.DataFrame, factor: int) -> pd.DataFrame:
    """240 fps のコマをそのまま、``factor`` 倍に延ばした時刻で並べる。"""
    return det.assign(timestamp=det.timestamp * factor)


def _every(det: pd.DataFrame, n: int) -> pd.DataFrame:
    d = det[det.frame % n == 0]
    return d.assign(frame=d.frame // n)


def test_normal_videos_are_not_called_slow(scenes):
    dets, w = scenes
    for det in dets.values():
        for d in (det, _every(det, 4), _every(det, 8)):       # 240・60・30 fps
            assert slow_motion_warning(d, w) is None


def test_slowed_videos_are_noticed(scenes):
    dets, w = scenes
    for kind in ("drive", "push_receive"):                       # 240 fps → 30 fps（近くから撮ったスマッシュは境目に近い）
        assert "スローモーション" in slow_motion_warning(_slowed(dets[kind], 8), w)


def test_noise_and_still_things_are_not_measured():
    rng = np.random.default_rng(0)
    n = 2000
    det = pd.DataFrame({"frame": np.arange(n), "timestamp": np.arange(n) / 30, "visible": 1,
                        "x_px": 500 + rng.normal(0, 2, n), "y_px": 300 + rng.normal(0, 2, n)})
    assert len(shuttle_speeds(det, 1920)) == 0 and slow_motion_warning(det, 1920) is None
    assert slow_motion_warning(pd.concat([det, det]), 1920) is None               # 1 コマに 2 点ある検出では決めない


def test_warning_is_added_once_and_not_when_fps_is_given(scenes):
    dets, w = scenes
    said = []
    slow = _slowed(dets["drive"], 8)
    meta = SimpleNamespace(time_scale=1.0, width=w, warnings=[])
    warn_if_slow(slow, meta, said.append)
    warn_if_slow(slow, meta, said.append)
    assert len(meta.warnings) == 1 and len(said) == 1 and said[0].startswith("[注意]")
    meta = SimpleNamespace(time_scale=0.125, width=w, warnings=[])
    warn_if_slow(slow, meta, said.append)
    assert not meta.warnings and len(said) == 1


@pytest.fixture(scope="module")
def oblique():
    return named_rally_camera("oblique", load_config())


def test_court_scale_notices_slowed_videos_from_a_close_camera(scenes, oblique):
    # 近くから撮った 4 倍（240 fps のコマを 60 fps で書き出したもの）は、画面の幅で割った速さだけではふつうの動画と重なる
    dets, w = scenes
    s = camera_px_per_m(oblique)
    for det in dets.values():
        assert "スローモーション" in slow_motion_warning(_slowed(det, 4), w, px_per_m=s)
        for d in (det, _every(det, 4), _every(det, 8)):       # ふつうの 240・60・30 fps は知らせない
            assert slow_motion_warning(d, w, px_per_m=s) is None
    assert slow_motion_warning(_slowed(dets["smash"], 4), w) is None          # 縮尺がないと見分けられない


def test_court_scale_alone_decides_for_a_far_corner_camera():
    # 遠い角のカメラのふつうのプッシュ（120 fps）は、画面の幅で割った速さでは線を下回るが、縮尺で割れば 7 m/s 以上ある（S28）
    cfg = load_config()
    cam = named_rally_camera("corner", cfg)
    o = DrillOptions(n_streaks=3, streak_hits=(5, 7), pause_s=(2.0, 3.0))
    ob = observe_drill(make_drill_scene(np.random.default_rng([1, 11, 8]), PhysicsParams.from_config(cfg), "push_receive", o),
                       cam, 240.0, np.random.default_rng([1, 12, 8]), o)
    det = ob.det
    det = det[(det.visible > 0) & (det.source == "shuttle")].drop_duplicates("frame")
    s = camera_px_per_m(cam)
    normal = _every(det, 2)                                      # 120 fps
    assert np.percentile(shuttle_speeds(normal, cam.width), 90) < SLOW_P90
    assert slow_motion_warning(normal, cam.width) is not None        # 縮尺がないと、まちがって知らせる
    assert slow_motion_warning(normal, cam.width, px_per_m=s) is None
    assert "スローモーション" in slow_motion_warning(_slowed(normal, 4), cam.width, px_per_m=s)   # 4 倍（120 → 30 fps）は知らせる


def test_court_gravity_notices_a_slowed_fast_drill(oblique):
    # 近くから撮ったスマッシュの受けの練習を 4 倍（120 → 30 fps）に延ばすと、縮尺で割った速さは線を少し上回るが、
    # 頂点の加速度は上向きの縮尺で割って 2 m/s² ほど（ふつうは 9.8 前後）なので知らせる（S36）
    cfg = load_config()
    o = DrillOptions(n_streaks=3, streak_hits=(5, 7), pause_s=(2.0, 3.0))
    ob = observe_drill(make_drill_scene(np.random.default_rng([2, 11, 4]), PhysicsParams.from_config(cfg), "smash_receive", o),
                       oblique, 240.0, np.random.default_rng([2, 12, 4]), o)
    det = ob.det
    det = det[(det.visible > 0) & (det.source == "shuttle")].drop_duplicates("frame")
    s, up = camera_px_per_m(oblique), camera_px_per_m_up(oblique)
    slow = _slowed(_every(det, 2), 4)
    assert np.percentile(shuttle_speeds(slow, oblique.width), 90) * oblique.width / s >= SLOW_MPS
    assert slow_motion_warning(slow, oblique.width, px_per_m=s) is None                  # 速さの線だけでは見逃す
    assert len(apex_accels(slow, oblique.width)) >= APEX_MIN_N_COURT
    assert np.median(apex_accels(slow, oblique.width)) / up < GRAVITY_SLOW_MPS
    assert "スローモーション" in slow_motion_warning(slow, oblique.width, px_per_m=s, px_per_m_up=up)
    for d in (det, _every(det, 2), _every(det, 8)):                    # ふつうの 240・120・30 fps は知らせない
        assert slow_motion_warning(d, oblique.width, px_per_m=s, px_per_m_up=up) is None
        assert np.median(apex_accels(d, oblique.width)) / up > 2 * GRAVITY_SLOW_MPS
    said = []
    meta = SimpleNamespace(time_scale=1.0, width=oblique.width, warnings=[])
    warn_if_slow(slow, meta, said.append, s, up)
    assert len(meta.warnings) == 1


def test_camera_beside_the_net_does_not_call_normal_play_slow():
    # ネットのすぐ横から片側のコートを撮ると、コートの中央は画面の端のとても近い所になる。そこの縮尺で割ると、
    # 遠い所のふつうのシャトルが遅く見えて、スローモーションと言っていた
    cfg = load_config()
    cam = look_at((0.5, -4.25, 0.95), (-3.5, 0.0, 1.4), f=2600.0, width=3840, height=2160)
    seen = seen_center(cam)
    assert seen[0] < -2.0 and seen[2] == CENTER_M[2]
    for n in ("side", "corner"):                                                   # 全部写っていればコートの中央のまま
        assert np.allclose(seen_center(named_rally_camera(n, cfg)), CENTER_M)
    # コートの奥で、幅の向きに 9 m/s で行き来する球（上下は重さだけ、1 本 0.5 秒）
    fps, rows = 30.0, []
    for i in range(24):
        t = np.arange(15) / fps
        y = (1 if i % 2 else -1) * (9.0 * t - 2.1)
        uv = cam.project(np.column_stack([np.full(15, -4.5), y, 1.5 + 2.4 * t - 4.905 * t ** 2]))
        rows += [(i * 20 + k, (i * 20 + k) / fps, u, v, 1) for k, (u, v) in enumerate(uv)]
    det = pd.DataFrame(rows, columns=["frame", "timestamp", "x_px", "y_px", "visible"])
    s, up = camera_px_per_m(cam), camera_px_per_m_up(cam)
    assert slow_motion_warning(det, cam.width, px_per_m=s, px_per_m_up=up) is None
    assert slow_motion_warning(_slowed(det, 4), cam.width, px_per_m=s, px_per_m_up=up) is not None


def test_apex_accels_measure_gravity_of_a_lob():
    # 頂点のある放物線（下向き 1,000 px/s²、揺れ 1 px）を 120 fps で見る。4 倍に延ばすと 1/16 だが、揺れの分が残って 1/16 までは下がらない
    rng = np.random.default_rng(3)
    parts = []
    for k in range(6):
        t = np.arange(0, 1.2, 1 / 120)
        parts.append(pd.DataFrame({"frame": 1000 * k + np.arange(len(t)), "timestamp": 10.0 * k + t, "visible": 1,
                                   "x_px": 300 + 400 * t + rng.normal(0, 1, len(t)),
                                   "y_px": 800 - 600 * t + 500 * t ** 2 + rng.normal(0, 1, len(t))}))
    det = pd.concat(parts, ignore_index=True)
    a = apex_accels(det, 1920)
    assert len(a) >= 6 and np.median(a) == pytest.approx(1000.0, rel=0.05)
    assert 1000.0 / 16 <= np.median(apex_accels(_slowed(det, 4), 1920)) < 1000.0 / 5
    # 打ち返した所（まっすぐ来てまっすぐ戻る）は頂点に数えない
    t = np.arange(0, 1.2, 1 / 120)
    v = pd.DataFrame({"frame": np.arange(len(t)), "timestamp": t, "visible": 1, "x_px": 300 + 400 * t,
                      "y_px": 300 + 500 * np.abs(t - 0.6) + rng.normal(0, 1, len(t))})
    assert len(apex_accels(v, 1920)) == 0
    assert apex_gravity(det, 1920, 200.0) == pytest.approx(5.0, rel=0.05)
    assert apex_gravity(det.iloc[:150], 1920, 200.0) is None                    # 頂点が少ない
    assert len(apex_accels(pd.concat([det, det]), 1920)) == 0                    # 1 コマに 2 点ある検出では測らない


def test_gravity_stops_the_width_line_for_a_far_corner_camera():
    # 遠い角のカメラのふつうのプッシュ（120 fps）は、画面の幅の線ではまちがって知らせるが、頂点の加速度は人の高さの 5 倍以上ある（S32）
    cfg = load_config()
    cam = named_rally_camera("corner", cfg)
    o = DrillOptions(n_streaks=3, streak_hits=(5, 7), pause_s=(2.0, 3.0))
    ob = observe_drill(make_drill_scene(np.random.default_rng([1, 11, 8]), PhysicsParams.from_config(cfg), "push_receive", o),
                       cam, 240.0, np.random.default_rng([1, 12, 8]), o)
    det = ob.det
    det = det[(det.visible > 0) & (det.source == "shuttle")].drop_duplicates("frame")
    raw = ob.players.drop(columns=["side"])
    frames = np.unique(raw.frame)
    h = person_height_px(raw[raw.frame.isin(frames[np.linspace(0, len(frames) - 1, 24).astype(int)])], cam.height)
    normal = _every(det, 2)                                      # 120 fps
    assert slow_motion_warning(normal, cam.width) is not None
    assert apex_gravity(normal, cam.width, h) >= GRAVITY_NORMAL
    assert slow_motion_warning(normal, cam.width, person_px=h) is None
    for d in (_slowed(normal, 4), _slowed(det, 4), _slowed(det, 8)):         # 4 倍（120 → 30・240 → 60 fps）・8 倍は知らせる
        assert apex_gravity(d, cam.width, h) < GRAVITY_SLOW
        assert "スローモーション" in slow_motion_warning(d, cam.width, person_px=h)


def test_drill_detect_uses_the_width_line_alone_when_no_people_are_found(monkeypatch, scenes):
    from smash_speed import drill

    dets, w = scenes
    monkeypatch.setattr(drill, "sample_video_people", lambda *a, **k: None)
    meta = SimpleNamespace(width=w, height=1080, warnings=[])
    assert drill.check_slow_with_people(_slowed(dets["drive"], 8), meta, progress=lambda m: None) and meta.warnings
    meta = SimpleNamespace(width=w, height=1080, warnings=[])
    assert not drill.check_slow_with_people(_slowed(dets["smash"], 4), meta, progress=lambda m: None) and not meta.warnings


def test_court_scale_is_smaller_from_farther_and_foreshortened_views():
    cfg = load_config()
    s = {n: camera_px_per_m(named_rally_camera(n, cfg)) for n in ("oblique", "side", "corner")}
    assert s["oblique"] > s["side"] > s["corner"] > 0


def _boxes(frames, h, x0=100.0, score=0.9):
    return pd.DataFrame({"frame": frames, "x0": x0, "x1": x0 + h / 3, "y0": 900.0 - h, "y1": 900.0, "score": score})


def test_person_height_uses_frames_with_both_people():
    # 手前の人（600 px）は半分のコマで画面の外。外のコマで奥の人（200 px）を 1 番目に数えると低く出る（S29）
    people = pd.concat([_boxes(np.arange(0, 100, 2), 600.0), _boxes(np.arange(100), 200.0, x0=1500.0),
                        _boxes(np.arange(100), 500.0, score=0.1),                  # スコアの低い枠
                        _boxes(np.arange(100), 30.0, x0=1800.0)])                  # 遠くの小さな人（画像の高さの 4% 未満）
    assert person_height_px(people, 1080) == pytest.approx(400.0)
    assert person_height_px(_boxes(np.arange(100), 200.0), 1080) == pytest.approx(200.0)     # 1 人だけ
    assert person_height_px(_boxes(np.arange(3), 200.0), 1080) is None                         # コマが少ない
    assert person_height_px(pd.DataFrame(columns=["frame", "x0", "y0", "x1", "y1"]), 1080) is None


def test_people_size_without_sides_notices_a_close_slowed_video(oblique):
    # 近くから撮ったプッシュの 4 倍は画面の幅では見逃すが、どちらの人かを分けない人の枠の高さで割ると知らせる。ふつうは知らせない
    cfg = load_config()
    o = DrillOptions(n_streaks=3, streak_hits=(5, 7), pause_s=(2.0, 3.0))
    ob = observe_drill(make_drill_scene(np.random.default_rng([1, 11, 1]), PhysicsParams.from_config(cfg), "push_receive", o),
                       oblique, 240.0, np.random.default_rng([1, 12, 1]), o)
    det = ob.det
    det = det[(det.visible > 0) & (det.source == "shuttle")].drop_duplicates("frame")
    raw = ob.players.drop(columns=["side"])
    frames = np.unique(raw.frame)
    h = person_height_px(raw[raw.frame.isin(frames[np.linspace(0, len(frames) - 1, 24).astype(int)])], oblique.height)
    assert h is not None
    w = oblique.width
    assert slow_motion_warning(_slowed(det, 4), w) is None
    assert "スローモーション" in slow_motion_warning(_slowed(det, 4), w, person_px=h)
    for d in (det, _every(det, 4), _every(det, 8)):
        assert slow_motion_warning(d, w, person_px=h) is None


def test_drill_detect_checks_people_only_when_it_can_matter(monkeypatch, scenes):
    from smash_speed import drill

    dets, w = scenes
    calls = []

    def fake(meta, start_s=None, end_s=None, n=drill.SLOW_PEOPLE_FRAMES):
        calls.append(n)
        return _boxes(np.arange(30), 0.8 * meta.height)          # 画面の高さの 8 割の人

    monkeypatch.setattr(drill, "sample_video_people", fake)
    meta = SimpleNamespace(width=w, height=1080, warnings=[])
    slow = _slowed(dets["smash"], 4)
    assert drill.check_slow_with_people(slow, meta, progress=lambda m: None)
    assert drill.check_slow_with_people(slow, meta, progress=lambda m: None) is False   # 2 回は足さない
    assert len(meta.warnings) == 1 and len(calls) == 2
    meta = SimpleNamespace(width=w, height=1080, warnings=[])
    assert not drill.check_slow_with_people(dets["smash"], meta, progress=lambda m: None) and not meta.warnings
    # 画面の幅で知らせるときも人を探して確かめる（S32）。画面いっぱいの人で割っても遅いと言えないときは、人を探さない
    n = len(calls)
    assert drill.check_slow_with_people(_slowed(dets["drive"], 8), SimpleNamespace(width=w, height=1080, warnings=[]),
                                        progress=lambda m: None)
    assert len(calls) == n + 1
    assert not drill.check_slow_with_people(dets["drive"], SimpleNamespace(width=w, height=100, warnings=[]),
                                            progress=lambda m: None)
    assert len(calls) == n + 1
