"""印のないスローモーションの見分け（slow_motion.py）：合成の基礎打ちを遅く延ばして確かめる。"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from smash_speed.config import load_config
from smash_speed.physics import PhysicsParams
from smash_speed.slow_motion import (SLOW_P90, camera_px_per_m, person_height_px, shuttle_speeds, slow_motion_warning,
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
    # 画面の幅で知らせるときと、画面いっぱいの人で割っても速すぎるときは、人を探さない
    n = len(calls)
    assert drill.check_slow_with_people(_slowed(dets["drive"], 8), SimpleNamespace(width=w, height=1080, warnings=[]),
                                        progress=lambda m: None)
    assert not drill.check_slow_with_people(dets["drive"], SimpleNamespace(width=w, height=100, warnings=[]),
                                            progress=lambda m: None)
    assert len(calls) == n
