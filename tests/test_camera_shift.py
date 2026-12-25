"""解析する区間の途中でカメラが動いたかの判定（camera_shift.py）。"""

import json

import cv2
import numpy as np
import pytest

from smash_speed.calibration.io import frame_time_for
from smash_speed.camera_shift import _features, camera_moved, check_camera, frame_shift, moved_span, moved_text, sample_times
from smash_speed.video_io import probe

W, H = 640, 360


def _hall(seed=0):
    """動かない背景（体育館の壁や床の代わりの模様）。端を余分に持たせておく。"""
    rng = np.random.default_rng(seed)
    img = np.full((H + 200, W + 200, 3), 120, np.uint8)
    for _ in range(260):
        x, y = rng.integers(0, W + 180), rng.integers(0, H + 180)
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(6, 50)), int(y + rng.integers(6, 40))),
                      tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    return img


def _view(hall, dx=0, dy=0, person=None):
    v = hall[100 + dy:100 + dy + H, 100 + dx:100 + dx + W].copy()
    if person is not None:
        cv2.rectangle(v, (person, 120), (person + 60, 300), (20, 20, 200), -1)
    return v


def _video(path, moves, fps=10):
    hall, w = _hall(), cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    for k, (dx, dy) in enumerate(moves):
        w.write(_view(hall, dx, dy, person=(7 * k) % 500))
    w.release()
    return path


def test_shift_is_measured_and_a_moving_person_is_ignored():
    hall = _hall()
    a = _features(_view(hall, person=80))
    assert frame_shift(a, _features(_view(hall, person=400)), H / W) < 0.002
    assert frame_shift(a, _features(_view(hall, 30, 0, person=400)), H / W) == pytest.approx(30 / W, abs=0.003)
    assert frame_shift(a, _features(np.zeros((H, W, 3), np.uint8)), H / W) is None                # 真っ暗なコマは判定しない


def test_moved_span():
    t = [0.0, 30.0, 60.0, 90.0, 120.0]
    assert moved_span(t, [0.0, 0.001, 0.002, 0.001, 0.0]) is None
    assert moved_span(t, [0.0, 0.0, 0.0, 0.0, 0.3]) is None                                   # 録画を止めるときの揺れ
    assert moved_span(t, [0.0, 0.0, 0.2, 0.0, 0.0]) is None                                   # 1 コマだけ
    m = moved_span(t, [0.0, 0.001, None, 0.05, 0.05])
    assert (m["after_s"], m["before_s"], m["until_s"], m["shift"]) == (30.0, 90.0, None, 0.05)
    assert "30〜90 秒の間" in moved_text(m) and "5.0%" in moved_text(m)
    m = moved_span(t, [0.04, 0.04, 0.0, 0.0, 0.0])                                          # コート合わせが、動いた後のコマのとき
    assert m["after_s"] is None and m["until_s"] == 60.0 and "30 秒" not in moved_text(m)
    assert len(sample_times(0, 5)) == 5 and len(sample_times(0, 3600)) == 20


def test_check_camera_on_a_video(tmp_path):
    still = _video(tmp_path / "still.mp4", [(0, 0)] * 60)
    moved = _video(tmp_path / "moved.mp4", [(0, 0)] * 40 + [(40, 10)] * 20)
    calib = tmp_path / "calib.json"
    calib.write_text(json.dumps({"video": "C:/どこか/moved.mp4", "frame_time_s": 5.0}), encoding="utf-8")
    assert check_camera(probe(still), calib) is None
    m = check_camera(probe(moved), calib)           # 5 秒のコマで合わせたので、ずれているのは始めの方
    assert m["after_s"] is None and 3.5 < m["until_s"] < 5.0 and "カメラが動いています" in m["text"]
    calib.write_text(json.dumps({"video": "別の動画.mp4", "frame_time_s": 5.0}), encoding="utf-8")
    assert check_camera(probe(moved), calib)["until_s"] is None                                # 別の動画の合わせなら、始めのコマと比べる
    m = camera_moved(moved, [0.0, 1.0, 2.0, 3.0, 4.5, 5.5])
    assert (m["after_s"], m["before_s"]) == (3.0, 4.5) and m["shift"] == pytest.approx(np.hypot(40, 10) / W, abs=0.005)


def test_capture_fps_entered_after_the_calibration(tmp_path):
    """スロー動画の撮影 fps を後で入れても、合わせたコマの時刻を読みちがえない（動いた所の知らせが逆にならない）。"""
    video = _video(tmp_path / "slow.mp4", [(0, 0)] * 40 + [(40, 10)] * 20)
    plain = probe(video)
    slow = probe(video, 2 * plain.fps_meta)                                  # 実時間は再生の半分
    calib = tmp_path / "calib.json"
    for data in ({"time_scale": 1.0}, {}):                                   # 書いていない前の版の合わせは、始めのコマと比べる
        calib.write_text(json.dumps({"video": "slow.mp4", "frame_time_s": 2.6, **data}), encoding="utf-8")
        m = check_camera(slow, calib)
        assert m["until_s"] is None and m["after_s"] <= 2.0 <= m["before_s"]
    assert frame_time_for({"frame_time_s": 2.6, "time_scale": 1.0}, slow) == pytest.approx(1.3)
    assert frame_time_for({"frame_time_s": 1.3, "time_scale": 0.5}, plain) == pytest.approx(2.6)
    assert frame_time_for({"frame_time_s": 2.6}, slow) is None and frame_time_for({"frame_time_s": 2.6}, plain) == 2.6
