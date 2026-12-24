"""動画を行き来しても、選んだ所が消えない・混ざらない（N9）。"""

import numpy as np
import pytest

from smash_speed.video_io import VideoMeta
from smash_speed.webapp import server


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(server, "S", server.Session())
    monkeypatch.setattr(server, "TASKS", {})
    server.S.state = {"out_root": str(tmp_path / "out"), "keep": 1}

    def fake(path, fps=None):
        return VideoMeta(path=str(path), width=64, height=36, fps_meta=30.0, capture_fps=fps or 30.0, time_scale=30.0 / (fps or 30.0),
                         n_frames=3, duration_s=0.1, rotation_deg=0, is_vfr=False, has_audio=True,
                         timestamps=np.array([0.0, 1 / 30, 2 / 30]), tags={})

    monkeypatch.setattr(server, "probe", fake)
    for n in "ABC":
        (tmp_path / f"{n}.mp4").write_bytes(n.encode())
    return server.app.test_client()


def _open(client, p, **kw):
    r = client.post("/api/video", json={"path": str(p), **kw}).get_json()
    assert r["ok"], r
    return r


def test_choices_come_back_with_the_video(client, tmp_path):
    a, b = tmp_path / "A.mp4", tmp_path / "B.mp4"
    _open(client, a)
    cal = tmp_path / "ほかの場所.json"
    cal.write_text("{}", encoding="utf-8")
    mine = {"start": 1.5, "end": 2.5, "hitter": {"x": 1, "y": -5}, "landing": {"x": 0, "y": 5}, "draft_points": {"p": [1, 2]},
            "impact_method": "manual", "impact_time": 1.7, "calib": str(cal), "calib_video": str(a)}
    client.post("/api/state", json=mine)
    s = _open(client, b)["state"]
    assert s["start"] is None and s["hitter"] is None and s["draft_points"] == {}
    assert not s["impact_method"] and s["impact_time"] is None              # 前の動画の打点の時刻で解析しない
    assert s["calib"].endswith("B_calibration.json") and s["keep"] == 1
    s = _open(client, a)["state"]
    assert {k: s[k] for k in mine} == mine
    cal.unlink()                                                            # 消えたコート合わせは使わない
    _open(client, b)
    assert _open(client, a)["state"]["calib"].endswith("A_calibration.json")


def test_true_capture_fps_of_a_slow_motion_video_is_kept(client, tmp_path, monkeypatch):
    """スロー動画に入れた「実際の撮影 fps」は、その動画だけに使い、戻ってきたときとまとめて解析でも使う（忘れると速さがずれる）。"""
    a, b = tmp_path / "A.mp4", tmp_path / "B.mp4"
    _open(client, a)
    assert _open(client, a, capture_fps=240)["meta"]["capture_fps"] == 240
    assert _open(client, b)["meta"]["capture_fps"] == 30
    assert _open(client, a)["meta"]["capture_fps"] == 240
    _open(client, b)
    started = []
    monkeypatch.setattr(server, "start_task", lambda title, cmds, **kw: started.append(cmds) or server.Task(title, []))
    assert client.post("/api/run/queue", json={"paths": [str(a), str(b)]}).get_json()["ok"]
    runs = [c for c in started[0] if "-c" not in c[1:2]]
    assert runs[0][-2:] == ["--capture-fps", "240.0"] and "--capture-fps" not in runs[1]
    _open(client, a)
    assert _open(client, a, capture_fps=None)["meta"]["capture_fps"] == 30   # 空にして「反映する」
    _open(client, b)
    assert _open(client, a)["meta"]["capture_fps"] == 30


def test_a_broken_memory_file_is_ignored(client, tmp_path):
    server._videos_file().write_text("[1]", encoding="utf-8")
    assert _open(client, tmp_path / "A.mp4")["state"]["start"] is None
    client.post("/api/state", json={"start": 3.0})
    _open(client, tmp_path / "B.mp4")
    assert _open(client, tmp_path / "A.mp4")["state"]["start"] == 3.0
