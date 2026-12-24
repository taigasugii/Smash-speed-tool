"""コマの画像：動画を切り替えたら前の動画のコマを出さない・前のコマへ速く戻れる。"""

import cv2
import numpy as np
import pytest

from smash_speed.webapp import server


def _video(path, n=40, base=0):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for i in range(n):
        w.write(np.full((48, 64, 3), base + 5 * i, np.uint8))
    w.release()
    return path


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(server, "S", server.Session())
    server.S.state = {"out_root": str(tmp_path / "out")}
    yield server.app.test_client()
    if server.S.cap is not None:
        server.S.cap.release()


def _open(client, p):
    r = client.post("/api/video", json={"path": str(p)}).get_json()
    assert r["ok"], r
    return r["meta"]["tag"]


def _level(client, i, tag=None):
    r = client.get("/api/frame", query_string={"i": i, "w": 64, **({"v": tag} if tag else {})})
    assert r.status_code == 200
    return float(cv2.imdecode(np.frombuffer(r.data, np.uint8), 0).mean())


def test_frames_of_the_previous_video_are_never_shown(client, tmp_path):
    """番地に動画の印が付くので、ブラウザは前の動画のコマを使い回さない。古い印の番地には、今の動画のコマを返さない。"""
    a, b = _video(tmp_path / "a.mp4"), _video(tmp_path / "b.mp4", base=40)
    ta = _open(client, a)
    va = _level(client, 3, ta)
    tb = _open(client, b)
    assert ta != tb and abs(_level(client, 3, tb) - va) > 20
    assert client.get("/api/frame", query_string={"i": 3, "v": ta}).status_code == 404
    assert _open(client, a) == ta                               # 同じ動画なら同じ印（取っておいた画像が使える）


def test_stepping_back_reads_the_right_frames_once(client, tmp_path, monkeypatch):
    _open(client, _video(tmp_path / "a.mp4"))
    seeks = []
    real = server.seek_read
    monkeypatch.setattr(server, "seek_read", lambda cap, meta, i: seeks.append(i) or real(cap, meta, i))
    got = [_level(client, i) for i in range(30, 3, -1)]
    assert len(seeks) <= 4                                      # 1 コマごとに読む位置を決め直さない
    assert got == pytest.approx([5 * i for i in range(30, 3, -1)], abs=3)
    assert _level(client, 31) == pytest.approx(155, abs=3) and _level(client, 0) == pytest.approx(0, abs=3)


def test_skipping_ahead_reads_on_without_seeking(client, tmp_path, monkeypatch):
    """再生でコマが飛んでも、読む位置を決め直さずに先へ進む（決め直すと 4K で 1 回 0.3 秒かかり、遅れたままになる）（N42）。"""
    _open(client, _video(tmp_path / "a.mp4"))
    assert _level(client, 2) == pytest.approx(10, abs=3)
    monkeypatch.setattr(server, "seek_read", lambda *a: pytest.fail("読む位置を決め直した"))
    for i in (5, 6, 14, 30):
        assert _level(client, i) == pytest.approx(5 * i, abs=3)


def test_every_frame_url_has_the_video_tag():
    from pathlib import Path

    static = Path(server.__file__).parent / "static"
    for p in static.glob("*.js"):
        for line in p.read_text(encoding="utf-8").splitlines():
            assert "/api/frame?" not in line or "&v=" in line, (p.name, line)
