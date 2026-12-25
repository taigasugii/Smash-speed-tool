"""コート合わせの画面の「人を消した画像」のテスト。"""

import cv2
import numpy as np
import pytest

W, H = 320, 180


def _write(path, moving_camera: bool) -> None:
    """模様のある床の前を、白い四角（人の代わり）が左から右へ横切る動画（10 秒）。"""
    rng = np.random.default_rng(0)
    big = cv2.resize(rng.integers(0, 120, (24, 60, 3), dtype=np.uint8), (W * 2, H), interpolation=cv2.INTER_CUBIC)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for i in range(300):
        dx = i if moving_camera else 0
        f = big[:, dx:dx + W].copy()
        x = int(i / 300 * (W - 30))
        f[60:140, x:x + 30] = 255
        vw.write(f)
    vw.release()


@pytest.fixture()
def web(tmp_path, monkeypatch):
    from smash_speed.webapp import server

    monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(server, "S", server.Session())
    server.S.state = {"out_root": str(tmp_path / "out")}
    client = server.app.test_client()

    def open_video(moving_camera=False):
        p = tmp_path / f"v{int(moving_camera)}.mp4"
        _write(p, moving_camera)
        assert client.post("/api/video", json={"path": str(p)}).get_json()["ok"]
        return client

    return server, open_video


def _image(client, bg_id, w=0):
    r = client.get(f"/api/calib/background_image?id={bg_id}&w={w}")
    return cv2.imdecode(np.frombuffer(r.data, np.uint8), cv2.IMREAD_COLOR) if r.status_code == 200 else None


def test_background_removes_moving_person(web):
    server, open_video = web
    client = open_video()
    r = client.post("/api/calib/background", json={"frame": 150}).get_json()
    assert r["ok"] and r["n"] >= 5 and r["frame"] == 150 and r["time"] == pytest.approx(5.0, abs=0.05)
    img = _image(client, r["id"])
    assert img.shape == (H, W, 3) and img[60:140].max() < 200          # 白い四角が消えている
    assert _image(client, r["id"], w=160).shape == (90, 160, 3)
    assert client.post("/api/calib/background", json={"frame": 150}).get_json()["id"] == r["id"]   # 作り直さない

    # 自動で合わせるときは、見ている方の画像を使う
    used = server._calib_image({"background": r["id"], "frame": 150})
    assert used.max() < 200
    assert server._calib_image({"background": None, "frame": 150}).max() > 230
    assert server._calib_image({"background": "古い画像", "frame": 150}).max() > 230


def test_background_is_refused_when_camera_moves(web):
    _, open_video = web
    r = open_video(moving_camera=True).post("/api/calib/background", json={"frame": 150}).get_json()
    assert not r["ok"] and "カメラが動いている" in r["error"]


def test_background_belongs_to_the_open_video(web):
    _, open_video = web
    client = open_video()
    old = client.post("/api/calib/background", json={"frame": 150}).get_json()["id"]
    open_video(moving_camera=True)
    assert _image(client, old) is None
