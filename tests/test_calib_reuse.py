"""同じカメラ位置で撮った、ほかの動画のコート合わせを見つけるテスト（N43）。"""

import json

import cv2
import numpy as np
import pytest

from smash_speed.calibration import landmark_table
from smash_speed.calibration.io import save_calibration
from smash_speed.calibration.reuse import find_reusable
from smash_speed.calibration.solve import calibrate
from smash_speed.camera import look_at
from smash_speed.config import load_config
from tests.test_snap import _court_image

W, H = 1920, 1080


def _camera(dx=0.0, turn=0.0):
    """コートの横から見たカメラ。``dx`` [m] だけ横に置き、``turn`` [m] だけ横を向く。"""
    return look_at(np.array([0.5 + dx, -8.5, 2.6]), np.array([0.3 + turn, 0.0, 0.6]), 1250.0, W, H)


def _image(cam):
    X = np.array([[-6.7, 3.05], [6.7, 3.05], [3.0, -1.0], [-3.0, -1.0]])
    Hm = cv2.getPerspectiveTransform(X.astype(np.float32), cam.project(np.c_[X, np.zeros(4)]).astype(np.float32))
    return _court_image(Hm.astype(float))


def _save(path, cam, video="A.mp4", scale=1.0, noise=0.0):
    table = landmark_table(load_config())
    uv = {n: cam.project(np.asarray(p, float)[None])[0] for n, p in table.items() if (np.asarray(p) - cam.center) @ cam.R[2] > 0.5}
    names = [n for n, p in uv.items() if 0 < p[0] < W and 0 < p[1] < H]
    rng = np.random.default_rng(0)
    pts = np.array([uv[n] for n in names]) * scale + rng.normal(0, 1, (len(names), 2)) * noise
    res = calibrate(names, np.array([table[n] for n in names]), pts, int(W * scale), int(H * scale))
    save_calibration(res, path, video=video, extra={"view": {"theta": 0}})
    return path


def test_finds_the_calibration_made_from_the_same_place(tmp_path):
    same = _save(tmp_path / "same_calibration.json", _camera(), "same.mp4", scale=0.5)        # 大きさが半分の動画で作った合わせ
    moved = _save(tmp_path / "moved_calibration.json", _camera(dx=0.6), "moved.mp4")
    turned = _save(tmp_path / "turned_calibration.json", _camera(turn=0.4), "turned.mp4")
    (tmp_path / "broken_calibration.json").write_text("{", encoding="utf-8")
    img = _image(_camera())
    got = find_reusable(img, [moved, tmp_path / "broken_calibration.json", turned, same])
    assert got and got["video"] == "same.mp4" and got["lines"] >= 4 and got["off_px"] < 2 and got["view"] == {"theta": 0}
    # 点は、この画像の大きさに直してある
    n = "back_corner_h_p"
    X = landmark_table(load_config())[n]
    assert got["points"][n] == pytest.approx(_camera().project(np.asarray(X, float)[None])[0], abs=1.0)
    assert find_reusable(img, [moved, turned]) is None                                       # 動かしたカメラの合わせは出さない


def _video(path, img):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for _ in range(3):
        w.write(img)
    w.release()
    return path


def test_background_of_the_source_video_decides_when_it_can_be_read(tmp_path):
    """ラインの多い体育館では、違う位置の合わせのラインも偶然に重なる。合わせを作った動画があれば、背景が重なるかで決める。"""
    img = _image(_camera())
    wall = np.random.default_rng(1).integers(0, 255, (18, 96, 3), np.uint8)
    here, other = img.copy(), img.copy()
    here[:360] = cv2.resize(wall, (W, 360), interpolation=cv2.INTER_NEAREST)
    other[:360] = here[:360, ::-1]
    same = _save(tmp_path / "a_calibration.json", _camera(), str(_video(tmp_path / "a.mp4", here)))
    far = _save(tmp_path / "b_calibration.json", _camera(), str(_video(tmp_path / "b.mp4", np.roll(other, 200, axis=1))))
    assert find_reusable(here, [far]) is None                     # ラインは全部重なるが、背景が違う
    got = find_reusable(here, [far, same])
    assert got["by"] == "background" and got["path"] == str(same) and got["off_px"] < 3
    moved = _save(tmp_path / "c_calibration.json", _camera(), "D:/old/a.mp4")
    assert find_reusable(here, [moved], tmp_path)["by"] == "background"       # 動画を今の動画と同じフォルダに移していても見つける
    assert find_reusable(here, [moved])["by"] == "lines"                      # 動画がなければ、ラインで決める


def test_screen_offers_only_a_matching_calibration(tmp_path, monkeypatch):
    from smash_speed.webapp import server

    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(server, "S", server.Session())
    server.S.state = {"out_root": str(out)}
    client = server.app.test_client()
    v = tmp_path / "new.mp4"
    w = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    img = _image(_camera())
    for _ in range(5):
        w.write(img)
    w.release()
    assert client.post("/api/video", json={"path": str(v)}).get_json()["ok"]
    assert client.post("/api/calib/reusable", json={"frame": 2}).get_json() == {"ok": True, "found": None, "tried": 0}
    _save(out / "moved_calibration.json", _camera(dx=0.6), "moved.mp4")
    r = client.post("/api/calib/reusable", json={"frame": 2}).get_json()
    assert r["found"] is None and r["tried"] == 1
    _save(out / "same_calibration.json", _camera(), "D:/v/same.mp4")
    r = client.post("/api/calib/reusable", json={"frame": 2}).get_json()
    assert r["found"]["name"] == "same.mp4"
    assert client.post("/api/calib/solve", json={"points": r["found"]["points"], "hints": r["found"]["hints"]}).get_json()["rmse"] < 2
    # 自分の合わせは候補にしない
    d = json.loads((out / "same_calibration.json").read_text(encoding="utf-8"))
    (out / "same_calibration.json").unlink()
    (out / "new_calibration.json").write_text(json.dumps(d), encoding="utf-8")
    assert client.post("/api/calib/reusable", json={"frame": 2}).get_json()["found"] is None
    server.S.cap.release()
