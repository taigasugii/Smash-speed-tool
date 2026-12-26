"""モデルが作った「仮の合わせ」を画面で確かめて、人のコート合わせにする所のテスト。"""

import json

import numpy as np
import pytest

from smash_speed.calibration import calibrate, landmark_table, load_calibration, save_calibration
from smash_speed.calibration.io import (accept_provisional, agent_calibration_path, calib_hints, find_calibration,
                                        human_calibration_path, provisional_fields)
from smash_speed.calibration.solve import net_top_curve
from smash_speed.camera import Camera

NAMES = ["back_corner_o_n", "back_corner_o_p", "long_service_o_n", "long_service_o_p", "short_service_side_o_n",
         "short_service_side_o_p", "short_service_center_o", "back_singles_o_n", "back_singles_o_p"]


@pytest.fixture()
def web(tmp_path, monkeypatch):
    """合成の動画を開いた GUI。仮の合わせは、動画の正しいカメラから作る（主点を中央からずらし、ネットの帯の点も入れる）。"""
    from smash_speed.config import load_config
    from smash_speed.validate import make_synthetic_session
    from smash_speed.webapp import server

    cfg = load_config()
    cfg["synthetic"]["camera"].update(width=640, height=360, f_px=500.0)
    d = tmp_path / "web"
    make_synthetic_session(cfg, d, speed=60.0, fps=60.0)
    monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(server, "S", server.Session())
    out = tmp_path / "out"
    server.S.state = {"out_root": str(out)}
    client = server.app.test_client()
    video = str(d / "synthetic.mp4")

    cam0, _ = load_calibration(d / "calibration.json")
    cam = Camera(cam0.f, 250.0, 180.0, 640, 360, cam0.rvec, cam0.tvec)
    table = landmark_table(cfg)
    world = np.array([table[n] for n in NAMES])
    band = cam.project(net_top_curve(7))
    res = calibrate(NAMES, world, cam.project(world), 640, 360, net_band=band, principal_point=(250.0, 180.0))
    agent = agent_calibration_path(out, "synthetic")
    save_calibration(res, agent, video="synthetic.mp4", frame_time_s=0.2,
                     fields={"provisional": True, "label": "仮の合わせ", "note": "メモ",
                             "net_band": {"image_px": band.tolist(), "error_px": res.net_band_px.tolist()}})
    assert client.post("/api/video", json={"path": video}).get_json()["ok"]
    return client, out, agent, cam


def test_calibrate_uses_principal_point(web):
    """主点を渡すと、画面の端を切ってある動画でも正しいカメラに戻る（渡さないと合わない）。"""
    _, _, agent, cam = web
    got, data = load_calibration(agent)
    assert np.allclose(got.center, cam.center, atol=0.02) and got.f == pytest.approx(cam.f, rel=5e-3)
    assert data["rmse_px"] < 0.05
    h = calib_hints(data, scale=2.0)
    assert h["principal_point"] == [500.0, 360.0] and len(h["net_band"]) == 7
    table_pts = np.array([q["world_m"] for q in data["points"]]), np.array([q["image_px"] for q in data["points"]])
    centred = calibrate(NAMES, *table_pts, 640, 360)
    assert np.linalg.norm(centred.camera.center - cam.center) > 0.1


def test_provisional_is_shown_but_not_used_until_accepted(web):
    client, out, agent, cam = web
    human = human_calibration_path(out, "synthetic")
    r = client.get("/api/calib/provisional").get_json()["provisional"]
    assert r["n_points"] == len(NAMES) and r["overlay"] and not r["human_exists"] and r["note"] == "メモ"
    h = client.get("/api/home").get_json()
    assert h["provisional"] and not h["calibrated"] and h["next"] == "calib"
    assert not human.exists()                                    # 見ただけでは保存しない

    a = client.post("/api/calib/accept_provisional", json={}).get_json()
    assert a["ok"] and a["calib"]["accepted"] and a["path"] == str(human)
    got, data = load_calibration(human)
    assert np.allclose(got.center, load_calibration(agent)[0].center)       # カメラは仮の合わせのまま
    assert find_calibration(out, "synthetic") == (human, False)
    assert not provisional_fields(human)["calib_provisional"] and "label" not in data
    h = client.get("/api/home").get_json()
    assert h["calibrated"] and not h["provisional"] and h["next"] == "shots"
    assert json.loads(agent.read_text(encoding="utf-8"))["provisional"]      # 元の仮の合わせは残る


def test_accept_does_not_overwrite_human_calibration_without_asking(web):
    client, out, agent, _ = web
    human = human_calibration_path(out, "synthetic")
    human.write_text('{"mine": 1}', encoding="utf-8")
    r = client.post("/api/calib/accept_provisional", json={})
    assert r.status_code == 409 and r.get_json()["exists"]
    assert human.read_text(encoding="utf-8") == '{"mine": 1}'
    with pytest.raises(FileExistsError):
        accept_provisional(agent, human)
    assert client.post("/api/calib/accept_provisional", json={"overwrite": True}).get_json()["ok"]
    assert len(json.loads(human.read_text(encoding="utf-8"))["points"]) == len(NAMES)


def test_adjusting_keeps_net_band_and_principal_point(web):
    """仮の合わせの点を直して保存すると、ネットの帯の点と主点も使い続ける（保存した後にもう一度直すときも）。"""
    client, out, _, cam = web
    p = client.get("/api/calib/provisional").get_json()["provisional"]
    pts = dict(p["points"])
    pts["back_corner_o_n"] = [pts["back_corner_o_n"][0] + 0.5, pts["back_corner_o_n"][1]]
    s = client.post("/api/calib/solve", json={"points": pts, "hints": p["hints"]}).get_json()
    assert s["ok"] and s["rmse"] < 0.6 and np.allclose(s["camera_center"], cam.center, atol=0.1)
    human = human_calibration_path(out, "synthetic")
    r = client.post("/api/calib/save", json={"points": pts, "hints": p["hints"], "path": str(human)}).get_json()
    assert r["ok"] and not r["calib"]["accepted"]
    assert len(r["calib"]["hints"]["net_band"]) == 7
    assert r["calib"]["hints"]["principal_point"] == pytest.approx([250.0, 180.0])


def test_no_provisional_or_other_aspect_ratio(web):
    client, _, agent, _ = web
    data = json.loads(agent.read_text(encoding="utf-8"))
    data["camera"]["height"] = 400                       # 動画と縦横比が違う合わせは出さない
    agent.write_text(json.dumps(data), encoding="utf-8")
    assert client.get("/api/calib/provisional").get_json() == {"ok": True, "provisional": None}
    agent.unlink()
    assert client.get("/api/calib/provisional").get_json()["provisional"] is None
    assert not client.post("/api/calib/accept_provisional", json={}).get_json()["ok"]


def test_video_opens_when_saved_calibration_has_other_aspect_ratio(web):
    client, out, agent, _ = web
    data = json.loads(agent.read_text(encoding="utf-8"))
    data["camera"]["height"] = 400
    human_calibration_path(out, "synthetic").write_text(json.dumps(data), encoding="utf-8")
    r = client.post("/api/video", json={}).get_json()
    assert r["ok"] and "合いません" in r["calib"]["error"]
