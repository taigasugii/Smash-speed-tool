"""Phase 2：キャリブレーション（推定・保存・GUI の状態遷移）のテスト。"""

import json

import numpy as np
import pytest

from smash_speed import synth
from smash_speed.calibration import calibrate, dlt, landmark_table, load_calibration, save_calibration
from smash_speed.calibration.gui import court_diagram
from smash_speed.config import load_config
from smash_speed.ui import KEY_RIGHT, ImageView, PointPicker


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def truth(cfg):
    return synth.default_camera(cfg)


def _visible_landmarks(cfg, cam, rng, noise=0.7, floor_only=False):
    table = landmark_table(cfg)
    names, world, image = [], [], []
    for n, X in table.items():
        if floor_only and X[2] > 0:
            continue
        uv = cam.project(X[None])[0]
        if np.isfinite(uv).all() and 0 <= uv[0] < cam.width and 0 <= uv[1] < cam.height:
            names.append(n)
            world.append(X)
            image.append(uv + rng.normal(0, noise, 2))
    return names, np.array(world), np.array(image)


def test_calibration_recovers_camera(cfg, truth):
    rng = np.random.default_rng(0)
    names, world, image = _visible_landmarks(cfg, truth, rng)
    res = calibrate(names, world, image, truth.width, truth.height)
    assert res.rmse_px < 1.5
    assert abs(res.camera.f - truth.f) / truth.f < 0.03
    assert np.linalg.norm(res.camera.center - truth.center) < 0.15  # [m]


def test_calibration_with_floor_points_only(cfg, truth):
    rng = np.random.default_rng(1)
    names, world, image = _visible_landmarks(cfg, truth, rng, floor_only=True)
    res = calibrate(names, world, image, truth.width, truth.height)
    assert any("同一平面" in w for w in res.warnings)
    assert abs(res.camera.f - truth.f) / truth.f < 0.05


def test_calibration_flags_bad_click(cfg, truth):
    rng = np.random.default_rng(2)
    names, world, image = _visible_landmarks(cfg, truth, rng)
    image[3] += [40.0, 0.0]
    res = calibrate(names, world, image, truth.width, truth.height, warn_px=5.0)
    assert res.errors_px[3] > 5.0
    assert any(names[3] in w for w in res.warnings)


def test_dlt_reproduces_projection(cfg, truth):
    table = landmark_table(cfg)
    world = np.array(list(table.values()))
    image = truth.project(world)
    P = dlt(world, image)
    h = np.c_[world, np.ones(len(world))] @ P.T
    np.testing.assert_allclose(h[:, :2] / h[:, 2:], image, atol=1e-6)


def test_save_and_load_roundtrip(tmp_path, cfg, truth):
    rng = np.random.default_rng(3)
    names, world, image = _visible_landmarks(cfg, truth, rng)
    res = calibrate(names, world, image, truth.width, truth.height)
    save_calibration(res, tmp_path / "calib.json", video="x.mp4", frame_time_s=1.0)
    cam, data = load_calibration(tmp_path / "calib.json")
    np.testing.assert_allclose(cam.project(world), res.camera.project(world))
    assert data["points"][0]["name"] == names[0]


def test_distortion_k1_estimation(cfg, truth):
    from smash_speed.camera import Camera
    cam = Camera(truth.f, truth.cx, truth.cy, truth.width, truth.height, truth.rvec, truth.tvec, k1=-0.08)
    rng = np.random.default_rng(4)
    names, world, image = _visible_landmarks(cfg, cam, rng, noise=0.3)
    res = calibrate(names, world, image, cam.width, cam.height, estimate_k1=True)
    assert res.rmse_px < 1.0
    assert abs(res.camera.k1 - (-0.08)) < 0.03


def test_ray_roundtrip_with_distortion(truth):
    from smash_speed.camera import Camera
    cam = Camera(truth.f, truth.cx, truth.cy, truth.width, truth.height, truth.rvec, truth.tvec, k1=-0.1, k2=0.02)
    X = np.array([[-3.0, 1.0, 2.0], [2.0, -1.0, 0.5]])
    uv = cam.project(X)
    c, d = cam.rays(uv)
    # 視線上に元の点があること
    for x, di in zip(X, d):
        v = x - c
        assert np.linalg.norm(np.cross(v / np.linalg.norm(v), di)) < 1e-6


def test_image_view_roundtrip():
    v = ImageView(3840, 2160)
    v.zoom_at(400, 300, 4.0)
    p = v.to_image(123, 456)
    np.testing.assert_allclose(v.to_display(p), [123, 456])


def test_point_picker_state_machine():
    img = np.zeros((100, 200, 3), np.uint8)
    p = PointPicker(img, ["a", "b", "c"])
    p.place(np.array([10.0, 20.0]))
    p.skip()
    assert p.current == "c"
    p.place(np.array([30.0, 40.0]))
    p.step_px = 0.25
    p.handle_key(next(iter(KEY_RIGHT)))
    np.testing.assert_allclose(p.points["c"], [30.25, 40.0])
    p.undo()  # 微調整を戻す
    np.testing.assert_allclose(p.points["c"], [30.0, 40.0])
    p.undo()  # c の配置を戻す
    assert "c" not in p.points and p.current == "c"
    p.undo()  # b のスキップを戻す
    assert p.current == "b"
    assert set(p.placed()) == {"a"}
    assert p.handle_key(13) == "done"
    assert p.render().shape[2] == 3


def test_court_diagram_renders(cfg):
    img = court_diagram(cfg, "post_top_n", {"back_corner_h_n": np.zeros(2), "back_corner_h_p": None})
    assert img.ndim == 3 and img.shape[1] == 260


def test_calibration_excludes_misclicked_points(cfg, truth, tmp_path):
    # ネットポストの「上端」を「根元」の近くにクリックした、などの取り違えを自動で外す
    rng = np.random.default_rng(3)
    names, world, image = _visible_landmarks(cfg, truth, rng)
    top = names.index("post_top_n") if "post_top_n" in names else 0
    image[top] += [-100.0, 300.0]
    image[5] += [50.0, -45.0]
    res = calibrate(names, world, image, truth.width, truth.height)
    assert set(res.excluded) == {names[top], names[5]}
    assert res.rmse_px < 1.5 and res.rmse_all_px > 50
    assert np.linalg.norm(res.camera.center - truth.center) < 0.15
    assert res.errors_px[top] > 200  # 外した点の誤差も最終的なカメラで出す
    save_calibration(res, tmp_path / "c.json")
    _, data = load_calibration(tmp_path / "c.json")
    assert sorted(data["excluded"]) == sorted(res.excluded) and data["rmse_px"] < 1.5
    # 正しい点だけなら何も外さない
    names, world, image = _visible_landmarks(cfg, truth, np.random.default_rng(4), noise=2.0)
    assert calibrate(names, world, image, truth.width, truth.height).excluded == []


def test_net_band_points_fix_the_height_direction():
    """床の点だけでは、合わせの点にレンズのゆがみが残ると高さの向きの誤差が出る。ネットの上の帯の点（横方向の位置は
    分からない）を足すと、カメラの高さが本当に近づく（低いカメラ。ROADMAP v2 の J4）。"""
    from dataclasses import replace

    from smash_speed.calibration import landmark_table
    from smash_speed.calibration.solve import calibrate, distance_to_polyline, net_top_curve
    from smash_speed.config import load_config
    from smash_speed.synth_rally import named_rally_camera

    cfg = load_config()
    cam = named_rally_camera("low", cfg)
    table = landmark_table(cfg)
    names = [n for n, X in table.items() if abs(X[2]) < 1e-6]
    W = np.array([table[n] for n in names])
    kc = replace(cam, k1=-0.1)                     # 合わせの点だけにゆがみ（合わせでは k1 を求めない）
    uv = kc.project(W)
    ok = np.isfinite(uv).all(1) & (uv[:, 0] > 0) & (uv[:, 0] < cam.width) & (uv[:, 1] > 0) & (uv[:, 1] < cam.height)
    names, W, uv = [n for n, o in zip(names, ok) if o], W[ok], uv[ok]
    rng = np.random.default_rng(0)
    band = kc.project(net_top_curve(200))[rng.choice(200, 8, replace=False)]
    floor = calibrate(names, W, uv, cam.width, cam.height, reject_outliers=False)
    net = calibrate(names, W, uv, cam.width, cam.height, reject_outliers=False, net_band=band)
    assert "+net" in net.method and net.net_band_px is not None and len(net.net_band_px) == 8
    # カメラの高さの誤差（作った時点で 0.22 → 0.14 m）
    assert abs(net.camera.center[2] - cam.center[2]) < 0.8 * abs(floor.camera.center[2] - cam.center[2])
    # 帯の線までの距離：線の上の点は 0
    curve = cam.project(net_top_curve())
    np.testing.assert_allclose(distance_to_polyline(curve[[3, 30, 50]], curve), 0.0, atol=1e-9)


def test_net_center_uses_only_the_height(cfg, truth, tmp_path):
    """ネットの中央の上端は左右の真ん中に目印がないので、帯の上の端にさえ合っていれば、左右がずれていても外さない。"""
    from smash_speed.calibration.solve import net_top_curve

    rng = np.random.default_rng(5)
    names, world, image = _visible_landmarks(cfg, truth, rng)
    j = names.index("net_top_center")
    off = net_top_curve(6101)[np.argmin(abs(net_top_curve(6101)[:, 1] + 0.7))]     # 左右に 0.7 m ずれた帯の上の点
    image[j] = truth.project(off[None])[0]
    old = calibrate(names, world, image, truth.width, truth.height, center_on_band=False)
    assert old.excluded == ["net_top_center"] and old.band_names == []
    res = calibrate(names, world, image, truth.width, truth.height)
    assert res.band_names == ["net_top_center"] and res.excluded == []
    assert res.errors_px[j] < 2.0 and res.rmse_px < 1.5
    assert not any("net_top_center" in w for w in res.warnings)
    assert np.linalg.norm(res.camera.center - truth.center) < 0.15
    save_calibration(res, tmp_path / "c.json")
    _, data = load_calibration(tmp_path / "c.json")
    assert [p["name"] for p in data["points"] if p.get("band")] == ["net_top_center"]
    # 帯から上下に離れた所をクリックしたら、これまでどおり外す
    image[j] += [0.0, 150.0]
    bad = calibrate(names, world, image, truth.width, truth.height)
    assert bad.excluded == ["net_top_center"] and bad.errors_px[j] > 40   # この向きでは線が斜めに写る


def test_net_center_stays_a_point_when_others_are_few(cfg, truth):
    names, world, image = _visible_landmarks(cfg, truth, np.random.default_rng(6))
    idx = [names.index(n) for n in ["net_top_center"] + [n for n in names if n != "net_top_center"][:3]]
    res = calibrate([names[i] for i in idx], world[idx], image[idx], truth.width, truth.height)
    assert res.band_names == []     # ほかが 3 点だけなら、位置も使わないと解けない


def test_provisional_calibration_is_used_only_without_a_human_one(tmp_path):
    """仮の合わせ（モデルが作った ``calibration_agent.json``）は、人の合わせがないときだけ使い、結果に「仮の合わせ」と出す（H3）。"""
    from smash_speed.calibration.io import (AGENT_CALIB_FILE, agent_calibration_path, find_calibration,
                                            human_calibration_path, provisional_fields)

    out = tmp_path / "out"
    assert find_calibration(out, "IMG_1") == (None, False)
    agent = agent_calibration_path(out, "IMG_1")
    agent.parent.mkdir(parents=True)
    agent.write_text(json.dumps({"provisional": True, "source": "agent"}), encoding="utf-8")
    assert agent.name == AGENT_CALIB_FILE and agent.parent == out / "drills" / "IMG_1"
    assert find_calibration(out, "IMG_1") == (agent, True)
    f = provisional_fields(agent)
    assert f["calib_provisional"] and "仮の合わせ" in f["calib_note"]
    human = human_calibration_path(out, "IMG_1")
    human.write_text(json.dumps({"camera": {}}), encoding="utf-8")
    assert find_calibration(out, "IMG_1") == (human, False)      # 人の合わせが先
    assert provisional_fields(human) == {"calib_provisional": False, "calib_note": None}
    assert agent.exists()                                         # 仮の合わせは消さない・上書きしない
