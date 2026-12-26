"""GUI（ローカル Web アプリ）のサーバー側のテスト。"""

import json
import os
from pathlib import Path
import time

import numpy as np
import pytest

from smash_speed.config import load_config
from smash_speed.validate import make_synthetic_session


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    cfg = load_config()
    cfg["synthetic"]["camera"].update(width=960, height=540, f_px=750.0)
    d = tmp_path_factory.mktemp("web")
    info = make_synthetic_session(cfg, d, speed=75.0, fps=120.0)
    return d, info


@pytest.fixture()
def client(tmp_path, monkeypatch, session):
    from smash_speed.webapp import server

    d, _ = session
    monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(server, "S", server.Session())
    server.S.state = {"out_root": str(d / "out")}
    return server.app.test_client()


def test_open_video_and_frames(client, session):
    d, _ = session
    r = client.post("/api/video", json={"path": str(d / "synthetic.mp4")}).get_json()
    assert r["ok"] and r["meta"]["width"] == 960 and len(r["meta"]["timestamps"]) == r["meta"]["n_frames"]
    img = client.get("/api/frame?i=10&w=480")
    assert img.status_code == 200 and img.data[:2] == b"\xff\xd8"  # JPEG
    lm = client.get("/api/landmarks").get_json()
    assert len(lm["landmarks"]) >= 23 and lm["segments"]


def test_calibration_solve_save_and_floor(client, session, tmp_path):
    d, info = session
    client.post("/api/video", json={"path": str(d / "synthetic.mp4")})
    pts = {p["name"]: p["image_px"] for p in json.loads((d / "calibration.json").read_text(encoding="utf-8"))["points"]}
    few = dict(list(pts.items())[:3])
    assert not client.post("/api/calib/solve", json={"points": few}).get_json()["ok"]  # 4 点未満
    r = client.post("/api/calib/solve", json={"points": pts}).get_json()
    assert r["ok"] and r["rmse"] < 1.5 and r["overlay"] and set(pts) <= set(r["predicted"])
    assert r["band_names"] == [n for n in pts if n == "net_top_center"] and len(r["net_top"]) > 10
    path = tmp_path / "calib.json"
    s = client.post("/api/calib/save", json={"points": pts, "path": str(path), "view": {"theta": 0}}).get_json()
    assert s["ok"] and path.exists() and s["calib"]["view"] == {"theta": 0}
    # 打つ人の足元を投影した画像座標 → 床の座標に戻る
    X = [info["hitter_xy"][0], info["hitter_xy"][1], 0.0]
    uv = client.post("/api/project", json={"points": [X]}).get_json()["points"][0]
    f = client.post("/api/floor", json={"u": uv[0], "v": uv[1]}).get_json()
    assert f["x"] == pytest.approx(X[0], abs=0.02) and f["y"] == pytest.approx(X[1], abs=0.02)
    assert not client.post("/api/floor", json={"u": 480, "v": 0}).get_json()["ok"]  # 地平線より上


def test_analyze_task_and_result(client, session):
    d, info = session
    client.post("/api/video", json={"path": str(d / "synthetic.mp4")})
    client.post("/api/state", json={"calib": str(d / "calibration.json"), "calib_video": str(d / "synthetic.mp4"),
                                    "start": 0.0, "end": info["t_land_video_s"] + 0.1, "shot": "web_test",
                                    "hitter": {"x": info["hitter_xy"][0], "y": info["hitter_xy"][1]},
                                    "landing": {"x": info["landing_xy"][0], "y": info["landing_xy"][1]},
                                    "audio": str(d / "synthetic.wav"), "overlay": False})
    client.post("/api/calib/load", json={})
    r = client.post("/api/run/analyze", json={}).get_json()
    assert r["ok"]
    tid = r["task"]
    assert not client.post("/api/run/analyze", json={}).get_json()["ok"]  # 実行中は二重に起動しない
    t0 = time.time()
    while time.time() - t0 < 300:
        st = client.get(f"/api/task/{tid}").get_json()
        if st["status"] != "running":
            break
        time.sleep(0.5)
    assert st["status"] == "done", "\n".join(client.get(f"/api/task/{tid}").get_json()["lines"])
    steps = [ln[5:8] for ln in st["lines"] if ln.startswith("[進行] ")]
    assert steps == ["1/4", "2/4", "3/4", "4/4"]          # 今の段階を、画面の下に出す（N40）
    res = client.get("/api/result").get_json()
    assert res["ok"] and res["row"]["speed_initial_mps"] == pytest.approx(75.0, rel=0.05)
    assert "image_fit" in res["files"]
    lst = client.get("/api/results").get_json()["rows"]
    assert any(row["shot"] == "web_test" for row in lst)
    img = client.get("/file", query_string={"path": res["files"]["image_fit"]})
    assert img.status_code == 200


def test_labels_roundtrip_and_file_guard(client, session, tmp_path):
    d, _ = session
    client.post("/api/video", json={"path": str(d / "synthetic.mp4")})
    rows = [{"frame": 20, "x": 100.0, "y": 50.0, "visible": 1, "event": "hit", "source": "manual"},
            {"frame": 21, "x": None, "y": None, "visible": 0, "event": "", "source": "manual"},
            {"frame": 22, "x": None, "y": None, "visible": -1, "event": "", "source": ""}]
    out = tmp_path / "labels"
    r = client.post("/api/labels", json={"dir": str(out), "rows": rows, "start": 0.1, "end": 0.2}).get_json()
    assert r["ok"] and (out / "synthetic_ball.csv").exists()
    back = client.get("/api/labels", query_string={"dir": str(out)}).get_json()["rows"]
    assert [b["visible"] for b in back] == [1, 0, -1] and back[0]["event"] == "hit"
    assert client.get("/file", query_string={"path": "C:/Windows/win.ini"}).status_code == 404


def test_file_guard_refuses_siblings_and_passphrase(client, session, tmp_path, monkeypatch):
    """/file は出力の場所とプロジェクトの中だけ。名前が似た隣のフォルダと、合言葉のファイルは返さない。"""
    from smash_speed.webapp import server

    root = tmp_path / "proj"
    out = root / "outputs"
    out.mkdir(parents=True)
    (out / "a.csv").write_text("x", encoding="utf-8")
    (out / "remote_access.json").write_text("{}", encoding="utf-8")
    sibling = tmp_path / "proj-agent"            # 文字の並びでは proj で始まるが、中ではない
    sibling.mkdir()
    (sibling / "b.csv").write_text("x", encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("x", encoding="utf-8")
    monkeypatch.setattr(server, "PROJECT_ROOT", root)
    server.S.state["out_root"] = str(out)
    get = lambda p: client.get("/file", query_string={"path": str(p)}).status_code  # noqa: E731
    assert get(out / "a.csv") == 200
    assert get(sibling / "b.csv") == 404
    assert get(out / "remote_access.json") == 404
    assert get(out / ".." / "outputs" / "REMOTE_ACCESS.JSON") == 404
    assert get(root / ".git" / "config") == 404


def _wait(client, tid, limit=600):
    t0 = time.time()
    while time.time() - t0 < limit:
        st = client.get(f"/api/task/{tid}").get_json()
        if st["status"] != "running":
            return st
        time.sleep(0.5)
    raise TimeoutError


def test_fastest_smash_flow(client, session):
    """いちばん速いスマッシュを探す：候補探し → 打つ人・着地点の確認 → 詳しい解析 → 速い順。"""
    d, info = session
    client.post("/api/video", json={"path": str(d / "synthetic.mp4")})
    client.post("/api/state", json={"calib": str(d / "calibration.json"), "calib_video": str(d / "synthetic.mp4"),
                                    "audio": str(d / "synthetic.wav"), "overlay": False})
    client.post("/api/calib/load", json={})
    assert not client.post("/api/run/batch_analyze", json={}).get_json()["ok"]  # 先に候補を探す必要がある
    r = client.post("/api/run/batch_find", json={"select": 8}).get_json()
    assert r["ok"]
    st = _wait(client, r["task"])
    assert st["status"] == "done", "\n".join(client.get(f"/api/task/{r['task']}").get_json()["lines"])
    b = client.get("/api/batch").get_json()
    ok = [c for c in b["candidates"] if c["status"] == "ok"]
    assert len(ok) == 1 and ok[0]["thumb_path"]
    c = ok[0]
    u = client.post("/api/batch/update", json={"id": c["id"], "selected": True, "confirmed": True,
                                               "hitter": {"x": info["hitter_xy"][0], "y": info["hitter_xy"][1]},
                                               "landing": {"x": info["landing_xy"][0], "y": info["landing_xy"][1]}})
    assert u.get_json()["ok"]
    r = client.post("/api/run/batch_analyze", json={}).get_json()
    st = _wait(client, r["task"])
    assert st["status"] == "done", "\n".join(client.get(f"/api/task/{r['task']}").get_json()["lines"])
    c2 = [x for x in client.get("/api/batch").get_json()["candidates"] if x["id"] == c["id"]][0]
    assert c2["confirmed"] and c2["result"]["kmh"] == pytest.approx(75.0 * 3.6, rel=0.05)
    res = client.get("/api/result", query_string={"dir": c2["result"]["dir"]}).get_json()
    assert res["ok"] and res["row"]["speed_initial_mps"] == pytest.approx(75.0, rel=0.05)
    # 済んだものはやり直さない。位置を直すと「直す前の値」になり、また解析できる（N36）
    get = lambda: [x for x in client.get("/api/batch").get_json()["candidates"] if x["id"] == c["id"]][0]  # noqa: E731
    assert not c2["stale"] and "解析済み" in client.post("/api/run/batch_analyze", json={}).get_json()["error"]
    same = {"id": c["id"], "hitter": c2["hitter"], "landing": c2["landing"], "confirmed": True}
    client.post("/api/batch/update", json=same)
    assert not get()["stale"]
    client.post("/api/batch/update", json={**same, "landing": {"x": c2["landing"]["x"], "y": c2["landing"]["y"] + 0.3}})
    assert get()["stale"] and get()["result"]["kmh"] == c2["result"]["kmh"]
    r = client.post("/api/run/batch_analyze", json={}).get_json()
    assert r["ok"] and _wait(client, r["task"])["status"] == "done"
    assert not get()["stale"]
    cal = d / "calibration.json"                       # コートを合わせ直したら、前の結果は古い
    before = cal.stat()
    os.utime(cal, (time.time() + 60, time.time() + 60))
    assert get()["stale"]
    os.utime(cal, ns=(before.st_atime_ns, before.st_mtime_ns))


def test_shot_labels_api(client, tmp_path):
    """種類の正解ラベル（B6b）：保存すると一覧に付き、解析し直した一覧（時刻が少しずれる）にも付き直す。"""
    from smash_speed.shots import Shot, write_shots

    out = tmp_path / "IMG_1_shots"
    out.mkdir()
    shots = [Shot(t_hit_s=1.0, side="h", shot_type="clear", speed_kmh=150.0),
             Shot(t_hit_s=2.0, side="o", shot_type="smash", speed_kmh=300.0),
             Shot(t_hit_s=3.0, side="h", shot_type="unknown")]
    write_shots(out / "shots.csv", shots)
    (out / "shot_list.json").write_text(json.dumps({"video": r"C:\v\IMG_1.MOV", "by_type": {}}), encoding="utf-8")
    client.post("/api/state", json={"shots_dir": str(out), "out_root": str(tmp_path / "out")})

    g = client.get("/api/shots").get_json()
    assert [s["truth"] for s in g["shots"]] == [None, None, None]
    assert g["label_stats"]["all"]["n"] == 0 and g["label_stats"]["all"]["rule_accuracy"] is None
    assert not client.post("/api/shot_label", json={"i": 9, "label": "drop"}).get_json()["ok"]
    assert not client.post("/api/shot_label", json={"i": 0, "label": "kick"}).get_json()["ok"]
    assert not client.post("/api/shot_label", json={"i": 0, "label": "unknown"}).get_json()["ok"]
    r = client.post("/api/shot_label", json={"i": 0, "label": "drop"}).get_json()
    assert r["ok"] and r["truth"] == "drop"
    r = client.post("/api/shot_label", json={"i": 1, "label": "smash"}).get_json()
    st = r["label_stats"]
    assert st["video"]["n"] == st["all"]["n"] == 2 and st["all"]["rule_accuracy"] == pytest.approx(0.5)
    assert (tmp_path / "out" / "shot_labels.csv").exists()  # 出力の場所に 1 つ
    assert [s["truth"] for s in client.get("/api/shots").get_json()["shots"]] == ["drop", "smash", None]
    # 空にすると消える
    r = client.post("/api/shot_label", json={"i": 0, "label": ""}).get_json()
    assert r["ok"] and r["truth"] is None and r["label_stats"]["all"]["n"] == 1
    # 解析し直して時刻が少しずれても付き直す。別の動画の一覧には付かないが、全部の本数には入る
    write_shots(out / "shots.csv", [Shot(t_hit_s=1.02, shot_type="clear"), Shot(t_hit_s=2.03, shot_type="drive")])
    g = client.get("/api/shots").get_json()
    assert [s["truth"] for s in g["shots"]] == [None, "smash"]
    (out / "shot_list.json").write_text(json.dumps({"video": "/x/IMG_2.mp4", "by_type": {}}), encoding="utf-8")
    g = client.get("/api/shots").get_json()
    assert [s["truth"] for s in g["shots"]] == [None, None]
    assert g["label_stats"]["video"]["n"] == 0 and g["label_stats"]["all"]["n"] == 1


def test_shot_list_uses_the_trained_model_only_when_chosen(client, tmp_path, monkeypatch):
    """「練習させた見つけ方」を選んだときだけ、設定の学習したモデルで探す（選ばなければ --baseline-detector）。"""
    from smash_speed.webapp import server

    started = []
    monkeypatch.setattr(server, "start_task", lambda title, cmds: started.append(cmds[0]) or server.Task(title, []))
    (tmp_path / "v.mp4").write_bytes(b"")
    (tmp_path / "calib.json").write_text("{}", encoding="utf-8")
    server.S.state.update(video=str(tmp_path / "v.mp4"), calib=str(tmp_path / "calib.json"))
    assert client.post("/api/run/shots", json={}).get_json()["ok"]
    assert client.post("/api/run/shots", json={"model": True}).get_json()["ok"]
    assert "--baseline-detector" in started[0] and "--baseline-detector" not in started[1]
    assert started[0][:started[0].index("--baseline-detector")] == started[1]


def test_shots_api_tells_how_to_export_the_model(client, monkeypatch):
    """学習したモデルを動かせない PC では、画面に ONNX に書き出す手順を出す（K1）。動かせれば出さない。"""
    import smash_speed.shot_list as sl

    monkeypatch.setattr(sl, "default_tracknet", lambda cfg: None)
    monkeypatch.setattr(sl, "tracknet_hint", lambda cfg: "model_ft1.onnx を作ってください")
    g = client.get("/api/shots").get_json()
    assert g["model"] is False and g["model_hint"] == "model_ft1.onnx を作ってください"
    monkeypatch.setattr(sl, "default_tracknet", lambda cfg: Path("model_ft1.pt"))
    g = client.get("/api/shots").get_json()
    assert g["model"] is True and g["model_hint"] is None


def test_shot_list_flow(client, tmp_path):
    """ショットの一覧：裏で ``shots`` を動かし、種類・初速つきのショットを返す。区間を決めて解析し直せる。"""
    from smash_speed.physics import PhysicsParams
    from smash_speed.synth_rally import make_rally, rally_camera, render_rally_video

    cfg = load_config()
    phys = PhysicsParams.from_config(cfg)
    cam = rally_camera(cfg)
    rally = make_rally(np.random.default_rng(6), phys, n_shots=4)
    d = tmp_path / "rally"
    d.mkdir()
    render_rally_video(rally, cam, cfg, phys, d / "rally.mp4", fps=30.0, pre_s=0.3, audio_path=d / "rally.wav")
    (d / "calibration.json").write_text(json.dumps({"camera": cam.to_dict()}), encoding="utf-8")
    truth = rally.to_shots(0.3 - rally.t_start, phys=phys)

    assert client.get("/api/shots").get_json()["shots"] == []  # まだ解析していない
    client.post("/api/video", json={"path": str(d / "rally.mp4")})
    assert not client.post("/api/run/shots", json={}).get_json()["ok"]  # コートを合わせる前は始めない
    client.post("/api/state", json={"calib": str(d / "calibration.json"), "audio": str(d / "rally.wav")})
    r = client.post("/api/run/shots", json={}).get_json()
    assert r["ok"]
    st = _wait(client, r["task"])
    lines = client.get(f"/api/task/{r['task']}").get_json()["lines"]
    assert st["status"] == "done", "\n".join(lines)
    assert any("検出中" in s for s in lines)  # 進み具合が流れてくる
    g = client.get("/api/shots").get_json()
    assert g["ok"] and g["dir"].endswith("rally_shots") and g["files"]["shots"].endswith("shots.csv")
    assert g["info"]["detector"] == "baseline" and isinstance(g["model"], bool)  # モデルは選んだときだけ（F1c）
    assert len(g["shots"]) == len(truth) and g["info"]["n_hits"] == len(truth)
    assert [s["shot_type"] for s in g["shots"]] == [s.shot_type for s in truth]
    assert all(s["label"] == g["labels"][s["shot_type"]] for s in g["shots"])
    assert sum(v["n"] for v in g["info"]["by_type"].values()) == len(truth)
    for s, t in zip(g["shots"], truth):
        if t.shot_type != "serve":
            assert s["speed_kmh"] == pytest.approx(t.speed_kmh, rel=0.12)
    assert client.get("/file", query_string={"path": g["files"]["shots"]}).status_code == 200
    # 1 本の場面と軌道（B5c）：軌道は打点から始まり、画像の上の点はシャトルの検出の近くを通る
    assert not client.get("/api/shot_view", query_string={"i": 99}).get_json()["ok"]
    for k, s in enumerate(g["shots"]):
        v = client.get("/api/shot_view", query_string={"i": k}).get_json()
        assert v["ok"] and v["court"] and v["image_size"]
        assert v["t_hit_s"] < v["t_end_s"] and v["frame"] >= 0
        assert v["people"] == [] and not s["hitter_id"]  # ダブルスでなければ、選手の立ち位置は出さない
        # 場面を前後に送れる・再生するコマ（B5c2）：打つ 0.8 秒前から次の打球まで、時刻の順。見えたコマは検出と同じ点
        fr = v["frames"]
        assert v["frame"] in [f[0] for f in fr] and np.all(np.diff([f[1] for f in fr]) > 0)
        assert fr[0][1] < v["t_hit_s"] and fr[0][1] >= v["t_hit_s"] - 0.8 - 1e-6 and fr[-1][1] <= v["t_end_s"] + 0.05 + 1e-6
        seen = {f[1]: (f[2], f[3]) for f in fr if f[2] is not None}
        assert all(seen[t] == (x, y) for t, x, y in v["detections"])
        if s["speed_kmh"] is None:
            continue
        assert v["path"][0] == pytest.approx(v["hit"], abs=1e-3) and len(v["path"]) == len(v["path_px"]) == len(v["path_t"])
        assert v["path_t"][0] == pytest.approx(v["t_hit_s"], abs=1e-3) and np.all(np.diff(v["path_t"]) >= 0)
        if k + 1 < len(g["shots"]):
            assert v["t_end_s"] <= g["shots"][k + 1]["t_hit_s"] + 1e-6
        assert len(v["detections"]) >= 3
        px = np.array([p for p in v["path_px"] if p is not None])
        near = [np.min(np.hypot(px[:, 0] - x, px[:, 1] - y)) for _, x, y in v["detections"]]
        assert np.median(near) < 15
    # 区間を決めて解析し直す（最初の 2 本の後から）
    t0 = (truth[1].t_hit_s + truth[2].t_hit_s) / 2
    r = client.post("/api/run/shots", json={"start": t0, "end": 100.0}).get_json()
    assert _wait(client, r["task"])["status"] == "done"
    g2 = client.get("/api/shots").get_json()
    assert g2["info"]["start_s"] == pytest.approx(t0, abs=1e-3)
    assert 0 < len(g2["shots"]) < len(truth) and all(s["t_hit_s"] >= t0 for s in g2["shots"])


def test_hitter_auto_from_players(client, session, monkeypatch):
    """手順 3 の「① を選手の立ち位置から入れる」：今のコマの前後で選手を検出し、x < 0 の側の選手の足元を返す（D3b）。"""
    from smash_speed.calibration.io import load_calibration
    from smash_speed.webapp import server
    from tests.test_batch import _FakePeople

    d, info = session
    client.post("/api/video", json={"path": str(d / "synthetic.mp4")})
    client.post("/api/state", json={"calib": str(d / "calibration.json"), "calib_video": str(d / "synthetic.mp4")})
    client.post("/api/calib/load", json={})
    camera, _ = load_calibration(d / "calibration.json")
    hx, hy = info["hitter_xy"]
    assert hx < 0   # 1 本の解析では打つ人の側を x < 0 にしている
    monkeypatch.setattr(server, "_PERSON_DETECTOR", [_FakePeople(camera, [(hx, hy), (4.0, 0.5)])])
    r = client.post("/api/hitter/auto", json={"t": info["t_impact_video_s"]}).get_json()
    assert r["ok"] and r["x"] == pytest.approx(hx, abs=0.05) and r["y"] == pytest.approx(hy, abs=0.05)
    # 打つ側に人がいなければ、見つからないと返す
    monkeypatch.setattr(server, "_PERSON_DETECTOR", [_FakePeople(camera, [(4.0, 0.5)])])
    r = client.post("/api/hitter/auto", json={"t": info["t_impact_video_s"]}).get_json()
    assert not r["ok"] and "見つけられません" in r["error"]


def test_calib_proposals_api(client, session, tmp_path):
    """手順 2 の「クリックなしで候補を出す」：候補の JSON（propose-calib の出力）を、測れた点で合わせたずれ・線つきで返す（F2c）。"""
    d, _ = session
    video = str(d / "synthetic.mp4")
    client.post("/api/video", json={"path": video})
    # 手順 ① のカメラの位置がないと始めない
    r = client.post("/api/run/propose_calib", json={"frame": 5, "view": {"theta": 0}}).get_json()
    assert not r["ok"] and "手順 ①" in r["error"]
    assert client.get("/api/calib/proposals").get_json()["proposals"] == []
    pts = {p["name"]: p["image_px"] for p in json.loads((d / "calibration.json").read_text(encoding="utf-8"))["points"]}
    good = {n: "snapped" for n in pts}
    good["post_top_n"] = "predicted"                          # 予想位置のままの点は使わない
    pts_bad = dict(pts, post_top_n=[5.0, 5.0])
    data = {"video": video, "frame": 12, "time": 0.1, "cam_xy": [-1.0, -9.5],
            "proposals": [{"points": pts_bad, "status": good, "score": 2.0, "n_snapped": len(pts) - 1},
                          {"points": pts, "status": {**{n: "predicted" for n in pts}, "back_corner_h_n": "snapped"},
                           "score": 1.0, "n_snapped": 1}]}
    path = tmp_path / "props.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    client.post("/api/state", json={"calib_proposals": str(path)})
    g = client.get("/api/calib/proposals").get_json()
    assert g["ok"] and g["frame"] == 12 and len(g["proposals"]) == 1   # 測れた点が 4 点未満の候補は出さない
    p = g["proposals"][0]
    assert "post_top_n" not in p["points"] and p["n_points"] == len(pts) - 1
    assert p["rmse"] < 1.5 and p["overlay"]
    # 別の動画の候補は返さない
    path.write_text(json.dumps(dict(data, video=str(tmp_path / "other.mp4"))), encoding="utf-8")
    assert client.get("/api/calib/proposals").get_json()["proposals"] == []


def test_propose_calib_task(client, session):
    """「クリックなしで候補を出す」を処理として動かし（propose-calib）、進み具合を出して、候補を返す。"""
    d, _ = session
    client.post("/api/video", json={"path": str(d / "synthetic.mp4")})
    # 手順 ① の図は「打つ人が左」の向き。合成のカメラは (−1, −9.5)、高さ 4 m で、手順 ① は 1.8 m ずらした
    r = client.post("/api/run/propose_calib", json={"frame": 12, "view": {"camXY": [0.5, -8.5], "hitter": "left"}}).get_json()
    assert r["ok"]
    st = _wait(client, r["task"])
    lines = client.get(f"/api/task/{r['task']}").get_json()["lines"]
    assert st["status"] == "done", "\n".join(lines)
    assert any("100%" in ln for ln in lines) and any("--cam=0.50,-8.50" in ln for ln in lines)
    g = client.get("/api/calib/proposals").get_json()
    assert g["frame"] == 12 and g["proposals"]
    best = g["proposals"][0]
    calib = json.loads((d / "calibration.json").read_text(encoding="utf-8"))
    pts = {p["name"]: np.array(p["image_px"]) for p in calib["points"]}
    common = [n for n in best["points"] if n in pts]
    assert len(common) >= 6 and best["rmse"] < 5.0
    assert np.median([np.linalg.norm(np.array(best["points"][n]) - pts[n]) for n in common]) < 5.0
def test_not_a_hit_label_api(client, tmp_path):
    """「打球ではない」も一覧から選べる（種類の 8 つの隣）。本数と割合は別に返す。"""
    from smash_speed.shot_labels import NOT_A_HIT
    from smash_speed.shots import Shot, write_shots

    out = tmp_path / "IMG_3_shots"
    out.mkdir()
    write_shots(out / "shots.csv", [Shot(t_hit_s=1.0, shot_type="clear"), Shot(t_hit_s=2.0, shot_type="drop")])
    (out / "shot_list.json").write_text(json.dumps({"video": "IMG_3.mp4", "by_type": {}}), encoding="utf-8")
    client.post("/api/state", json={"shots_dir": str(out), "out_root": str(tmp_path / "out")})
    g = client.get("/api/shots").get_json()
    assert g["not_hit"] == NOT_A_HIT and g["not_hit_label"] == "打球ではない" and NOT_A_HIT not in g["labels"]
    r = client.post("/api/shot_label", json={"i": 1, "label": NOT_A_HIT}).get_json()
    assert r["ok"] and r["truth"] == NOT_A_HIT
    client.post("/api/shot_label", json={"i": 0, "label": "clear"})
    g = client.get("/api/shots").get_json()
    assert [s["truth"] for s in g["shots"]] == ["clear", NOT_A_HIT]
    st = g["label_stats"]["video"]
    assert st["n"] == 2 and st["n_not_hit"] == 1 and st["not_hit_rate"] == pytest.approx(0.5)
    assert st["rule_accuracy"] == pytest.approx(1.0)


def test_report_and_history_pages(client, tmp_path):
    """ショットの一覧のレポートと記録の推移：出力の場所の中の HTML だけを返す。"""
    from smash_speed.shots import Shot, write_shots

    root = tmp_path / "out"
    out = root / "IMG_4_shots"
    out.mkdir(parents=True)
    write_shots(out / "shots.csv", [Shot(t_hit_s=1.0, shot_type="smash", speed_kmh=300.0, side="h", rally_id=1),
                                    Shot(t_hit_s=2.0, shot_type="clear", speed_kmh=150.0, side="o", rally_id=1)])
    (out / "shot_list.json").write_text(json.dumps({"video": "IMG_4.mp4", "recorded_at": "2026-10-01T10:00:00",
                                                    "by_type": {}}), encoding="utf-8")
    client.post("/api/state", json={"shots_dir": str(out), "out_root": str(root)})
    # 記録の推移は、作る前はない
    assert client.get("/report/history").status_code == 404
    # レポート：古い解析で report.html がなければその場で書く
    r = client.get("/report/shots")
    assert r.status_code == 200 and r.mimetype == "text/html" and (out / "report.html").exists()
    assert "IMG_4" in r.get_data(as_text=True)
    assert client.get("/api/shots").get_json()["files"]["report"].endswith("report.html")
    # レポートのリンクから、1 枚の練習まとめが開く（同じフォルダの外は返さない）
    assert 'href="summary.html"' in r.get_data(as_text=True)
    page = client.get("/report/summary.html")
    assert page.status_code == 200 and "練習まとめ" in page.get_data(as_text=True)
    # 出力の場所の外（.. で外へ出るもの・別の場所）は返さない
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    write_shots(outside / "shots.csv", [Shot(t_hit_s=1.0, shot_type="smash")])
    (outside / "shot_list.json").write_text(json.dumps({"video": "x.mp4"}), encoding="utf-8")
    (outside / "report.html").write_text("<p>secret</p>", encoding="utf-8")
    assert client.get("/report/shots", query_string={"dir": str(root / ".." / "elsewhere")}).status_code == 404
    assert client.get("/report/shots", query_string={"dir": str(outside)}).status_code == 404
    assert not (outside / "report.html").read_text(encoding="utf-8").startswith("<!doctype")
    assert client.get("/report/shots", query_string={"dir": str(tmp_path / "nothing")}).status_code == 404
    # 記録の推移：出力の場所の下の一覧を集めて書き、画面から開ける
    h = client.post("/api/history").get_json()
    assert h["ok"] and h["n_days"] == 1 and h["n_videos"] == 1 and (root / "history.csv").exists()
    r = client.get("/report/history")
    assert r.status_code == 200 and "記録の推移" in r.get_data(as_text=True)
    # 出力の場所がまだなくても、空の記録を作れる
    client.post("/api/state", json={"out_root": str(tmp_path / "new_out")})
    h = client.post("/api/history").get_json()
    assert h["ok"] and h["n_days"] == 0


def test_api_failures_come_back_as_json(client, tmp_path, monkeypatch):
    """API の中の思わぬ失敗は、HTML の 500 ではなく ``ok: false`` の JSON で返る（画面が理由を出せる）。"""
    from smash_speed.webapp import server

    def boom():
        raise RuntimeError("こわれた")

    monkeypatch.setattr(server, "busy", boom)
    r = client.get("/api/ping")
    assert r.status_code == 500 and r.get_json() == {"ok": False, "error": "思わぬ失敗がありました（RuntimeError: こわれた）"}
    assert client.get("/api/no_such").status_code == 404  # ふつうの 404 はそのまま


def test_shot_label_reports_a_locked_file(client, tmp_path, monkeypatch):
    """ラベルのファイルが書き換えられない（Excel で開いている）ときは、理由を返す。"""
    from smash_speed import shot_labels
    from smash_speed.shot_list import SHOT_LIST_FILE
    from smash_speed.shots import SHOTS_FILE, Shot, write_shots
    from smash_speed.webapp import server

    d = tmp_path / "v_shots"
    d.mkdir()
    write_shots(d / SHOTS_FILE, [Shot(t_hit_s=1.0, side="h", shot_type="smash")])
    (d / SHOT_LIST_FILE).write_text(json.dumps({"video": "v.mp4"}), encoding="utf-8")
    server.S.state.update(out_root=str(tmp_path), shots_dir=str(d))

    def locked(*a, **k):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(shot_labels, "write_labels", locked)
    r = client.post("/api/shot_label", json={"i": 0, "label": "clear"})
    assert r.status_code == 400 and "閉じてください" in r.get_json()["error"]


def test_shots_api_footwork(client, tmp_path, monkeypatch):
    """フットワーク（footwork.csv）は、この解析で出したとき（shot_list.json の footwork）だけ各ショットに付く。
    「選手の動きも出す」を選ぶと --footwork で解析する。"""
    from smash_speed.footwork import write_footwork
    from smash_speed.shots import Shot, write_shots
    from smash_speed.synth_players import observe_players
    from smash_speed.synth_rally import rally_camera
    from smash_speed.webapp import server

    cfg = load_config()
    cam = rally_camera(cfg)
    out = tmp_path / "IMG_1_shots"
    out.mkdir()
    shots = [Shot(t_hit_s=1.0, side="h", shot_type="serve", rally_id=1, index_in_rally=1),
             Shot(t_hit_s=2.0, side="o", shot_type="clear", rally_id=1, index_in_rally=2, hit_z_m=2.5, land_x_m=-5.5)]
    write_shots(out / "shots.csv", shots)
    t = np.arange(0, 4, 1 / 30)
    feet = {"h": np.tile([-3.0, 0.0], (len(t), 1)), "o": np.tile([3.0, 0.5], (len(t), 1))}
    write_footwork(out, shots, observe_players(t, feet, cam, np.random.default_rng(0)), cam, cfg["court"])
    info = {"video": r"C:\v\IMG_1.MOV", "by_type": {}}
    (out / "shot_list.json").write_text(json.dumps(info), encoding="utf-8")
    client.post("/api/state", json={"shots_dir": str(out), "out_root": str(tmp_path / "out")})
    assert [s["footwork"] for s in client.get("/api/shots").get_json()["shots"]] == [None, None]
    (out / "shot_list.json").write_text(json.dumps({**info, "footwork": {"players": {}}}), encoding="utf-8")
    g = client.get("/api/shots").get_json()["shots"]
    assert g[0]["footwork"]["prev_t_hit_s"] is None and g[1]["footwork"]["prev_t_hit_s"] == 1.0
    assert g[1]["footwork"]["quality"] is not None
    json.dumps(g)   # NaN を含まない

    started = []
    monkeypatch.setattr(server, "start_task", lambda title, cmds: started.append(cmds[0]) or server.Task(title, []))
    (tmp_path / "v.mp4").write_bytes(b"")
    (tmp_path / "calib.json").write_text("{}", encoding="utf-8")
    server.S.state.update(video=str(tmp_path / "v.mp4"), calib=str(tmp_path / "calib.json"))
    assert client.post("/api/run/shots", json={"players": True, "footwork": True}).get_json()["ok"]
    assert "--footwork" in started[0]


def test_shots_api_movement(client, tmp_path):
    """選手の動き（movement.json）は、この解析で選手の位置も出したときだけ返す。細かい分布の表は返さない。"""
    import pandas as pd

    from smash_speed.movement import write_movement
    from smash_speed.shots import write_shots

    out = tmp_path / "v_shots"
    out.mkdir()
    write_shots(out / "shots.csv", [])
    t = np.arange(0, 10, 1 / 30)
    players = pd.concat([pd.DataFrame({"frame": np.arange(len(t)), "t": t, "side": side, "player": 0,
                                       "x": s * (4 + np.sin(t)), "y": np.cos(t), "conf": 0.9, "filled": False})
                         for side, s in (("h", -1), ("o", 1))], ignore_index=True)
    brief = write_movement(out, players)
    assert set(brief["players"]) == {"h0", "o0"}
    server_state = {"shots_dir": str(out)}
    client.post("/api/state", json=server_state)
    info = {"video": "v.mp4", "by_type": {}}
    (out / "shot_list.json").write_text(json.dumps(info), encoding="utf-8")
    assert client.get("/api/shots").get_json()["movement"] is None            # 前の解析の残り
    (out / "shot_list.json").write_text(json.dumps({**info, "players": {"movement": {"h0": {}}}}), encoding="utf-8")
    g = client.get("/api/shots").get_json()
    p = g["movement"]["players"]["h0"]
    assert p["distance_m"] > 5 and p["zones"]["grid"] and "heatmap" not in p
    assert g["files"]["movement_svg"].endswith("movement.svg")


def test_hide_results_from_the_list(client, tmp_path):
    """要らない結果を一覧と集計表から外す・戻す（N45）。ファイルは消さない。解析し直したらまた出る。"""
    import os

    import pandas as pd

    from smash_speed import cli
    from smash_speed.webapp import server

    out = tmp_path / "hide_out"
    server.S.state["out_root"] = str(out)
    for name in ("good", "bad"):
        (out / name).mkdir(parents=True)
        pd.DataFrame([{"shot": name, "speed_initial_kmh": 200.0, "speed_mean_path_kmh": 100.0}]).to_csv(out / name / "result.csv", index=False)

    def hidden():
        return {r["shot"]: r["hidden"] for r in client.get("/api/results").get_json()["rows"]}

    assert hidden() == {"good": False, "bad": False}
    assert client.post("/api/results/hide", json={"dir": str(out / "bad"), "hide": True}).get_json()["ok"]
    assert hidden() == {"good": False, "bad": True} and (out / "bad" / "result.csv").exists()
    assert cli.main(["summarize", "--results", str(out), "--out", str(out / "summary.csv")]) == 0
    shots = set(pd.read_csv(out / "summary.csv").shot.str.strip())
    assert "good" in shots and "bad" not in shots
    later = (out / "bad" / "result.csv").stat().st_mtime + 10
    os.utime(out / "bad" / "result.csv", (later, later))                       # 同じ場所に解析し直した
    assert hidden()["bad"] is False
    client.post("/api/results/hide", json={"dir": str(out / "good"), "hide": True})
    assert client.post("/api/results/hide", json={"dir": str(out / "good"), "hide": False}).get_json()["ok"]
    assert hidden()["good"] is False
    for d in (str(tmp_path), str(out / "none"), "", None):                     # 保存先の外・ない所には印を置かない
        assert not client.post("/api/results/hide", json={"dir": d, "hide": True}).get_json()["ok"]


def test_queue_folder_defaults_to_the_open_video(client, tmp_path, monkeypatch):
    """「まとめて解析」のフォルダは、まだ選んでいなければ開いている動画の所（N45）。"""
    from smash_speed.webapp import server

    monkeypatch.setattr(server, "PROJECT_ROOT", tmp_path)
    server.S.state.pop("videos_dir", None)
    server.S.state["video"] = str(tmp_path / "movies" / "a.mp4")
    assert server.videos_dir() == str(tmp_path / "movies")
    server.S.state["videos_dir"] = str(tmp_path / "other")
    assert server.videos_dir() == str(tmp_path / "other")
