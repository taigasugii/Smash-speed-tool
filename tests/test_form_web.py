"""フォームを比べる画面（E4）のサーバー側のテスト。"""

import numpy as np
import pytest

from smash_speed.form import FormOptions, analyze
from smash_speed.form_table import main as form_table_main
from tests.test_form import INFO, SWINGS, SessionModel, _frames


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from smash_speed.webapp import server

    monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(server, "S", server.Session())
    server.S.state = {"out_root": str(tmp_path / "out")}
    return server.app.test_client()


def _analyze(out, video="clear_01.mp4"):
    analyze(video, out, FormOptions(), frames=_frames, info=INFO, onsets=[(c + 0.0204, 100.0) for c in SWINGS],
            model=SessionModel(SWINGS), progress=lambda s: None)


def test_form_list_and_pose(client, tmp_path):
    assert client.get("/api/form").get_json()["shots"] == []
    _analyze(tmp_path / "out" / "clear_01_form")
    _analyze(tmp_path / "out" / "clear_02_form", "clear_02.mp4")
    r = client.get("/api/form").get_json()
    assert r["ok"] and len(r["shots"]) == 6
    s = r["shots"][1]
    assert s["id"] == "clear_01_001000" and s["video"] == "clear_01.mp4" and s["date"]
    assert s["features"]["elbow_angle_deg"] == pytest.approx(140.0, abs=3.0)
    assert r["info"][0][0] == "wrist_height_ratio" and len(r["info"][0]) == 3
    p = client.get("/api/form/pose", query_string={"dir": s["dir"], "id": s["id"]}).get_json()
    assert p["ok"] and len(p["t"]) == len(p["xy"]) and len(p["xy"][0]) == 17
    i0 = int(np.argmin(np.abs(np.array(p["t"]))))
    assert p["series"]["elbow"][i0] == pytest.approx(140.0, abs=3.0)
    assert p["height"] > 3 and ["left_shoulder", "right_shoulder"] in [list(e) for e in p["skeleton"]]
    # 出力の場所の外のファイルは読まない
    bad = client.get("/api/form/pose", query_string={"dir": s["dir"], "id": "../../x"})
    assert bad.status_code == 400


def test_form_says_how_many_swings_were_kept(client, tmp_path):
    """候補のうち何本を出せたかを返す（1 本もないときに、画面に理由を出せるように）。"""
    from smash_speed.webapp import server

    server.S.state["video"] = str(tmp_path / "clear_01.mp4")
    assert client.get("/api/form").get_json()["last"] is None
    out = tmp_path / "out" / "clear_01_form"
    _analyze(out)
    assert client.get("/api/form").get_json()["last"] == {"n_candidates": 3, "n_shots": 3, "from": "audio"}
    analyze("clear_01.mp4", out, FormOptions(min_wrist_speed=1e6), frames=_frames, info=INFO,
            onsets=[(c + 0.0204, 100.0) for c in SWINGS], model=SessionModel(SWINGS), progress=lambda s: None)
    r = client.get("/api/form").get_json()
    assert r["shots"] == [] and r["last"]["n_shots"] == 0 and r["last"]["n_candidates"] == 3
    form_table_main([str(out)])          # 0 本でも、続けて動かす表の作り直しで止まらない


def test_score_difference_within_the_jitter_is_not_a_change(client):
    """2 本の点の差は、揺れより大きいときだけ「変わった」とする。お手本が違う・点がないときは比べない（N46）。"""
    from smash_speed.webapp.form_api import compare_scores

    def shot(i, score, ref="お手本"):
        return {"dir": "d", "id": i, "score": score, "reference": ref, "score_low_by": 2.0, "score_sd": 1.0, "fps": 60.0}
    shots = [shot("a", 70.0), shot("b", 72.0), shot("c", 90.0), shot("d", 90.0, "別のお手本"), shot("e", None)]
    r = compare_scores(shots, ("d", "a"), ("d", "b"))
    assert not r["changed"] and r["diff"] == pytest.approx(2.0) and r["margin"] > 2.0
    assert compare_scores(shots, ("d", "a"), ("d", "c"))["verdict"] == "上がった"
    assert all(compare_scores(shots, ("d", "a"), ("d", x)) is None for x in ("d", "e", "ない"))
    r = client.get("/api/form/compare", query_string={"dir_a": "x", "a": "a", "dir_b": "x", "b": "b"}).get_json()
    assert r["ok"] and r["score"] is None


def test_form_run_needs_a_video(client):
    r = client.post("/api/run/form", json={})
    assert r.status_code == 400 and "動画" in r.get_json()["error"]
