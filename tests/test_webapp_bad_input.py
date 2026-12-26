"""入れまちがいと、つながっていない保存先（N22）。"""

import pytest

from smash_speed.webapp import server

from tests.test_webapp_remember import _open, client  # noqa: F401


@pytest.mark.parametrize("typed, want", [("２４０", 240), ("240fps", 240), (" 120 ", 120), ("59.94", 59.94), ("", 30), (None, 30), (0, 30)])
def test_capture_fps_as_people_type_it(client, tmp_path, typed, want):  # noqa: F811
    assert _open(client, tmp_path / "A.mp4", capture_fps=typed)["meta"]["capture_fps"] == want


@pytest.mark.parametrize("typed", [-30, "速い", "2 4 0", 3, "1e9"])
def test_impossible_capture_fps_is_refused_and_nothing_changes(client, tmp_path, typed):  # noqa: F811
    a = tmp_path / "A.mp4"
    _open(client, a, capture_fps=240)
    r = client.post("/api/video", json={"path": str(a), "capture_fps": typed}).get_json()
    assert not r["ok"] and "撮影 fps" in r["error"]
    assert client.get("/api/state").get_json()["state"]["capture_fps"] == 240


def test_path_copied_with_quotes(client, tmp_path):  # noqa: F811
    r = _open(client, f'"{tmp_path / "A.mp4"}"')
    assert r["state"]["video"] == str(tmp_path / "A.mp4")
    client.post("/api/state", json={"videos_dir": f'"{tmp_path}"', "shot": "朝 1 本目"})
    s = client.get("/api/state").get_json()["state"]
    assert s["videos_dir"] == str(tmp_path) and s["shot"] == "朝 1 本目"


def test_disconnected_output_folder_is_named(client, tmp_path, monkeypatch):  # noqa: F811
    """保存先が使えないことを、ホームと解析を始めるときに伝える。まだないフォルダは、作れるので問題にしない。"""
    _open(client, tmp_path / "A.mp4")
    assert client.get("/api/home").get_json()["out_problem"] is None
    (tmp_path / "file").write_text("x")
    server.S.state["out_root"] = str(tmp_path / "file" / "out")            # つながっていないドライブの代わり（作れない場所）
    assert "保存先" in client.get("/api/home").get_json()["out_problem"]
    r = client.post("/api/run/drill", json={}).get_json()
    assert not r["ok"] and "保存先" in r["error"] and not server.TASKS
