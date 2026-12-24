"""スマッシュ 1 本の解析の結果を、別のスマッシュの解析で上書きしない・別の動画の結果にしない（N18）。"""

import json
import sys
from pathlib import Path

import pytest

from smash_speed.webapp import server

from tests.test_webapp_remember import _open, client  # noqa: F401


def _result(d, video, t):
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.csv").write_text(f"shot,t_impact_s,video\n{d.name},{t},{video}\n", encoding="utf-8")


def test_same_name_for_another_smash_gets_a_number(tmp_path):
    def where(name, video, a, b):
        return server._result_dir(tmp_path, name, video, a, b).name

    assert where("朝の練習", "v/A.mp4", 1, 2) == "朝の練習"
    _result(tmp_path / "朝の練習", "v/A.mp4", 1.4)
    assert where("朝の練習", "moved/A.mp4", 1.1, 2) == "朝の練習"            # 同じスマッシュのやり直し（動画を動かしていても）
    assert where("朝の練習", "v/A.mp4", 7, 8) == "朝の練習 (2)"
    assert where("朝の練習", "v/B.mp4", 1, 2) == "朝の練習 (2)"
    _result(tmp_path / "朝の練習 (2)", "v/A.mp4", 7.5)
    assert where("朝の練習", "v/A.mp4", 7, 8) == "朝の練習 (2)" and where("朝の練習", "v/A.mp4", 20, 21) == "朝の練習 (3)"
    (tmp_path / "x_shots").mkdir()
    (tmp_path / "x_shots" / "shot_list.json").write_text("{}", encoding="utf-8")
    assert where("x_shots", "v/A.mp4", 1, 2) == "x_shots (2)"                 # 別の種類の解析の結果
    (tmp_path / "half").mkdir()
    (tmp_path / "half" / "video_meta.json").write_text("{}", encoding="utf-8")
    assert where("half", "v/A.mp4", 1, 2) == "half"                          # 途中で止まった解析の続き


@pytest.mark.parametrize("name, want", [("a/b", "a_b"), ("..", ""), ("../../x", "_.._x"), ("  ", ""), ("con", "_con"), ("C:\\x", "C__x"),
                                        ("スマッシュ 1.", "スマッシュ 1"), ("???", ""), ("x" * 300, "x" * 100)])
def test_names_become_safe_folder_names(name, want):
    assert server._file_name(name) == want


@pytest.fixture()
def analyze(client, tmp_path, monkeypatch):  # noqa: F811
    """本当の解析の代わりに、すぐ終わるコマンドを使う。"""
    a = tmp_path / "A.mp4"
    _open(client, a)
    cal = tmp_path / "cal.json"
    cal.write_text("{}", encoding="utf-8")

    def run(code, **state):
        client.post("/api/state", json={"start": 1.0, "end": 2.0, "calib": str(cal), "calib_video": str(a), "shot": "s1", **state})
        monkeypatch.setattr(server, "cli", lambda *x: [sys.executable, "-c", code, *[str(v) for v in x]])
        r = client.post("/api/run/analyze", json={}).get_json()
        assert r["ok"], r
        return server.TASKS[r["task"]]

    return run


WRITE = ("import sys, pathlib; d = pathlib.Path(sys.argv[sys.argv.index('--out') + 1]); d.mkdir(parents=True, exist_ok=True); "
         "(d / 'result.csv').write_text('shot,t_impact_s,video\\ns1,1.4,A.mp4\\n')")


def _finish(t):
    import time

    t0 = time.time()
    while t.status == "running":
        assert time.time() - t0 < 30
        time.sleep(0.05)
    return t.status


def test_result_belongs_to_its_own_video(client, analyze, tmp_path):  # noqa: F811
    """解析の間に別の動画を開いても、結果は解析した動画に付く。"""
    t = analyze("import time; time.sleep(1.5); " + WRITE)
    _open(client, tmp_path / "B.mp4")
    assert _finish(t) == "done"
    s = client.get("/api/state").get_json()["state"]
    assert not s["last_result"] and not s["last_result_ok"]
    s = _open(client, tmp_path / "A.mp4")["state"]
    assert s["last_result"].endswith("s1") and s["last_result_ok"] and s["start"] == 1.0
    assert client.get("/api/result").get_json()["row"]["shot"] == "s1"


def test_failed_redo_keeps_the_previous_result(client, analyze):  # noqa: F811
    assert _finish(analyze(WRITE)) == "done"
    d = json.loads(json.dumps(client.get("/api/state").get_json()["state"]))["last_result"]
    assert _finish(analyze(WRITE.replace("1.4", "9.9") + "; sys.exit(1)")) == "failed"
    s = client.get("/api/state").get_json()["state"]
    assert s["last_result"] == d and s["last_result_ok"]
    assert client.get("/api/result").get_json()["row"]["t_impact_s"] == 1.4


def test_hit_sounds_belong_to_their_own_video(client, tmp_path, monkeypatch):  # noqa: F811
    """打球音を探している間に別の動画を開いたら、その動画の候補にしない（N24）。"""
    _open(client, tmp_path / "A.mp4")
    monkeypatch.setattr(server, "cli", lambda *x: [sys.executable, "-c", "print('1.5,30')"])
    tid = client.post("/api/run/onsets", json={}).get_json()["task"]
    assert _finish(server.TASKS[tid]) == "done"
    _open(client, tmp_path / "B.mp4")
    assert client.get(f"/api/onsets?task={tid}").get_json()["rows"] == [[1.5, 30.0]]
    assert not server.S.state.get("onsets")
    _open(client, tmp_path / "A.mp4")
    client.get(f"/api/onsets?task={tid}")
    assert server.S.state["onsets"] == {"video": server.S.meta.path, "rows": [[1.5, 30.0]]}


@pytest.mark.parametrize("start, end", [(0.0, 1093.3), (0.0, 20.5), (5.0, 5.0), (6.0, 5.0), (None, 5.0), (1.0, None)])
def test_one_smash_cannot_be_the_whole_video(client, tmp_path, monkeypatch, start, end):  # noqa: F811
    """スマッシュ 1 本の解析は、動画全体のような長い区間・決めていない区間では始めない（N37。42 分かけて失敗した記録があった）。"""
    _open(client, tmp_path / "A.mp4")
    cal = tmp_path / "cal.json"
    cal.write_text("{}", encoding="utf-8")
    client.post("/api/state", json={"start": start, "end": end, "calib": str(cal)})
    monkeypatch.setattr(server, "start_task", lambda *a, **k: pytest.fail("始めてはいけない"))
    r = client.post("/api/run/analyze", json={}).get_json()
    assert not r["ok"] and "いちばん速いスマッシュ" in r["error"]
    core = (Path(server.__file__).parent / "static" / "core.js").read_text(encoding="utf-8")
    assert f"const ONE_SMASH_MAX_S = {server.ONE_SMASH_MAX_S:.0f};" in core


def test_result_knows_if_it_is_the_current_one(client, analyze):  # noqa: F811
    """次にすることのボタンは、いまの結果にだけ出す（一覧から開いた古い結果には出さない）（N41）。"""
    t = analyze(WRITE)
    assert _finish(t) == "done"
    now = client.get("/api/result").get_json()
    assert now["current"]
    old = Path(now["dir"]).with_name("old")
    old.mkdir()
    (old / "result.csv").write_text((Path(now["dir"]) / "result.csv").read_text())
    assert not client.get("/api/result", query_string={"dir": str(old)}).get_json()["current"]


def test_manual_impact_needs_a_time(client, analyze):  # noqa: F811
    """打点時刻を「手動」にして時刻を入れていないときは、始める前に知らせる（前は途中で分かりにくい失敗になった）。"""
    assert _finish(analyze(WRITE)) == "done"
    client.post("/api/state", json={"impact_method": "manual", "impact_time": None})
    r = client.post("/api/run/analyze", json={}).get_json()
    assert not r["ok"] and "打点時刻" in r["error"]


def test_old_overlay_is_not_shown_with_a_new_result(client, analyze):  # noqa: F811
    """動画を作らずに解析し直したら、前の回の「結果を描き込んだ動画」を今の結果として出さない（N41）。"""
    import os

    assert _finish(analyze(WRITE)) == "done"
    d = Path(client.get("/api/result").get_json()["dir"])
    (d / "overlay_web.mp4").write_bytes(b"x")
    t = (d / "result.csv").stat().st_mtime
    os.utime(d / "overlay_web.mp4", (t + 5, t + 5))
    assert "overlay" in client.get("/api/result").get_json()["files"]
    os.utime(d / "overlay_web.mp4", (t - 5, t - 5))
    assert "overlay" not in client.get("/api/result").get_json()["files"]
