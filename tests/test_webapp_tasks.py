"""画面から始めた処理の動かし方：中止・同時に始めない・画面を開き直しても様子が分かる（N1）。"""

import os
import subprocess
import time

import pytest

from smash_speed.webapp import server


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(server, "S", server.Session())
    monkeypatch.setattr(server, "TASKS", {})
    server.S.state = {"out_root": str(tmp_path / "out")}
    yield server.app.test_client()
    for t in server.TASKS.values():
        t.cancel()


def _wait(cond, s=20.0):
    t0 = time.time()
    while not cond():
        assert time.time() - t0 < s, "時間内に終わりません"
        time.sleep(0.05)


def _alive(pid: int) -> bool:
    if os.name == "nt":
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, errors="replace")
        return str(pid) in r.stdout
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _sleep(s: float = 60) -> list[str]:
    return [server.python_exe(), "-c", f"import time; print('start', flush=True); time.sleep({s})"]


def test_cancel_stops_the_worker_processes_too(client):
    """計算用のプロセスも止まり、「中止しました」になる（前は残ったプロセスが終わるまで「実行中」のままだった）。"""
    code = ("import subprocess,sys,time\np=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])\n"
            "print('pid',p.pid,flush=True)\ntime.sleep(60)")
    t = server.start_task("親子", [[server.python_exe(), "-c", code]])
    _wait(lambda: any(x.startswith("pid") for x in t.lines))
    pid = int(next(x for x in t.lines if x.startswith("pid")).split()[1])
    assert _alive(pid)
    assert client.post(f"/api/task/{t.id}/cancel").get_json()["ok"]
    _wait(lambda: t.status != "running")
    assert t.status == "cancelled"
    _wait(lambda: not _alive(pid))


def test_running_task_is_found_after_reopening_the_screen(client):
    assert client.get("/api/task").get_json()["task"] is None
    assert client.get("/api/ping").get_json()["task"] is None
    t = server.start_task("長い処理", [_sleep()])
    g = client.get("/api/task").get_json()["task"]
    assert g["id"] == t.id and g["title"] == "長い処理" and g["status"] == "running"
    p = client.get("/api/ping").get_json()
    assert p["busy"] and p["task"] == t.id
    t.cancel()
    _wait(lambda: t.status != "running")
    assert client.get("/api/task").get_json()["task"] is None
    e = client.get(f"/api/task/{t.id}").get_json()["elapsed_s"]     # 止まった後は時間が進まない
    time.sleep(0.3)
    assert client.get(f"/api/task/{t.id}").get_json()["elapsed_s"] == e


def test_second_task_cannot_start_at_the_same_time(client):
    """確かめてから始めるまでの間に別の画面から始められても、2 つは動かない。"""
    server.start_task("1 つ目", [_sleep()])
    with pytest.raises(server.TaskBusy):
        server.start_task("2 つ目", [_sleep()])
    r = client.post("/api/run/validate_synthetic", json={"n": 1})
    assert r.status_code == 400 and "実行中" in r.get_json()["error"]


def test_queue_progress_counts_videos(client):
    """まとめて解析では、いま何本目かが分かる（失敗した動画があっても数える）。"""
    py = server.python_exe()
    head = [[py, "-c", f"print('▶ {n}', flush=True)"] for n in ("a.mp4", "b.mp4")]
    bad = [py, "-m", "no_such_module_xyz"]
    t = server.Task("まとめて", [head[0], bad, head[1]], keep_going=True)
    _wait(lambda: t.status != "running")
    assert (t.item, t.n_items, t.item_name, t.status) == (2, 2, "b.mp4", "failed")


def test_log_is_returned_once(client):
    py = server.python_exe()
    t = server.start_task("ログ", [[py, "-c", "print('a'); print('b')"]])
    _wait(lambda: t.status != "running")
    r = client.get(f"/api/task/{t.id}?since=0").get_json()
    assert [x for x in r["lines"] if x in "ab"] == ["a", "b"]
    assert client.get(f"/api/task/{t.id}?since={r['n']}").get_json()["lines"] == []


def test_changes_are_refused_when_another_screen_opened_a_different_video(client, tmp_path, monkeypatch):
    """別の画面で動画が変わった後に、前の動画を見ている画面から保存・解析しても、別の動画には付かない（N2）。"""
    from types import SimpleNamespace
    from urllib.parse import quote

    a, b = str(tmp_path / "動画 A.mp4"), str(tmp_path / "動画 B.mp4")
    monkeypatch.setattr(server.S, "meta", SimpleNamespace(path=b))
    server.S.state["start"] = 1.0
    old, now = {"X-Video": quote(a, safe="")}, {"X-Video": quote(b, safe="")}
    for url in ("/api/state", "/api/calib/save", "/api/run/shots", "/api/drill/kind", "/api/labels"):
        r = client.post(url, json={"start": 9.0}, headers=old)
        assert r.status_code == 409 and r.get_json()["video_changed"] == b, url
    assert server.S.state["start"] == 1.0
    assert client.post("/api/state", json={"start": 2.0}, headers=now).get_json()["ok"]
    assert client.post("/api/state", json={"start": 3.0}).get_json()["ok"]        # 動画を開いていない画面（設定など）
    assert server.S.state["start"] == 3.0
    r = client.post("/api/video", json={"path": a}, headers=old)                   # 前の動画に戻すのは断らない
    assert "video_changed" not in r.get_json()
    assert client.get("/api/ping").get_json()["video"] == b


def test_history_screen_tells_what_was_left_out(client, tmp_path):
    """記録の推移の画面に、入れなかった記録の数と理由を返す（``history.html`` の下と同じ。N4）。"""
    d = tmp_path / "out" / "A_shots"
    d.mkdir(parents=True)
    (d / "shot_list.json").write_text('{"video": "A.mp4", "recor', encoding="utf-8")     # 書きかけ
    r = client.post("/api/history").get_json()
    assert r["ok"] and r["n_days"] == 0
    assert [x["where"] for x in r["skipped"]] == ["A_shots"] and "ありません" in r["skipped"][0]["reason"]
