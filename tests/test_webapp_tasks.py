"""画面から始めた処理の動かし方：中止・同時に始めない・画面を開き直しても様子が分かる（N1）。"""

import json
import os
import subprocess
import time

import pytest

from smash_speed.webapp import keep, server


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


# --- 解析し直しを途中で止めたとき（N5） ---

def _old_result(d):
    d.mkdir(parents=True)
    (d / "shot_list.json").write_text('{"n_hits": 5}', encoding="utf-8")
    (d / "shots.csv").write_text("前の表", encoding="utf-8")
    (d / "calibration_agent.json").write_text("人が見る合わせ", encoding="utf-8")
    os.utime(d / "shots.csv", (1_700_000_000, 1_700_000_000))


def _rewrite(d, sleep: float) -> list[str]:
    code = (f"import time,pathlib\nd=pathlib.Path({str(d)!r})\nd.joinpath('shots.csv').write_text('途中', encoding='utf-8')\n"
            f"d.joinpath('players.csv').write_text('新')\nprint('wrote',flush=True)\ntime.sleep({sleep})\n"
            "d.joinpath('shot_list.json').write_text('{\"n_hits\": 9}')")
    return [server.python_exe(), "-c", code]


def test_previous_result_comes_back_when_reanalysis_is_stopped(client, tmp_path):
    d = tmp_path / "out" / "A_shots"
    _old_result(d)
    t = server.start_task("解析し直し", [_rewrite(d, 60)], **server._redo(d, "shot_list.json"))
    _wait(lambda: "wrote" in t.lines)
    assert (d / "shots.csv").read_text(encoding="utf-8") == "途中"
    (d / "calibration_agent.json").write_text("解析の間に直した", encoding="utf-8")
    t.cancel()
    _wait(lambda: t.status != "running")
    assert t.status == "cancelled" and any("前の結果に戻しました" in x for x in t.lines)
    assert (d / "shots.csv").read_text(encoding="utf-8") == "前の表"
    assert (d / "shots.csv").stat().st_mtime == 1_700_000_000
    assert (d / "calibration_agent.json").read_text(encoding="utf-8") == "解析の間に直した"
    assert not (d / keep.BEFORE_FILE).exists()


def test_new_result_stays_when_reanalysis_finishes(client, tmp_path):
    d = tmp_path / "out" / "A_shots"
    _old_result(d)
    t = server.start_task("解析し直し", [_rewrite(d, 0)], **server._redo(d, "shot_list.json"))
    _wait(lambda: t.status != "running")
    assert t.status == "done" and (d / "shots.csv").read_text(encoding="utf-8") == "途中"
    assert not (d / keep.BEFORE_FILE).exists()
    assert server._redo(tmp_path / "まだ", "shot_list.json") == {}          # はじめての解析では何もしない


def test_result_is_settled_after_the_app_died(client, tmp_path):
    """アプリごと落ちて写しが残っていたら、次に見るときに前の結果に戻す。解析が終わっていれば新しい結果のまま。"""
    d = tmp_path / "out" / "A_shots"
    _old_result(d)
    keep.keep(d)
    (d / "shots.csv").write_text("途中", encoding="utf-8")
    server._settled(d, "shot_list.json")
    assert (d / "shots.csv").read_text(encoding="utf-8") == "前の表"
    keep.keep(d)
    (d / "shots.csv").write_text("新しい表", encoding="utf-8")
    (d / "shot_list.json").write_text("{}", encoding="utf-8")
    later = time.time() + 5
    os.utime(d / "shot_list.json", (later, later))
    server._settled(d, "shot_list.json")
    assert (d / "shots.csv").read_text(encoding="utf-8") == "新しい表" and not (d / keep.BEFORE_FILE).exists()
    (d / keep.BEFORE_FILE).write_bytes(b"PK broken")                        # 写しの途中で落ちた
    keep.keep(d)
    keep.restore(d)
    assert (d / "shots.csv").read_text(encoding="utf-8") == "新しい表"


def test_a_file_open_in_another_app_does_not_lose_the_old_result(client, tmp_path, monkeypatch):
    """戻すときに 1 つでも開かれていて止まっても、写しは残り、閉じた後に見ると全部戻る。"""
    d = tmp_path / "out" / "A_shots"
    _old_result(d)
    keep.keep(d)
    (d / "shots.csv").write_text("新しい表", encoding="utf-8")
    (d / "shot_list.json").write_text("新しいまとめ", encoding="utf-8")
    later = time.time() - 0.5                                               # 最後のファイルまで書いた後に止めた
    os.utime(d / keep.BEFORE_FILE, (later - 5, later - 5))
    os.utime(d / "shot_list.json", (later, later))
    real = os.replace

    def locked(a, b):
        if str(b).endswith("shots.csv"):
            raise PermissionError(b)
        return real(a, b)
    with monkeypatch.context() as m:
        m.setattr(keep.os, "replace", locked)
        with pytest.raises(PermissionError):
            keep.restore(d)
        server._settled(d, "shot_list.json")                                # 開いたままでも、写しは消さない
        assert (d / keep.BEFORE_FILE).exists()
    server._settled(d, "shot_list.json")
    assert (d / "shots.csv").read_text(encoding="utf-8") == "前の表"
    assert json.loads((d / "shot_list.json").read_text(encoding="utf-8")) == {"n_hits": 5}
    assert not (d / keep.BEFORE_FILE).exists()


def test_pc_stays_awake_only_while_running_and_only_when_chosen(client, monkeypatch):
    calls = []
    monkeypatch.setattr(server, "_stay_awake", lambda on: calls.append(on) or True)
    py = server.python_exe()
    t = server.start_task("選んでいない", [[py, "-c", "pass"]])
    _wait(lambda: t.status != "running")
    assert calls == []
    server.S.state["keep_awake"] = True
    t = server.start_task("選んだ", [[py, "-c", "raise SystemExit(1)"]])      # 失敗しても元に戻す
    _wait(lambda: t.status != "running")
    assert t.status == "failed" and calls == [True, False]


@pytest.mark.skipif(os.name != "nt", reason="Windows だけの働き")
def test_windows_accepts_the_stay_awake_request():
    assert server._stay_awake(True)
    assert server._stay_awake(False)


def test_storage_tells_the_size_of_sent_videos(client, tmp_path, monkeypatch):
    """スマホから送った動画の本数・大きさ・場所が分かる。フォルダがなければ 0（N20）。"""
    monkeypatch.setattr(server, "UPLOAD_DIR", tmp_path / "uploads")
    g = client.get("/api/storage").get_json()
    assert (g["uploads"], g["n_uploads"]) == (0, 0)
    (tmp_path / "uploads").mkdir()
    for n in ("a.mov", "b.mov"):
        (tmp_path / "uploads" / n).write_bytes(b"x" * 50)
    g = client.get("/api/storage").get_json()
    assert (g["uploads"], g["n_uploads"], g["uploads_dir"]) == (100, 2, str(tmp_path / "uploads"))


def test_only_extracted_audio_can_be_cleared(client, tmp_path):
    """消すのは解析が取り出した音だけ。結果・ラベル・ほかの音・保存先の外には触らない。処理の間は消さない（N10）。"""
    out = tmp_path / "out"
    keepers = [out / "A_shots" / "shots.csv", out / "A_calibration.json", out / "synthetic_80mps" / "synthetic.wav", tmp_path / "audio.wav"]
    wavs = [out / "A_shots" / "audio.wav", out / "drills" / "B" / "audio.wav"]
    for p in keepers + wavs:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 100)
    g = client.get("/api/storage").get_json()
    assert (g["total"], g["audio"], g["n_audio"]) == (500, 200, 2)
    t = server.start_task("解析中", [_sleep()])
    assert client.post("/api/storage/clear_audio").status_code == 409 and all(p.exists() for p in wavs)
    t.cancel()
    _wait(lambda: t.status != "running")
    r = client.post("/api/storage/clear_audio").get_json()
    assert (r["n"], r["freed"]) == (2, 200)
    assert all(p.exists() for p in keepers) and not any(p.exists() for p in wavs)


def test_time_left_follows_the_real_pace(monkeypatch):
    """残り時間：1 つの処理は目安 − 経過。まとめて解析は、終わった動画の速さで残りを直す。目安がなければ出さない（N34）。"""
    monkeypatch.setattr(server.threading, "Thread", lambda **k: type("T", (), {"start": lambda self: None})())
    t = server.Task("x", [["python", "a"]])
    assert t.left_s() is None and t.info()["left_s"] is None
    t.est_s = [600.0]
    assert t.left_s(t.started + 100) == 500 and t.left_s(t.started + 900) == 0
    q = server.Task("q", [["python", "-c", "x"]] * 3)
    q.est_s = [100.0, 200.0, 300.0]
    assert q.left_s() == 600
    q.item_t = [1000.0]
    assert q.left_s(1040.0) == 60 + 500
    q.item_t = [1000.0, 1200.0]                     # 1 本目は目安の 2 倍かかった
    assert q.left_s(1300.0) == (400 - 100) + 600
    q.status = "done"
    assert q.left_s() is None
    js = {f: (server.Path(server.__file__).parent / "static" / f).read_text(encoding="utf-8") for f in ("shots.js", "fastest.js")}
    assert js["shots.js"].count("guess_min:") == 2 and "guess_min:" in js["fastest.js"]      # 画面の目安を渡す


def test_time_left_from_the_guess_on_the_screen(tmp_path, monkeypatch):
    """ショットの一覧など、画面に目安を出していた解析でも、残り時間が出る。おかしな値は使わない。"""
    monkeypatch.setattr(server, "S", server.Session())
    monkeypatch.setattr(server.threading, "Thread", lambda **k: type("T", (), {"start": lambda self: None})())
    monkeypatch.setattr(server, "TASKS", {})
    monkeypatch.setattr(server, "busy", lambda: False)
    server.S.state = {"out_root": str(tmp_path)}
    for guess, want in ((10, [600.0]), ("x", []), (-1, []), (None, [])):
        t = server.app.test_client().post("/api/run/summarize", json={"guess_min": guess}).get_json()["task"]
        assert server.TASKS[t].est_s == want
