"""うまくいかなかった理由を、画面を使う人の言葉で出す（N6）。"""

import time

import pytest

from smash_speed.errors import AnalysisError
from smash_speed.webapp import explain, server


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(server, "S", server.Session())
    monkeypatch.setattr(server, "TASKS", {})
    server.S.state = {"out_root": str(tmp_path / "out")}
    yield server.app.test_client()


def _run(cmds, **kw):
    t = server.Task("処理", cmds, **kw)
    t0 = time.time()
    while t.status == "running":
        assert time.time() - t0 < 30
        time.sleep(0.05)
    return t


@pytest.mark.parametrize("line, word", [
    ("OSError: [Errno 28] No space left on device", "空きがありません"),
    ("PermissionError: [WinError 32] プロセスはファイルにアクセスできません。別のプロセスが使用中です。: 'shots.csv'", "ほかのアプリが開いて"),
    ("PermissionError: [Errno 13] Permission denied: 'history.csv'", "書き込めません"),
    ("subprocess.CalledProcessError: Command '['C:\\\\bin\\\\ffprobe.EXE', 'a.mp4']' returned non-zero exit status 1.", "読めませんでした"),
    ("numpy.core._exceptions.MemoryError: Unable to allocate 1.2 GiB", "メモリ"),
    ("json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)", "壊れていて"),
    ("FileNotFoundError: [Errno 2] No such file or directory: 'v.mp4'", "見つかりません"),
])
def test_common_causes_have_plain_words_and_a_next_step(line, word):
    w = explain.failure(["Traceback (most recent call last):", '  File "x.py", line 1', line])
    assert word in w["message"] and w["hints"][0].endswith("ください。")
    assert not any(x in w["message"] + w["hints"][0] for x in ("Error", "WinError", "Traceback"))


def test_reasons_given_by_the_analysis_come_first():
    e = AnalysisError("シャトルがほとんど見つかりませんでした。", ["シャトルが写っている動画かを確かめてください。"])
    assert explain.failure(["No such file or directory", *e.report_lines()]) == {
        "message": "シャトルがほとんど見つかりませんでした。", "hints": ["シャトルが写っている動画かを確かめてください。"]}
    assert explain.failure(["smash_speed.errors.AnalysisError: 動画の大きさが分かりませんでした。"])["message"] == "動画の大きさが分かりませんでした。"
    w = explain.failure(["[エラー] 予期しないエラーで止まりました（KeyError: 'x'）", "[対処] 上の詳細をコピーして開発者に伝えてください。"])
    assert w["message"] == explain.UNEXPECTED and "KeyError" not in w["hints"][0]


def test_broken_and_missing_videos(client, tmp_path):
    (tmp_path / "bad.mp4").write_bytes(b"hello")
    r = client.post("/api/video", json={"path": str(tmp_path / "bad.mp4")})
    assert r.status_code == 400 and "読めませんでした" in r.get_json()["error"] and "ffprobe" not in r.get_json()["error"]
    assert "選び直して" in client.post("/api/video", json={"path": str(tmp_path / "nai.mp4")}).get_json()["error"]
    server.S.state["video"] = str(tmp_path / "nai.mp4")            # 開いた後に動かした
    for kind in ("onsets", "drill", "shots"):
        r = client.post(f"/api/run/{kind}", json={})
        assert r.status_code == 400 and r.get_json()["error"] == server.VIDEO_GONE, kind


def test_queue_tells_which_video_failed_and_why(client):
    py = server.python_exe()
    bad = [py, "-m", "json.tool", "no_such_file_xyz.json"]
    cmds = [[py, "-c", "print('▶ a.mp4', flush=True)"], bad, [py, "-c", "print('▶ b.mp4', flush=True)"], [py, "-m", "this"]]
    t = _run(cmds, keep_going=True)
    w = t.info()["why"]
    assert t.status == "failed" and len(w["hints"]) == 1 and w["hints"][0].startswith("a.mp4：使うファイルが見つかりません")
    assert _run([[py, "-m", "this"]]).info()["why"] is None


def test_a_broken_calibration_does_not_lock_the_video(client, tmp_path, monkeypatch):
    """コート合わせのファイルが壊れていても動画は開け、合わせ直すように言う（前は動画ごと開けなかった）。"""
    from types import SimpleNamespace

    monkeypatch.setattr(server.S, "meta", SimpleNamespace(path="v.mp4", width=64, height=36))
    c = tmp_path / "v_calibration.json"
    server.S.state["calib"] = str(c)
    for text in ("{bad", "{}", "[]"):
        c.write_text(text, encoding="utf-8")
        assert "もう一度合わせて" in server.load_camera()["error"], text
