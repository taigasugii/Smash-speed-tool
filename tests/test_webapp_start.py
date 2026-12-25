"""起動と終了：番号がふさがっているとき・画面を閉じたとき・PC がスリープしたとき（N11）。"""

import http.server
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from smash_speed.webapp import server


@pytest.fixture()
def session(monkeypatch):
    monkeypatch.setattr(server, "S", server.Session())
    return server.S


def _serve(body: bytes):
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


def test_uses_the_next_port_when_another_program_has_ours(monkeypatch):
    other = _serve(b"<html>another program</html>")
    port = other.server_address[1]
    monkeypatch.setattr(server, "DEFAULT_PORT", port)
    try:
        p, running = server._choose_port(None)
        assert p > port and not running
        for kw in ({"port": port}, {"port": None, "remote": True}):     # 番号を決めてあるとき・スマホから使うときは、勝手に変えない
            with pytest.raises(SystemExit, match="起動できません"):
                server._choose_port(**kw)
    finally:
        other.shutdown()
        other.server_close()


def test_opens_the_running_app_instead_of_a_second_one():
    mine = _serve(b'{"ok": true, "app": "smash-speed-web"}')
    port = mine.server_address[1]
    try:
        assert server._choose_port(port) == (port, True)
    finally:
        mine.shutdown()
        mine.server_close()
    slow = socket.create_server(("127.0.0.1", 0))        # 返事が遅いだけのときも、2 つ目は起動しない
    try:
        assert server._is_this_app(slow.getsockname()[1])
    finally:
        slow.close()


def test_quits_only_after_the_screen_is_closed(session):
    client = server.app.test_client()
    client.get("/api/ping")
    t = session.last_ping
    q = server._should_quit
    assert not q(t + 1000, t + 990)                       # 返事がないだけ（ブラウザがタブを休ませた）なら、しばらく待つ
    assert q(t + 3700, t + 3690)
    assert client.post("/api/bye").get_json()["ok"]
    assert not q(t + 100, t + 90) and q(t + 130, t + 115)
    client.get("/api/ping")                               # 開き直した・ほかのタブが開いている
    assert not session.left


def test_pc_sleep_does_not_count_as_closed(session):
    client = server.app.test_client()
    client.get("/api/ping")
    t = session.last_ping
    assert not server._should_quit(t + 8 * 3600, t + 10)  # 8 時間のスリープ
    assert not server._should_quit(t + 8 * 3600 + 15, t + 8 * 3600)


def test_failure_to_start_is_shown_in_a_window(tmp_path):
    """黒い画面なし（stderr なし）で失敗したら、小さな窓で理由を出す。"""
    code = f"""
import ctypes, pathlib, runpy, sys, types
said = []
class U:
    def MessageBoxW(self, *a): said.append(a[1])
ctypes.windll = types.SimpleNamespace(user32=U())
sys.platform = "win32"
import smash_speed.config as c
c.PROJECT_ROOT = pathlib.Path({str(tmp_path)!r})
sys.modules["smash_speed.webapp.server"] = None          # 部品が足りないのと同じ失敗
sys.argv = ["x"]
err, sys.stderr = sys.stderr, None
try:
    runpy.run_module("smash_speed.webapp", run_name="__main__")
except ImportError:
    pass
sys.stdout.reconfigure(encoding="utf-8")
print(said[0])
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert "起動できませんでした" in r.stdout and "セットアップ" in r.stdout, r.stderr
    assert (tmp_path / "outputs" / "gui_error.log").exists()


@pytest.mark.parametrize("headers, status", [
    ({}, 200),                                                                           # コマンドからの操作・古いブラウザ
    ({"Origin": "http://127.0.0.1:8765", "Host": "127.0.0.1:8765", "Sec-Fetch-Site": "same-origin"}, 200),
    ({"Origin": "http://100.64.0.9:8765", "Host": "100.64.0.9:8765"}, 200),              # スマホ（Tailscale）
    ({"Origin": "http://desk.tail1.ts.net:8765", "Host": "desk.tail1.ts.net:8765"}, 200),
    ({"Origin": "https://example.com", "Host": "127.0.0.1:8765"}, 403),
    ({"Origin": "null", "Host": "127.0.0.1:8765"}, 403),
    ({"Origin": "http://127.0.0.1:9999", "Host": "127.0.0.1:8765"}, 403),                # この PC の別のアプリ
    ({"Sec-Fetch-Site": "cross-site", "Host": "127.0.0.1:8765"}, 403),
    ({"Origin": "http://example.com:8765", "Host": "example.com:8765"}, 403),            # 名前をこの PC に向けた別のサイト
])
def test_only_our_own_pages_can_operate(session, headers, status):
    """別のサイトからの操作は断る（N13）。"""
    client = server.app.test_client()
    assert client.post("/api/bye", headers=headers).status_code == status
    assert session.left == (status == 200)


def test_other_names_cannot_read_results(session):
    client = server.app.test_client()
    assert client.get("/api/ping", headers={"Host": "example.com"}).status_code == 403
    assert client.get("/api/ping", headers={"Host": "[::1]:8765"}).status_code == 200


def test_a_reopened_app_can_be_told_from_the_old_one():
    """前から開いていた画面が、アプリの開き直しに気付ける（N21）。同じアプリの間は変わらない。"""
    client = server.app.test_client()
    run = client.get("/api/state").get_json()["run"]
    assert run and client.get("/api/ping").get_json()["run"] == run == server.RUN_ID
    js = (Path(server.__file__).parent / "static" / "main.js").read_text(encoding="utf-8")
    assert "App.run = s.run" in js
