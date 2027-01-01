"""開発エージェントの画面の API と、品質チェックの追加チェックの読み込みのテスト。"""

import importlib.util
import json
import os
import re
from pathlib import Path

import pytest

from smash_speed.webapp import agent
from smash_speed.webapp.server import app

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def adir(tmp_path, monkeypatch):
    d = tmp_path / "smash-speed-agent"
    (d / "agent").mkdir(parents=True)
    (d / ".agent").mkdir()
    (d / "agent" / "run.ps1").write_text("# dummy\n", encoding="utf-8")
    monkeypatch.setenv("SMASH_AGENT_DIR", str(d))
    return d


def _w(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def test_not_installed(tmp_path, monkeypatch):
    monkeypatch.setenv("SMASH_AGENT_DIR", str(tmp_path / "none"))
    c = app.test_client()
    assert c.get("/api/agent").get_json()["installed"] is False
    r = c.post("/api/agent/request").get_json()
    assert r["ok"] is False and "見つかりません" in r["error"]


def test_status_history_journal_and_activity(adir):
    st = adir / ".agent"
    log = st / "claude.jsonl"
    log.write_text("\n".join([
        json.dumps({"type": "system"}),
        json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "B2 を始めます"}]}}),
        json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash",
                                                                   "input": {"command": "pytest -q"}}]}}),
    ]), encoding="utf-8")
    _w(st / "status.json", {"state": "running", "task": "B2", "log": str(log)})
    _w(st / "lock.json", {"pid": os.getpid()})
    (st / "history.jsonl").write_text(json.dumps({"start": "20261101-0100", "task": "B1", "result": "done"}) + "\n",
                                      encoding="utf-8")
    (adir / "agent" / "JOURNAL.md").write_text("# 記録\n\n---\n## B1 済み\n", encoding="utf-8")
    (adir / "agent" / "QUESTIONS.md").write_text("## 未回答\n\n- GPU のドライバは？\n\n## 済み\n", encoding="utf-8")
    r = app.test_client().get("/api/agent").get_json()
    assert r["running"] is True and r["status"]["task"] == "B2"
    assert r["history"][0]["task"] == "B1"
    assert r["journal"].startswith("## B1")
    assert "GPU" in r["questions"] and "済み" not in r["questions"]
    assert [a["kind"] for a in r["activity"]] == ["tool", "text"]       # 新しい順
    assert "pytest" in r["activity"][0]["text"]


def test_dead_process_shows_stopped(adir):
    _w(adir / ".agent" / "status.json", {"state": "running"})
    _w(adir / ".agent" / "lock.json", {"pid": 999999})
    r = app.test_client().get("/api/agent").get_json()
    assert r["running"] is False and r["status"]["state"] == "stopped"


def test_request_and_stop_only_write_flag_files(adir):
    c = app.test_client()
    assert c.post("/api/agent/stop").get_json()["ok"] is False           # 動いていないときは止められない
    assert c.post("/api/agent/request").get_json()["ok"] is True
    assert (adir / ".agent" / "REQUEST").exists()
    _w(adir / ".agent" / "lock.json", {"pid": os.getpid()})
    assert c.post("/api/agent/request").get_json()["ok"] is False        # もう動いている
    assert c.post("/api/agent/stop").get_json()["ok"] is True
    assert (adir / ".agent" / "STOP").exists()


def test_pause_and_resume(adir):
    c = app.test_client()
    st = adir / ".agent"
    assert c.get("/api/agent").get_json()["paused"] is False
    assert c.post("/api/agent/pause").get_json()["ok"] is True             # 動いていなくても、夜間の分を止めておける
    assert (st / "PAUSE").exists() and c.get("/api/agent").get_json()["paused"] is True
    assert c.post("/api/agent/resume").get_json()["ok"] is True
    assert not (st / "PAUSE").exists()
    assert c.post("/api/agent/resume").get_json()["ok"] is True            # 2 回押しても困らない
    _w(st / "lock.json", {"pid": os.getpid()})
    _w(st / "status.json", {"state": "running", "mode": "once"})
    r = c.post("/api/agent/pause").get_json()                                # 「1 つ進める」の回は止めない
    assert r["ok"] is False and not (st / "PAUSE").exists()
    _w(st / "status.json", {"state": "running", "mode": "window"})
    assert c.post("/api/agent/pause").get_json()["ok"] is True


def test_paused_state_of_dead_process_shows_stopped(adir):
    _w(adir / ".agent" / "status.json", {"state": "paused"})
    _w(adir / ".agent" / "lock.json", {"pid": 999999})
    assert app.test_client().get("/api/agent").get_json()["status"]["state"] == "stopped"


def test_auto_pause_switch_keeps_other_settings(adir):
    c = app.test_client()
    cfg = adir / ".agent" / "config.json"
    r = c.get("/api/agent").get_json()
    assert r["auto_pause"] is True and r["auto_pause_idle_minutes"] == agent.RESUME_MINUTES   # 既定はオン
    _w(cfg, {"main_repo": "C:\\本体", "notify_url": "", "auto_pause_idle_minutes": 20})
    assert c.post("/api/agent/auto_pause", json={"enabled": False}).get_json()["auto_pause"] is False
    saved = json.loads(cfg.read_text(encoding="utf-8"))
    assert saved == {"main_repo": "C:\\本体", "notify_url": "", "auto_pause_idle_minutes": 20, "auto_pause": False}
    r = c.get("/api/agent").get_json()
    assert r["auto_pause"] is False and r["auto_pause_idle_minutes"] == 20
    c.post("/api/agent/auto_pause", json={"enabled": True})
    assert c.get("/api/agent").get_json()["auto_pause"] is True


def test_alive():
    assert agent.alive(os.getpid())
    assert not agent.alive(None) and not agent.alive(0) and not agent.alive("x")


def _gate():
    spec = importlib.util.spec_from_file_location("eval_gate", ROOT / "agent" / "eval_gate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_extra_checks_are_loaded_and_broken_ones_fail(tmp_path, monkeypatch):
    g = _gate()
    (tmp_path / "check_ok.py").write_text("def run(ctx):\n    return {'ok': True, 'summary': ctx['config']['x']}\n",
                                          encoding="utf-8")
    (tmp_path / "check_broken.py").write_text("def run(ctx):\n    raise RuntimeError('boom')\n", encoding="utf-8")
    (tmp_path / "helper.py").write_text("raise SystemExit\n", encoding="utf-8")   # check_ で始まらないものは読まない
    monkeypatch.setattr(g, "CHECKS", tmp_path)
    res = {r["name"]: r for r in g.run_extra_checks({"x": "よし"})}
    assert set(res) == {"check_ok", "check_broken"}
    assert res["check_ok"]["ok"] and res["check_ok"]["summary"] == "よし"
    assert not res["check_broken"]["ok"] and "boom" in res["check_broken"]["detail"]


def test_parallel_checks_match_one_by_one(tmp_path, monkeypatch):
    """並べて動かしても、1 つずつのときと同じ順・同じ結果（壊れたチェックは失敗）。"""
    g = _gate()
    (tmp_path / "check_b.py").write_text("def run(ctx):\n    return {'ok': True, 'summary': ctx['config']['x'], "
                                         "'metrics': {'v': 0.5}}\n", encoding="utf-8")
    (tmp_path / "check_a.py").write_text("def run(ctx):\n    raise RuntimeError('boom')\n", encoding="utf-8")
    monkeypatch.setattr(g, "CHECKS", tmp_path)
    monkeypatch.setattr(g, "STATE", tmp_path / "state")
    monkeypatch.setattr(g, "_synthetic_in_child", lambda env: {"name": "synthetic", "ok": True, "summary": "", "seconds": 0})
    cfg = {"x": "よし"}
    steps = g.run_parallel(cfg, 2, tests=False)
    assert [s["name"] for s in steps] == ["synthetic", "check_a", "check_b"]
    one = {r["name"]: r for r in g.run_extra_checks(cfg)}
    for s in steps[1:]:
        assert s["ok"] == one[s["name"]]["ok"] and s["summary"] == one[s["name"]]["summary"]
    assert "boom" in steps[1]["detail"] and steps[2]["metrics"] == {"v": 0.5}
    assert set(g.load_seconds()) >= {"check:check_a", "check:check_b", "synthetic"}   # 次は長いものから


def test_pytest_counts_and_thread_env(monkeypatch):
    g = _gate()
    assert g._count("....s\n4 passed, 1 skipped in 1.85s") == {"passed": 4, "skipped": 1}
    assert g._count("F.\n=== 1 failed, 1 passed in 2s ===") == {"failed": 1, "passed": 1}
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    env = g.child_env(4)
    assert env["OPENBLAS_NUM_THREADS"] == str(max(1, (os.cpu_count() or 1) // 4)) and env["OMP_NUM_THREADS"] == "2"


def test_long_test_file_is_split_without_losing_tests():
    """長いテストのファイルを分けても、すべてのテストがちょうど 1 回ずつ入る。"""
    g = _gate()
    p = ROOT / "tests" / "test_geometry.py"
    groups = g._split_file(p, 3, g.child_env(4))
    ids = [i for grp in groups for i in grp]
    assert len(groups) == 3 and len(ids) == len(set(ids)) >= 3
    assert all(i.startswith("tests/test_geometry.py::") for i in ids)
    r = g._pytest_file(p, g.child_env(4), groups[0])
    assert r["ok"] and r["counts"]["passed"] == len(groups[0])


def test_limit_messages_are_told_from_errors():
    """利用枠の上限の文面を「エラー」と取り違えると、夜間の運転が 3 回で止まってしまう。"""
    src = (ROOT / "agent" / "run.ps1").read_text(encoding="utf-8-sig")
    pat = re.compile(re.search(r"\$errText -match '(\(\?i\)usage limit[^']*)'", src).group(1))
    for s in ("Claude AI usage limit reached|1766600000", "You've hit your limit",
              "You've hit your monthly spend limit · your 5-hour limit resets 5am (Asia/Tokyo)",
              "You've hit your weekly limit"):
        assert pat.search(s), s
    for s in ("API Error: 500 Internal server error", "Invalid API key", "prompt is too long"):
        assert not pat.search(s), s
