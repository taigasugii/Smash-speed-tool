"""まとめて解析（video_queue.py・GUI の /api/queue。ROADMAP v2 の L3）のテスト。"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from smash_speed import video_queue as vq
from smash_speed.drill import HITS_VERSION


def _videos(d: Path, n: int = 3) -> list[Path]:
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(n):
        p = d / f"drill_{i}.mp4"
        p.write_bytes(b"0" * 1000)
        t = time.time() - 100 + i                     # 古い順に並ぶように
        import os
        os.utime(p, (t, t))
        out.append(p)
    (d / "memo.txt").write_text("動画ではない", encoding="utf-8")
    return out


def test_list_videos_and_commands(tmp_path):
    vids = _videos(tmp_path / "videos")
    out = tmp_path / "out"
    # 1 本目は基礎打ちの解析が済み、2 本目はコート合わせがある
    (vq.drill_dir(out, "drill_0")).mkdir(parents=True)
    (vq.drill_dir(out, "drill_0") / vq.DRILL_DONE).write_text("{}", encoding="utf-8")
    vq.calib_path(out, "drill_1").parent.mkdir(parents=True, exist_ok=True)
    vq.calib_path(out, "drill_1").write_text("{}", encoding="utf-8")
    items = vq.list_videos(tmp_path / "videos", out)
    assert [it.name for it in items] == ["drill_0.mp4", "drill_1.mp4", "drill_2.mp4"]
    assert [it.todo for it in items] == [[], ["drill", "shots"], ["drill"]]
    assert items[0].done and not items[1].done
    cli = lambda *a: ["py", "-m", "smash_speed.cli", *[str(x) for x in a]]   # noqa: E731
    cmds = vq.commands(items[1], out, cli, python="py")
    assert cmds[0][:3] == ["py", "-m", "smash_speed.drill"] and "--baseline-detector" in cmds[0]
    assert cmds[0][cmds[0].index("--out") + 1] == str(vq.drill_dir(out, "drill_1"))
    assert cmds[1][3] == "shots" and str(vq.calib_path(out, "drill_1")) in cmds[1]
    assert "--baseline-detector" not in vq.commands(items[2], out, cli, model=True, python="py")[0]
    assert vq.list_videos(tmp_path / "nothing", out) == []
    assert vids


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from smash_speed.webapp import server

    monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(server, "S", server.Session())
    server.S.state = {"out_root": str(tmp_path / "out"), "videos_dir": str(tmp_path / "videos")}
    server.TASKS.clear()
    return server.app.test_client()


def _fake_commands(item, out_root, cli, model=False, python=None, people=False):
    """本当の解析の代わりに、少し待ってから終わりのファイルを書くコマンド。"""
    d = vq.drill_dir(out_root, Path(item.path).stem)
    code = (f"import time, pathlib; time.sleep(1.5); p = pathlib.Path({str(d)!r}); p.mkdir(parents=True, exist_ok=True); "
            f"(p / {vq.DRILL_STATS!r}).write_text('{{}}'); (p / {vq.DRILL_DONE!r}).write_text('{{}}'); print('done', {item.name!r})")
    return [[sys.executable, "-c", code]]


def _wait(client, tid, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = client.get(f"/api/task/{tid}?since=0").get_json()
        if r["status"] != "running":
            return r
        time.sleep(0.2)
    raise AssertionError("終わりませんでした")


def test_queue_runs_in_order_stops_and_resumes(client, tmp_path, monkeypatch):
    """3 本を順に解析し、途中で止め、もう一度押すと残りだけを続ける。"""
    monkeypatch.setattr(vq, "commands", _fake_commands)
    vids = _videos(tmp_path / "videos")
    r = client.get("/api/queue").get_json()
    assert r["ok"] and [it["name"] for it in r["items"]] == ["drill_0.mp4", "drill_1.mp4", "drill_2.mp4"]
    assert not any(it["done"] for it in r["items"])
    paths = [str(p) for p in vids]
    tid = client.post("/api/run/queue", json={"paths": paths}).get_json()["task"]
    # 1 本目が終わったら止める
    t0 = time.time()
    while not (vq.drill_dir(tmp_path / "out", "drill_0") / vq.DRILL_DONE).exists():
        assert time.time() - t0 < 30
        time.sleep(0.1)
    client.post(f"/api/task/{tid}/cancel")
    r = _wait(client, tid)
    assert r["status"] == "cancelled"
    done = [it["done"] for it in client.get("/api/queue").get_json()["items"]]
    assert done[0] and not done[2]
    # 続きから：終わった動画はとばす
    tid = client.post("/api/run/queue", json={"paths": paths}).get_json()["task"]
    r = _wait(client, tid)
    assert r["status"] == "done"
    names = [ln[2:] for ln in r["lines"] if ln.startswith("▶ ")]
    assert names == [n for n, d in zip(["drill_0.mp4", "drill_1.mp4", "drill_2.mp4"], done) if not d]
    assert all(it["done"] for it in client.get("/api/queue").get_json()["items"])
    # 全部終わっていれば、始めない
    assert not client.post("/api/run/queue", json={"paths": paths}).get_json()["ok"]


def test_queue_keeps_going_after_a_failure(client, tmp_path, monkeypatch):
    """1 本がうまくいかなくても、次の動画へ進む（最後は「失敗」として知らせる）。"""
    def cmds(item, out_root, cli, model=False, python=None, people=False):
        if item.name == "drill_0.mp4":
            return [[sys.executable, "-c", "import sys; sys.exit(3)"]]
        return _fake_commands(item, out_root, cli)

    monkeypatch.setattr(vq, "commands", cmds)
    vids = _videos(tmp_path / "videos", 2)
    tid = client.post("/api/run/queue", json={"paths": [str(p) for p in vids]}).get_json()["task"]
    r = _wait(client, tid)
    assert r["status"] == "failed"
    items = client.get("/api/queue").get_json()["items"]
    assert [it["done"] for it in items] == [False, True]


def test_queue_without_folder(client, tmp_path):
    from smash_speed.webapp import server

    server.S.state["videos_dir"] = str(tmp_path / "missing")
    r = client.get("/api/queue").get_json()
    assert r["ok"] and r["items"] == [] and r["error"]
    assert json.dumps(r)


def test_home_status_follows_the_first_run_order(tmp_path, monkeypatch):
    """ホームの「この動画の進み具合」：動画 → コート合わせ（基礎打ちの解析は先にできる）→ ショットの一覧 → 見る（ROADMAP v2 の L2）。"""
    from smash_speed.config import load_config
    from smash_speed.validate import make_synthetic_session
    from smash_speed.webapp import server

    cfg = load_config()
    cfg["synthetic"]["camera"].update(width=640, height=360, f_px=500.0)
    d = tmp_path / "web"
    make_synthetic_session(cfg, d, speed=60.0, fps=60.0)
    monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(server, "S", server.Session())
    out = tmp_path / "out"
    server.S.state = {"out_root": str(out)}
    server.TASKS.clear()
    client = server.app.test_client()
    assert client.get("/api/home").get_json()["next"] == "video"
    video = d / "synthetic.mp4"
    client.post("/api/video", json={"path": str(video)})
    r = client.get("/api/home").get_json()
    assert r["video"] == "synthetic.mp4" and not r["calibrated"] and r["next"] == "calib" and not r["drill"]["done"]
    # 基礎打ちの解析は、コート合わせの前にできる（本当の解析の代わりに、終わりのファイルを書くコマンド）
    monkeypatch.setattr(vq, "commands", lambda item, root, cli, model=False, python=None, people=False: [[sys.executable, "-c",
        f"import json, pathlib; p = pathlib.Path({str(vq.drill_dir(root, 'synthetic'))!r}); p.mkdir(parents=True, exist_ok=True); (p / {vq.DRILL_STATS!r}).write_text('{{}}'); "
        f"(p / {vq.DRILL_DONE!r}).write_text(json.dumps({{'n_hits': 12, 'hits_per_min': 40.0}}))"]])
    tid = client.post("/api/run/drill", json={}).get_json()["task"]
    _wait(client, tid)
    r = client.get("/api/home").get_json()
    assert r["drill"]["done"] and r["drill"]["n_hits"] == 12 and r["next"] == "calib"
    # 練習の種類を選んだ基礎打ちなら、目的は済んでいるので、コート合わせを次に勧めない
    stats = vq.drill_dir(out, "synthetic") / vq.DRILL_STATS
    for kind, step in (("drive", "drill_done"), ("other", "calib")):
        stats.write_text(json.dumps({"kind": kind}), encoding="utf-8")
        assert client.get("/api/home").get_json()["next"] == step
    # コート合わせ → 次はショットの一覧 → できたら見る
    client.post("/api/calib/load", json={"path": str(d / "calibration.json")})
    assert client.get("/api/home").get_json()["next"] == "shots"
    sd = out / "synthetic_shots"
    sd.mkdir(parents=True)
    (sd / "shot_list.json").write_text(json.dumps({"video": str(video), "n_hits": 5, "n_rallies": 1}), encoding="utf-8")
    r = client.get("/api/home").get_json()
    assert r["shots"]["done"] and r["shots"]["n_shots"] == 5 and r["next"] == "view"
    # いちばん速いスマッシュ：詳しく解析したうちの最高。ありえない速さと、直した後まだ解析していないものは除く
    assert not r["fastest"]["done"]
    bd = out / "synthetic_smashes"
    bd.mkdir()
    res = lambda kmh, **k: {"smash_like": True, "result": {"kmh": kmh, "dir": str(bd), **k}}
    (bd / "candidates.json").write_text(json.dumps({"info": {}, "candidates": [
        res(210.0), res(900.0), res(300.0, stale=True), {"smash_like": True, "result": None}, {"smash_like": False},
        {"status": "ok", "too_fast": True}, {"status": "ok", "smash_like": True}, {"status": "ok"}]}), encoding="utf-8")
    f = client.get("/api/home").get_json()["fastest"]
    assert [r["kmh"] for r in f.pop("runs")][:1] == [210.0]      # 画面で、幅の広い速さを最高から外すのに使う
    assert f == {"done": True, "n_candidates": 6, "n_done": 1, "best_kmh": 210.0, "n_rest": 2}      # n_rest：まだ詳しく解析していないもの


def test_home_drill_highlights(tmp_path, monkeypatch):
    """ホームの基礎打ちの行の「見どころの動画を作る」：解析の前は断り、書き出した後は「見どころを開く」の場所を返す（K2）。"""
    from smash_speed.config import load_config
    from smash_speed.validate import make_synthetic_session
    from smash_speed.webapp import server

    cfg = load_config()
    cfg["synthetic"]["camera"].update(width=640, height=360, f_px=500.0)
    d = tmp_path / "web"
    make_synthetic_session(cfg, d, speed=60.0, fps=60.0)
    monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(server, "S", server.Session())
    out = tmp_path / "out"
    server.S.state = {"out_root": str(out)}
    server.TASKS.clear()
    client = server.app.test_client()
    client.post("/api/video", json={"path": str(d / "synthetic.mp4")})
    assert not client.post("/api/run/drill_highlights", json={}).get_json()["ok"]
    dd = vq.drill_dir(out, "synthetic")
    (dd / "highlights").mkdir(parents=True)
    (dd / vq.DRILL_DONE).write_text(json.dumps({"n_hits": 3}), encoding="utf-8")
    (dd / "highlights" / "highlights.json").write_text(json.dumps({"joined": "highlights.mp4", "clips": [{}, {}, {}]}),
                                                     encoding="utf-8")
    assert client.get("/api/home").get_json()["drill"]["highlights"] is None      # 動画そのものがなければ「開く」を出さない
    (dd / "highlights" / "highlights.mp4").write_bytes(b"x")
    assert client.get("/api/home").get_json()["drill"]["highlights"].endswith("highlights.mp4")


def test_time_guess_without_a_gpu(tmp_path, monkeypatch):
    """GPU のない PC では、人とモデルに何倍も時間がかかるので、最初の目安も長くする。"""
    monkeypatch.setenv("SMASH_SPEED_DEVICE", "cpu")
    assert not vq.on_gpu()
    assert vq.drill_speed(tmp_path) == vq.CPU_DRILL_FRAMES_PER_S
    assert vq.drill_speed(tmp_path, model=True) == vq.CPU_DRILL_MODEL_FRAMES_PER_S
    assert vq.shots_speed(model=True) < vq.shots_speed() == vq.SHOTS_FRAMES_PER_S
    it = vq.QueueItem("v.mp4", "v.mp4", 1.0, 0.0, False, True, False, ["shots"])
    assert vq.minutes_for(it, 7200, 20.0, vq.shots_speed(model=True)) == 30.0


def test_time_guess_learns_from_past_runs(tmp_path, monkeypatch):
    """時間の目安は、この PC の前の解析の速さから出す。短い動画・壊れた記録は使わない。まだの解析の分だけ足す（N33）。"""
    monkeypatch.setattr(vq, "on_gpu", lambda: True)
    assert vq.drill_speed(tmp_path) == vq.DRILL_FRAMES_PER_S
    for name, text in {"a": '{"n_frames": 18000, "elapsed_s": 900}', "short": '{"n_frames": 300, "elapsed_s": 1}',
                       "old": '{"elapsed_s": 5}', "bad": "{"}.items():
        d = vq.drill_dir(tmp_path, name)
        d.mkdir(parents=True)
        (d / vq.DRILL_DONE).write_text(text, encoding="utf-8")
    assert vq.drill_speed(tmp_path) == 20.0
    # 学習したモデルで探すと時間が違うので、同じ見つけ方の記録だけから出す
    assert vq.drill_speed(tmp_path, model=True) == vq.DRILL_MODEL_FRAMES_PER_S
    d = vq.drill_dir(tmp_path, "tn")
    d.mkdir(parents=True)
    (d / vq.DRILL_DONE).write_text('{"n_frames": 9000, "elapsed_s": 900, "detector": "tracknet"}', encoding="utf-8")
    assert vq.drill_speed(tmp_path, model=True) == 10.0 and vq.drill_speed(tmp_path) == 20.0
    (d / vq.DRILL_SIDES).write_text("{}", encoding="utf-8")            # 人も探した解析は、その分も足す
    assert vq.drill_speed(tmp_path, model=True) == pytest.approx(9000 / (900 + 9000 / vq.DRILL_PEOPLE_FRAMES_PER_S))
    it = vq.QueueItem("v.mp4", "v.mp4", 1.0, 0.0, False, True, False, ["drill", "shots"])
    assert vq.minutes_for(it, 7200, 20.0) == 6.0 + 10.0
    it.todo = ["drill"]
    assert vq.minutes_for(it, 7200, 20.0) == 6.0
    broken = tmp_path / "x.mp4"
    broken.write_bytes(b"not a video")
    assert vq.frame_count(broken) is None


def test_time_guess_depends_on_the_frame_size(tmp_path, monkeypatch):
    """4K より小さい動画は 1 コマが早く済む。大きさの違う動画の記録から出しても、目安がずれない。"""
    monkeypatch.setattr(vq, "on_gpu", lambda: True)
    assert vq.frame_weight(3840, 2160) == 1.0 and vq.frame_weight(0, 0) == 1.0
    assert vq.frame_weight(2716, 2158) == pytest.approx(0.707, abs=0.001) and vq.frame_weight(1280, 720) == vq.MIN_FRAME_WEIGHT
    d = vq.drill_dir(tmp_path, "small")
    d.mkdir(parents=True)
    (d / vq.DRILL_DONE).write_text('{"n_frames": 9000, "elapsed_s": 225, "frame_size": [2720, 1524]}', encoding="utf-8")
    speed = vq.drill_speed(tmp_path)
    assert speed == pytest.approx(20.0, abs=0.1)
    it = vq.QueueItem("v.mp4", "v.mp4", 1.0, 0.0, False, True, False, ["drill"])
    assert vq.minutes_for(it, 12000, speed) == pytest.approx(10.0, abs=0.1)
    vw = cv2.VideoWriter(str(tmp_path / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for _ in range(5):
        vw.write(np.zeros((48, 64, 3), np.uint8))
    vw.release()
    assert vq.frame_count(tmp_path / "v.mp4") == (5, vq.MIN_FRAME_WEIGHT)


def test_queue_uses_the_provisional_calibration_without_a_human_one(tmp_path):
    """人の合わせがなく仮の合わせ（``drills/<動画>/calibration_agent.json``）があれば、それでショットの一覧を解析する（H3）。"""
    from smash_speed.calibration.io import agent_calibration_path, human_calibration_path

    _videos(tmp_path / "videos", 2)
    out = tmp_path / "out"
    for stem in ("drill_0", "drill_1"):
        p = agent_calibration_path(out, stem)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('{"provisional": true}', encoding="utf-8")
    human_calibration_path(out, "drill_1").write_text("{}", encoding="utf-8")
    items = vq.list_videos(tmp_path / "videos", out)
    assert [it.has_calib for it in items] == [True, True]
    assert [it.calib_provisional for it in items] == [True, False]
    assert items[0].to_dict()["calib_provisional"] is True
    cli = lambda *a: ["py", "-m", "smash_speed.cli", *[str(x) for x in a]]   # noqa: E731
    cmd0 = vq.commands(items[0], out, cli, python="py")[1]
    cmd1 = vq.commands(items[1], out, cli, python="py")[1]
    assert cmd0[cmd0.index("--calib") + 1] == str(agent_calibration_path(out, "drill_0"))
    assert cmd1[cmd1.index("--calib") + 1] == str(human_calibration_path(out, "drill_1"))


# --- 同じ名前の別の動画（N8） ---

def _video(path, n):
    import cv2
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for i in range(n):
        w.write(np.full((48, 64, 3), i % 255, np.uint8))
    w.release()
    return path


def test_another_video_with_the_same_name_gets_its_own_outputs(tmp_path):
    out = tmp_path / "out"
    a, b = _video(tmp_path / "phone1" / "IMG_1.mp4", 90), _video(tmp_path / "phone2" / "IMG_1.mp4", 40)
    assert vq.output_name(a, out) == vq.output_name(b, out) == "IMG_1"       # まだ出力がない
    d = vq.drill_dir(out, "IMG_1")
    d.mkdir(parents=True)
    (d / vq.DRILL_DONE).write_text(json.dumps({"video": str(a), "n_frames": 90}), encoding="utf-8")
    (out / "IMG_1_calibration.json").write_text(json.dumps({"video": str(a)}), encoding="utf-8")
    assert vq.output_name(a, out) == "IMG_1" and vq.output_name(b, out) == "IMG_1~2"
    ia, ib = vq.item_for(a, out), vq.item_for(b, out)
    assert ia.drill_done and ia.has_calib
    assert not ib.drill_done and not ib.has_calib                            # 別の動画の合わせで解析しない
    assert str(vq.drill_dir(out, "IMG_1~2")) in vq.commands(ib, out, lambda *x: list(x))[0]
    d2 = vq.drill_dir(out, "IMG_1~2")
    d2.mkdir(parents=True)
    (d2 / vq.DRILL_DONE).write_text(json.dumps({"video": str(b), "n_frames": 40}), encoding="utf-8")
    assert vq.item_for(b, out).drill_done and vq.item_for(a, out).drill_done


def test_moved_or_copied_video_keeps_its_outputs(tmp_path):
    """動かした・写した動画（コマ数が同じ）と、もとの動画が分からないときは、今までどおりの名前を使う。"""
    out = tmp_path / "out"
    a = _video(tmp_path / "v" / "IMG_1.mp4", 60)
    moved = _video(tmp_path / "w" / "IMG_1.mp4", 60)
    d = vq.drill_dir(out, "IMG_1")
    d.mkdir(parents=True)
    (d / vq.DRILL_DONE).write_text(json.dumps({"video": str(tmp_path / "old" / "IMG_1.mp4"), "n_frames": 60}), encoding="utf-8")
    assert vq.output_name(moved, out) == "IMG_1"
    (d / vq.DRILL_DONE).write_text(json.dumps({"video": str(tmp_path / "old" / "IMG_1.mp4")}), encoding="utf-8")
    assert vq.output_name(a, out) == "IMG_1"
    (d / vq.DRILL_DONE).write_text("{bad", encoding="utf-8")
    assert vq.output_name(a, out) == "IMG_1"
    s = vq.shots_dir(out, "IMG_1")                                           # 一部だけの解析のコマ数では比べない
    s.mkdir(parents=True)
    (s / vq.SHOTS_DONE).write_text(json.dumps({"video": str(tmp_path / "old" / "IMG_1.mp4"), "n_frames": 10, "start_s": 0, "end_s": 0.3}),
                                   encoding="utf-8")
    assert vq.output_name(a, out) == "IMG_1"


def test_home_does_not_show_the_result_of_the_other_video(client, tmp_path):
    from smash_speed.webapp import server

    out = tmp_path / "out"
    a, b = _video(tmp_path / "phone1" / "IMG_1.mp4", 90), _video(tmp_path / "phone2" / "IMG_1.mp4", 40)
    d = vq.drill_dir(out, "IMG_1")
    d.mkdir(parents=True)
    (d / vq.DRILL_DONE).write_text(json.dumps({"video": str(a), "n_frames": 90, "n_hits": 7}), encoding="utf-8")
    assert client.post("/api/video", json={"path": str(a)}).get_json()["ok"]
    h = client.get("/api/home").get_json()
    assert h["drill"]["done"] and h["other_name"] is None
    r = client.post("/api/video", json={"path": str(b)}).get_json()
    assert r["ok"] and r["state"]["calib"].endswith("IMG_1~2_calibration.json")
    h = client.get("/api/home").get_json()
    assert not h["drill"]["done"] and h["other_name"] == "IMG_1~2"
    assert not client.get("/api/drill").get_json()["done"]
    server.S.cap.release()


def test_a_drill_stopped_after_finding_the_shuttle_is_resumed(tmp_path):
    """シャトルを探し終えた後（人を探す・まとめる）で止まった動画は「途中まで」。続きは、シャトルを探し直さない。"""
    import os

    vid, root = _videos(tmp_path / "videos", 1)[0], tmp_path / "out"
    d = vq.drill_dir(root, "drill_0")

    def cmd(**k):
        it = vq.item_for(vid, root)
        it.todo = ["drill"]
        return vq.commands(it, root, lambda *a: list(a), **k)[0]

    vq.mark_started(root, "drill_0")
    it = vq.item_for(vid, root)
    assert not it.drill_done and not it.drill_partial and "--people" in cmd(people=True)      # シャトルもまだ
    (d / vq.DRILL_DONE).write_text("{}")
    it = vq.item_for(vid, root)
    assert not it.drill_done and it.drill_partial and "drill" in it.todo
    assert "--sides-only" in cmd(people=True) and "--people" not in cmd(people=True)
    assert "--sides-only" not in cmd()                                    # 人を分けないなら、はじめから
    (d / vq.DRILL_STATS).write_text("{}")
    t = (d / vq.DRILL_STARTED).stat().st_mtime + 5
    os.utime(d / vq.DRILL_STATS, (t, t))
    it = vq.item_for(vid, root)
    assert it.drill_done and not it.drill_partial
    # 済んだ動画の解析し直しには印を付けない（止めれば前の結果に戻る）。印のない前からの結果は「済み」
    vq.mark_started(root, "drill_0")
    assert vq.item_for(vid, root).drill_done
    (d / vq.DRILL_STARTED).unlink()
    (d / vq.DRILL_STATS).unlink()
    assert vq.item_for(vid, root).drill_done


def test_file_names_match_the_drill_module():
    from smash_speed import drill

    assert vq.DRILL_STATS == drill.STATS_FILE and vq.DRILL_DONE == drill.DETECT_INFO_FILE and vq.DRILL_SIDES == drill.SIDES_INFO_FILE


def _done_drill(out, name, kind="smash", version=1):
    d = vq.drill_dir(out, name)
    d.mkdir(parents=True, exist_ok=True)
    (d / vq.DRILL_DONE).write_text(json.dumps({"hits_version": version, "detector": "baseline"}), encoding="utf-8")
    (d / vq.DRILL_STATS).write_text(json.dumps({"kind": kind}), encoding="utf-8")
    return d


def test_done_drills_can_be_analysed_again_together(client, tmp_path, monkeypatch):
    """済んだ基礎打ちも、選べばまとめて解析し直せる。失敗した動画は前の結果に戻り、ほかの動画は新しい結果になる。"""
    vids = _videos(tmp_path / "videos", 2)
    out = tmp_path / "out"
    dirs = [_done_drill(out, p.stem) for p in vids]
    items = client.get("/api/queue").get_json()["items"]
    assert all(it["done"] and it["drill_old"] and not it["drill_model"] for it in items)
    paths = [str(p) for p in vids]
    assert not client.post("/api/run/queue", json={"paths": paths}).get_json()["ok"]        # 選ぶ印がなければ、今までどおり
    monkeypatch.setattr(vq, "frame_count", lambda p: (3000, 1.0))
    assert client.get("/api/queue/times").get_json()["minutes"] == {}
    assert set(client.get("/api/queue/times?again=1").get_json()["minutes"]) == set(paths)

    def cmds(item, out_root, cli, model=False, python=None, people=False):
        assert item.todo == ["drill"]
        p = vq.drill_dir(out_root, Path(item.path).stem) / vq.DRILL_STATS
        code = f"import sys; open({str(p)!r}, 'w').write('{{\"kind\": \"new\"}}'); sys.exit({int(item.name == 'drill_0.mp4')})"
        return [[sys.executable, "-c", code]]

    monkeypatch.setattr(vq, "commands", cmds)
    tid = client.post("/api/run/queue", json={"paths": paths, "again": True}).get_json()["task"]
    r = _wait(client, tid)
    assert r["status"] == "failed" and any("前の結果に戻しました" in x for x in r["lines"])
    assert [json.loads((d / vq.DRILL_STATS).read_text(encoding="utf-8"))["kind"] for d in dirs] == ["smash", "new"]
    assert not any((d / "_before.zip").exists() for d in dirs)


def test_analysing_again_keeps_the_kind_of_practice(tmp_path):
    """解析し直しても、画面で選んだ練習の種類のまま（前は「決めていない」に戻った）。"""
    v = _videos(tmp_path / "videos", 1)[0]
    _done_drill(tmp_path, v.stem, "clear", HITS_VERSION)
    it = vq.item_for(v, tmp_path)
    assert it.done and not it.drill_old
    cmd = vq.commands(vq.again(it), tmp_path, lambda *a: list(a))[0]
    assert cmd[cmd.index("--kind") + 1] == "clear"
    _done_drill(tmp_path, v.stem, None)
    assert "--kind" not in vq.commands(vq.again(vq.item_for(v, tmp_path)), tmp_path, lambda *a: list(a))[0]
