"""GUI の「基礎打ちの解析」（/api/drill・/api/drill/kind・/api/drill_scene・/report/drill。ROADMAP v2 の G6）のテスト。"""

import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import pytest

from smash_speed.camera import look_at
from smash_speed import drill
from smash_speed import video_queue as vq
from smash_speed.shot_list import DETECTIONS_FILE

FPS = 30.0


@pytest.fixture()
def web(tmp_path, monkeypatch):
    """合成の動画を開いた GUI（コート合わせはしない）。"""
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
    assert client.post("/api/video", json={"path": str(d / "synthetic.mp4")}).get_json()["ok"]
    return client, vq.drill_dir(out, "synthetic")


def _fake_drill(dd):
    """基礎打ちの解析の出力（2 回の打ち合い：0.6 秒ごとに 8 本、6 秒あけて 6 本）。まとめはまだ書かない。"""
    dd.mkdir(parents=True, exist_ok=True)
    a = 1.0 + 0.6 * np.arange(8)
    b = a[-1] + 6.0 + 0.6 * np.arange(6)
    t_hit = np.r_[a, b]
    pd.DataFrame({"t": t_hit, "side": ["ho"[k % 2] for k in range(len(t_hit))]}).to_csv(dd / drill.HITS_FILE, index=False)
    t = np.arange(int((b[-1] + 2) * FPS)) / FPS
    vis = ((t >= a[0]) & (t <= a[-1] + 0.5)) | ((t >= b[0]) & (t <= b[-1] + 0.5))
    pd.DataFrame({"frame": np.arange(len(t)), "timestamp": t, "x_px": np.where(vis, 300 + 50 * np.cos(t), np.nan),
                  "y_px": np.where(vis, 200 + 50 * np.sin(t), np.nan), "visible": vis.astype(int), "confidence": 1.0,
                  "track_id": 0}).to_csv(dd / DETECTIONS_FILE, index=False)
    (dd / drill.DETECT_INFO_FILE).write_text(json.dumps({"video": "synthetic.mp4", "duration_s": float(t[-1]),
                                                         "n_hits": len(t_hit), "frame_size": [640, 360]}),
                                             encoding="utf-8")
    return t_hit


def test_drill_before_analysis_lists_kinds(web):
    client, _ = web
    r = client.get("/api/drill").get_json()
    assert r["ok"] and not r["done"]
    ids = [k["id"] for k in r["kinds"]]
    assert ids == ["drive", "push_receive", "smash", "smash_receive", "clear", "other"]
    assert client.get("/report/drill").status_code == 404
    assert not client.post("/api/drill/kind", json={"kind": "drive"}).get_json()["ok"]


def test_drill_offers_the_highlights_once_made(web):
    """見どころの動画は、できていれば基礎打ちの画面からも開ける。記録だけ残って動画がなければ出さない（N31）。"""
    client, dd = web
    _fake_drill(dd)
    assert client.get("/api/drill").get_json()["highlights"] is None
    hd = dd / "highlights"
    hd.mkdir()
    (hd / "highlights.json").write_text(json.dumps({"joined": "highlights.mp4", "clips": [{}]}), encoding="utf-8")
    assert client.get("/api/drill").get_json()["highlights"] is None
    (hd / "highlights.mp4").write_bytes(b"x")
    p = client.get("/api/drill").get_json()["highlights"]
    assert p.endswith("highlights.mp4") and client.get("/file", query_string={"path": p}).status_code == 200


def test_drill_opens_previous_analysis_and_changes_kind(web):
    client, dd = web
    _fake_drill(dd)
    # まとめのない古い解析でも、その場でまとめとレポートを書いて開く
    r = client.get("/api/drill").get_json()
    assert r["done"] and r["stats"]["n_hits"] == 14 and r["stats"]["n_streaks"] == 2
    assert [s["n_hits"] for s in r["segments"]] == [8, 6]
    assert r["segments"][0]["end"] in (None, drill.END_IN_VIEW, drill.END_OUT_OF_VIEW)
    assert abs(r["stats"]["tempo"]["median_s"] - 0.6) < 0.01
    page = client.get("/report/drill")
    assert page.status_code == 200 and "<h2>基礎打ち</h2>" in page.get_data(as_text=True)
    assert "練習まとめ" in client.get("/report/drill_summary.html").get_data(as_text=True)
    # 練習の種類だけ変える（検出はし直さない）
    assert not client.post("/api/drill/kind", json={"kind": "tennis"}).get_json()["ok"]
    assert client.post("/api/drill/kind", json={"kind": "other"}).get_json()["kind"] == "other"
    r = client.get("/api/drill").get_json()
    assert r["kind"] == "other" and "練習の種類：そのほか" in client.get("/report/drill").get_data(as_text=True)


def test_drill_scene_returns_frames_and_hits(web):
    client, dd = web
    t_hit = _fake_drill(dd)
    client.get("/api/drill")
    v = client.get("/api/drill_scene?i=1").get_json()
    assert v["ok"] and v["n_hits"] == 6 and v["image_size"] == [640, 360]
    assert [h[0] for h in v["hits"]] == pytest.approx(t_hit[8:].tolist(), abs=1e-3)
    assert [h[1] for h in v["hits"]][:2] == ["h", "o"]
    ts = [f[1] for f in v["frames"]]
    assert ts[0] <= v["t_start"] - 0.7 and ts[-1] >= v["t_end"] + 0.9
    assert any(f[2] is None for f in v["frames"]) and any(f[2] is not None for f in v["frames"])
    assert not client.get("/api/drill_scene?i=5").get_json()["ok"]


def test_run_drill_passes_kind_and_people(web, monkeypatch, tmp_path):
    client, dd = web
    seen = tmp_path / "argv.json"
    monkeypatch.setattr(vq, "commands", lambda item, root, cli, model=False, python=None, people=False: [[
        sys.executable, "-c", f"import json, sys; open({str(seen)!r}, 'w').write(json.dumps(sys.argv[1:]))"]])
    tid = client.post("/api/run/drill", json={"kind": "smash", "people": True}).get_json()["task"]
    t0 = time.time()
    while client.get(f"/api/task/{tid}?since=0").get_json()["status"] == "running":
        assert time.time() - t0 < 60
        time.sleep(0.2)
    argv = json.loads(seen.read_text())
    assert "--people" in argv and argv[argv.index("--kind") + 1] == "smash"
    # 知らない種類は渡さない・人を分けないときは --people なし
    tid = client.post("/api/run/drill", json={"kind": "tennis", "people": False}).get_json()["task"]
    while client.get(f"/api/task/{tid}?since=0").get_json()["status"] == "running":
        time.sleep(0.2)
    argv = json.loads(seen.read_text())
    assert "--people" not in argv and "--kind" not in argv


def test_the_trained_detector_is_offered_only_where_it_runs(web, monkeypatch):
    """「練習させた見つけ方」は、動かせる PC だけに出す。選んだときだけコマンドに渡し、時間の目安も分ける。"""
    from smash_speed import shot_list
    from smash_speed.webapp import server

    client, _ = web
    monkeypatch.setattr(shot_list, "default_tracknet", lambda cfg: None)
    monkeypatch.setattr(shot_list, "tracknet_hint", lambda cfg: "手順")
    for url in ("/api/drill", "/api/queue"):
        r = client.get(url).get_json()
        assert r["model"] is False and r["model_hint"] == "手順"
    assert not server._uses_model({"model": True})             # 選んでいても、動かせない PC では今の検出の時間を出す
    monkeypatch.setattr(shot_list, "default_tracknet", lambda cfg: "model.pt")
    r = client.get("/api/drill").get_json()
    assert r["model"] is True and r["model_hint"] is None and r["minutes_model"] >= r["minutes"]
    assert server._uses_model({"model": True}) and not server._uses_model({})
    got = []
    monkeypatch.setattr(vq, "commands", lambda item, root, cli, model=False, **k: got.append(model) or [[sys.executable, "-c", "pass"]])
    for model in (True, False):
        tid = client.post("/api/run/drill", json={"model": model}).get_json()["task"]
        while client.get(f"/api/task/{tid}?since=0").get_json()["status"] == "running":
            time.sleep(0.1)
    assert got == [True, False]


def _sides(dd):
    return "".join(pd.read_csv(dd / drill.HITS_FILE).side)


def test_swap_sides_whole_video_and_one_streak(web):
    """「入れかえる」は、打球・表・まとめの側を入れかえ、もう一度押すと元に戻る。練習の種類は変えない。"""
    client, dd = web
    _fake_drill(dd)
    client.get("/api/drill")
    client.post("/api/drill/kind", json={"kind": "smash"})
    auto = _sides(dd)
    tempo = client.get("/api/drill").get_json()["stats"]["tempo_by_side"]
    assert client.post("/api/drill/swap_sides", json={}).get_json()["swap_all"]
    r = client.get("/api/drill").get_json()
    assert _sides(dd) == auto.translate(str.maketrans("ho", "oh"))
    assert r["sides"]["swap_all"] and r["kind"] == "smash" and r["stats"]["n_streaks"] == 2
    assert r["stats"]["tempo_by_side"]["h"] == tempo["o"] and r["stats"]["tempo_by_side"]["o"] == tempo["h"]
    # 2 回目の打ち合い（9〜14 本目）だけ
    assert client.post("/api/drill/swap_sides", json={"i": 1}).get_json()["ok"]
    assert _sides(dd) == auto[:8].translate(str.maketrans("ho", "oh")) + auto[8:]
    v = client.get("/api/drill_scene?i=1").get_json()
    assert "".join(x[1] for x in v["hits"]) == auto[8:]
    # もう一度押すと元に戻る
    client.post("/api/drill/swap_sides", json={"i": 1})
    client.post("/api/drill/swap_sides", json={})
    assert _sides(dd) == auto and not client.get("/api/drill").get_json()["sides"]["swap_all"]
    assert not client.post("/api/drill/swap_sides", json={"i": 99}).get_json()["ok"]


def test_swap_sides_survives_new_analysis(web):
    """解析し直して（側がプログラムの決めた値に戻って）も、直したとおりになる。もう正しければ、逆にしない。"""
    from smash_speed import drill_user

    client, dd = web
    t = _fake_drill(dd)
    client.get("/api/drill")
    auto = _sides(dd)
    client.post("/api/drill/swap_sides", json={})
    client.post("/api/drill/swap_sides", json={"i": 1})
    fixed = _sides(dd)

    def rerun(sides, dt=0.0):
        pd.DataFrame({"t": t + dt, "side": list(sides)}).to_csv(dd / drill.HITS_FILE, index=False)
        drill.segments_for_dir(dd, progress=lambda m: None)
        return drill_user.apply(dd)

    assert rerun(auto, dt=0.05) and _sides(dd) == fixed
    seg = pd.read_csv(dd / drill.SEGMENTS_FILE)
    assert seg.n_h.sum() == fixed.count("h")
    # 2 回目の打ち合いを、プログラムが前と逆に決めた：正しい側に合わせる
    flip = str.maketrans("ho", "oh")
    assert rerun(auto[:8] + auto[8:].translate(flip)) and _sides(dd) == fixed


def test_swap_sides_needs_sides(web):
    client, dd = web
    t = _fake_drill(dd)
    pd.DataFrame({"t": t, "side": [None] * len(t)}).to_csv(dd / drill.HITS_FILE, index=False)
    client.get("/api/drill")
    r = client.post("/api/drill/swap_sides", json={}).get_json()
    assert not r["ok"] and "どちらが打ったか" in r["error"]


def _edit(client, t, hit):
    return client.post("/api/drill/edit_hit", json={"t": t, "hit": hit}).get_json()


def test_missed_and_extra_hits_can_be_fixed_and_undone(web):
    """見落とした球を足す・打っていない球を消すと、区切りもまとめも直る。逆にもう一度で元に戻る（N14）。"""
    client, dd = web
    t = _fake_drill(dd)
    client.get("/api/drill")
    client.post("/api/drill/kind", json={"kind": "smash"})
    before = pd.read_csv(dd / drill.HITS_FILE)

    r = _edit(client, float(t[-1]) + 0.6, True)                     # 2 回目の打ち合いの最後の 1 本を数え忘れていた
    assert r["ok"] and r["i"] == 1
    v = client.get("/api/drill").get_json()
    assert [s["n_hits"] for s in v["segments"]] == [8, 7] and v["stats"]["n_hits"] == 15 and v["kind"] == "smash"
    assert _sides(dd) == "ho" * 7 + "h"                             # 打った人は、前の球の逆の人
    assert "もう数えて" in _edit(client, float(t[-1]) + 0.6, True)["error"]
    assert _edit(client, float(t[-1]) + 0.55, False)["ok"]           # 取り消す（近いコマでもよい）

    assert _edit(client, float(t[0]), False)["ok"]                  # 最初の 1 本は打っていなかった
    v = client.get("/api/drill").get_json()
    assert [s["n_hits"] for s in v["segments"]] == [7, 6] and v["segments"][0]["t_start"] == pytest.approx(t[1], abs=1e-3)
    assert "ありません" in _edit(client, float(t[0]), False)["error"]
    assert _edit(client, float(t[0]), True)["ok"]
    after = pd.read_csv(dd / drill.HITS_FILE)
    pd.testing.assert_frame_equal(after[before.columns], before, check_dtype=False)
    assert not client.post("/api/drill/edit_hit", json={"hit": True}).get_json()["ok"]


def test_fixed_hits_survive_new_analysis_and_side_swap(web):
    from smash_speed import drill_user

    client, dd = web
    t = _fake_drill(dd)
    client.get("/api/drill")
    _edit(client, float(t[0]), False)
    _edit(client, float(t[-1]) + 0.6, True)
    client.post("/api/drill/swap_sides", json={})
    client.post("/api/drill/swap_sides", json={"i": 1})
    want = pd.read_csv(dd / drill.HITS_FILE)[["t", "side"]]
    _fake_drill(dd)                                                 # 解析し直して、プログラムの決めた打球に戻った
    drill.segments_for_dir(dd, progress=lambda m: None)
    assert drill_user.apply(dd)
    pd.testing.assert_frame_equal(pd.read_csv(dd / drill.HITS_FILE)[["t", "side"]], want)
    assert pd.read_csv(dd / drill.SEGMENTS_FILE).n_hits.tolist() == [7, 7]


def test_hit_found_only_by_sound_can_be_confirmed(web):
    """打ち合いの端の、音だけで見つけた球（シャトルが動いて写っていない）は本数に入らない。人が確かめれば入る。"""
    from smash_speed import drill_user

    client, dd = web
    t = _fake_drill(dd)
    late = float(t[-1]) + 1.5
    h = pd.read_csv(dd / drill.HITS_FILE).assign(method="track")
    h = pd.concat([h, pd.DataFrame({"t": [late], "side": ["h"], "method": ["audio"]})], ignore_index=True)
    h.to_csv(dd / drill.HITS_FILE, index=False)
    n = lambda: [s["n_hits"] for s in client.get("/api/drill").get_json()["segments"]]     # noqa: E731
    assert n() == [8, 6]
    assert _edit(client, late, True)["ok"] and n() == [8, 7]
    h.to_csv(dd / drill.HITS_FILE, index=False)
    assert drill_user.apply(dd) and n() == [8, 7]
    assert _edit(client, late, False)["ok"] and n() == [8, 6]
    assert pd.read_csv(dd / drill.HITS_FILE).method.tolist()[-1] == "audio"


def test_sound_only_hit_keeps_its_side_after_swap_and_new_analysis(web):
    """打ち合いの頭の、音だけの球を確かめてから打った人を入れかえる。解析し直しても、その球も入れかえたまま。"""
    from smash_speed import drill_user

    client, dd = web
    t = _fake_drill(dd)
    first = float(t[0]) - 0.6
    h = pd.read_csv(dd / drill.HITS_FILE).assign(method="track")
    h = pd.concat([pd.DataFrame({"t": [first], "side": ["o"], "method": ["audio"]}), h], ignore_index=True)
    h.to_csv(dd / drill.HITS_FILE, index=False)
    assert client.get("/api/drill").get_json()["ok"]
    assert _edit(client, first, True)["ok"]
    assert client.post("/api/drill/swap_sides", json={"i": 0}).get_json()["ok"]
    fixed = _sides(dd)
    assert fixed[0] == "h"
    h.to_csv(dd / drill.HITS_FILE, index=False)
    drill.segments_for_dir(dd, progress=lambda m: None)
    assert drill_user.apply(dd) and _sides(dd) == fixed


@pytest.mark.parametrize("split_first", [False, True])
def test_side_fixes_survive_when_a_streak_was_split_or_joined(web, split_first):
    """入れかえた後に打球を消して打ち合いが分かれ（または戻してつながり）、もう一度入れかえても、解析し直しで直しが消えない。"""
    from smash_speed import drill_user

    client, dd = web
    t = _fake_drill(dd)
    client.get("/api/drill")
    auto = pd.read_csv(dd / drill.HITS_FILE)
    swap = lambda: client.post("/api/drill/swap_sides", json={"i": 0}).get_json()     # noqa: E731
    mid = [float(x) for x in t[3:6]]
    if split_first:                   # 2 つに分かれている間に前半だけ直し、つないでから全体を入れかえた
        assert all(_edit(client, x, False)["ok"] for x in mid) and swap()["ok"]
        assert all(_edit(client, x, True)["ok"] for x in mid) and swap()["ok"]
    else:                             # 全体を直した後で 2 つに分かれ、前半だけ元に戻した
        assert swap()["ok"] and all(_edit(client, x, False)["ok"] for x in mid) and swap()["ok"]
    want = pd.read_csv(dd / drill.HITS_FILE)[["t", "side"]]
    now = dict(zip(want.t.round(3), want.side))
    was = dict(zip(auto.t.round(3), auto.side))
    assert [now[round(float(x), 3)] != was[round(float(x), 3)] for x in (t[0], t[1], t[6], t[7], t[8])] == [False, False, True, True, False]
    auto.to_csv(dd / drill.HITS_FILE, index=False)                  # 解析し直して、プログラムの決めた打球に戻った
    drill.segments_for_dir(dd, progress=lambda m: None)
    assert drill_user.apply(dd)
    pd.testing.assert_frame_equal(pd.read_csv(dd / drill.HITS_FILE)[["t", "side"]], want)


def test_all_hits_can_be_removed(web):
    client, dd = web
    t = _fake_drill(dd)
    client.get("/api/drill")
    for x in t:
        r = _edit(client, float(x), False)
        assert r["ok"]
    assert r["i"] is None and client.get("/api/drill").get_json()["segments"] == []
    assert _edit(client, float(t[0]), True)["i"] == 0


def test_scene_shows_a_little_before_and_after(web):
    """端の見落としに気付けるように前後も見せるが、となりの打ち合いには入らない。"""
    client, dd = web
    t = _fake_drill(dd)
    client.get("/api/drill")
    ts = [f[1] for f in client.get("/api/drill_scene?i=0").get_json()["frames"]]
    assert ts[-1] == pytest.approx(t[7] + 2.0, abs=0.05) and ts[-1] < t[8]


def test_sides_can_be_added_later_without_finding_the_shuttle_again(web, monkeypatch):
    """打った側だけを後から決める（シャトルの検出はしない）。まだ解析していなければ断る（N15）。"""
    from smash_speed.webapp import server

    client, dd = web
    started = []
    monkeypatch.setattr(server, "start_task", lambda title, cmds, **kw: started.append((cmds, kw)) or server.Task(title, []))
    assert not client.post("/api/run/drill", json={"sides_only": True}).get_json()["ok"] and not started
    _fake_drill(dd)
    assert client.post("/api/run/drill", json={"sides_only": True, "kind": "smash"}).get_json()["ok"]
    (cmd,), kw = started[0]
    assert "--sides-only" in cmd and "--people" not in cmd and cmd[cmd.index("--kind") + 1] == "smash"
    assert kw["keep"] == dd                      # 途中で止めたら前の結果に戻る


def test_queue_can_split_sides(web, monkeypatch):
    from smash_speed.webapp import server

    client, dd = web
    started = []
    monkeypatch.setattr(server, "start_task", lambda title, cmds, **kw: started.append(cmds) or server.Task(title, []))
    path = server.S.meta.path
    for kw, want in (({}, True), ({"people": False}, False)):
        assert client.post("/api/run/queue", json={"paths": [path], **kw}).get_json()["ok"]
        assert ("--people" in next(c for c in started[-1] if "smash_speed.drill" in c)) == want


def test_saved_results_are_listed_and_reports_open_without_the_video(web, tmp_path):
    """動画ごとの解析が新しい順に並ぶ。動画がなくなっていても、レポートは開ける。保存先の外は開かない（N16）。"""
    import os

    from smash_speed.rally_report import REPORT_FILE

    client, dd = web
    assert client.get("/api/sessions").get_json()["rows"] == []
    _fake_drill(dd)
    client.get("/api/drill")
    client.post("/api/drill/kind", json={"kind": "smash"})
    shots = dd.parents[1] / "IMG_9_shots"
    shots.mkdir()
    (shots / vq.SHOTS_DONE).write_text(json.dumps({"video": str(tmp_path / "web" / "synthetic.mp4"), "n_hits": 5, "n_rallies": 2,
                                                   "by_type": {"smash": {"max_kmh": 201.5}, "drop": {"max_kmh": None}}}), encoding="utf-8")
    os.utime(shots / vq.SHOTS_DONE, (1, 1))
    broken = dd.parent / "broken"
    broken.mkdir()
    (broken / vq.DRILL_DONE).write_text("{", encoding="utf-8")
    os.utime(broken / vq.DRILL_DONE, (0, 0))
    a, b, c = client.get("/api/sessions").get_json()["rows"]
    assert (a["kind"], a["n"], a["longest"], a["label"], a["video_exists"], a["report"]) == ("drill", 14, 8, "スマッシュ", False, True)
    assert (b["kind"], b["n"], b["n_rallies"], b["fastest"], b["video_exists"], b["report"]) == ("shots", 5, 2, 201.5, True, False)
    assert c["name"] == "broken" and not c["video_exists"]
    r = client.get("/report/saved", query_string={"dir": a["dir"]})
    assert r.status_code == 200
    # 練習まとめへのリンクは、開いている動画ではなく、この結果のものへ行く
    link = re.search(r'href="([^"]*drill_summary\.html)"', r.get_data(as_text=True))[1].replace("&amp;", "&")
    page = client.get(link)
    assert page.status_code == 200 and "synthetic" in page.get_data(as_text=True)
    assert client.get("/report/saved", query_string={"dir": a["dir"], "file": "drill_stats.json"}).status_code == 404
    (tmp_path / REPORT_FILE).write_text("x", encoding="utf-8")
    for d in (b["dir"], str(tmp_path), a["dir"] + "/../../..", ""):
        assert client.get("/report/saved", query_string={"dir": d}).status_code == 404
    # 前の版が書いたレポートの「h の側」も、開くときにカメラから見た言葉に直す
    cam = look_at((-12.0, 0.5, 3.0), (0.0, 0.0, 1.0), 1000.0, 1280, 720)
    (shots / "c.json").write_text(json.dumps({"camera": cam.to_dict()}), encoding="utf-8")
    (shots / vq.SHOTS_DONE).write_text(json.dumps({"calib": str(shots / "c.json")}), encoding="utf-8")
    (shots / REPORT_FILE).write_text("<p>h の側</p>", encoding="utf-8")
    assert "手前の側" in client.get("/report/saved", query_string={"dir": str(shots)}).get_data(as_text=True)
    # 前の版が書いた図も同じ
    (shots / "movement.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"><text>左が h の側、右が o の側</text></svg>', encoding="utf-8")
    r = client.get("/file", query_string={"path": str(shots / "movement.svg")})
    assert r.mimetype == "image/svg+xml" and "左が手前の側、右が奥の側" in r.get_data(as_text=True)


def test_compares_with_the_previous_practice_of_the_same_kind(web):
    """基礎打ちの結果に、同じ種類の前の練習（撮った日がいちばん近い前の回）の数字を並べる（N44）。"""
    client, dd = web

    def put(d, date, kind, tempo, longest):
        d.mkdir(parents=True, exist_ok=True)
        (d / drill.DETECT_INFO_FILE).write_text(json.dumps({"video": f"{d.name}.mp4", "recorded_at": f"{date}T10:00:00"}), encoding="utf-8")
        (d / drill.STATS_FILE).write_text(json.dumps({"kind": kind, "n_hits": 100, "duration_s": 60.0, "tempo": {"median_s": tempo},
                                                      "streak_hits": {"median": 5, "max": longest}}), encoding="utf-8")

    assert client.get("/api/drill/previous").get_json()["previous"] is None           # まだ解析していない
    put(dd, "2026-11-20", "drive", 0.50, 30)
    assert client.get("/api/drill/previous").get_json()["previous"] is None           # 前の練習がない
    root = dd.parent
    put(root / "old", "2026-10-01", "drive", 0.70, 10)
    put(root / "last", "2026-11-10", "drive", 0.60, 20)
    put(root / "other", "2026-11-15", "smash", 0.90, 3)                               # 種類が違う
    put(root / "later", "2026-11-25", "drive", 0.40, 50)                              # 後の練習
    r = client.get("/api/drill/previous").get_json()
    assert r["previous"]["video"] == "last.mp4" and r["previous"]["tempo_s"] == 0.60 and r["n_before"] == 2
    assert r["now"]["tempo_s"] == 0.50 and r["now"]["streak_max"] == 30
    f = dd / drill.DETECT_INFO_FILE
    info = json.loads(f.read_text(encoding="utf-8"))
    f.write_text(json.dumps({**info, "detector": "tracknet"}), encoding="utf-8")
    r = client.get("/api/drill/previous").get_json()                                 # 前の回は、シャトルの見つけ方が違う
    assert r["previous"] is None and [x["video"] for x in r["apart"]] == ["old.mp4", "last.mp4"]     # 解析し直せば比べられる回を知らせる
    f.write_text(json.dumps({**info, "hits_version": drill.HITS_VERSION}), encoding="utf-8")
    assert client.get("/api/drill/previous").get_json()["previous"] is None           # 前の回は、数え方の違う前の版で解析した
    put(dd, "2026-11-20", "", 0.50, 30)
    assert client.get("/api/drill/previous").get_json()["previous"] is None           # 種類を決めていない


def test_old_drills_are_recounted_when_opened(web, monkeypatch):
    """数え方だけが古い結果は、画面を開くとまとめ直す（解析し直さなくても、前の練習と比べられる）。途中で止まった結果には触らない。"""
    client, dd = web
    monkeypatch.setattr(drill, "SEGMENTS_ONLY_SINCE", 2)

    def put(name, version):
        d = dd.parent / name
        _fake_drill(d)
        info = json.loads((d / drill.DETECT_INFO_FILE).read_text(encoding="utf-8"))
        (d / drill.DETECT_INFO_FILE).write_text(json.dumps({**info, "hits_version": version}), encoding="utf-8")
        (d / drill.STATS_FILE).write_text(json.dumps({"kind": "drive", "n_streaks": 99}), encoding="utf-8")
        os.utime(d / drill.STATS_FILE, (1_700_000_000, 1_700_000_000))
        return d

    old, other = put(dd.name, 2), put("other", 2)
    found, half = put("found", 1), put("half", 2)               # 打球の見つけ方から違う版・途中で止まった解析
    (half / vq.DRILL_STARTED).write_text("", encoding="utf-8")
    bare = put("bare", 2)                                       # シャトルの表がなく、区切りを作り直せない
    (bare / DETECTIONS_FILE).unlink()
    r = client.get("/api/drill").get_json()
    assert r["recounted"] and r["kind"] == "drive"
    n = lambda d: json.loads((d / drill.STATS_FILE).read_text(encoding="utf-8"))["n_streaks"]
    assert [n(d) == 99 for d in (old, other, found, half, bare)] == [False, False, True, True, True]
    assert (old / drill.STATS_FILE).stat().st_mtime == 1_700_000_000      # いつの解析かは変えない
    assert json.loads((other / drill.DETECT_INFO_FILE).read_text(encoding="utf-8"))["hits_version"] == drill.HITS_VERSION
    assert not client.get("/api/drill").get_json()["recounted"]           # 知らせるのは 1 回だけ
    put("other", 2)
    assert client.post("/api/history").get_json()["n_recounted"] == 1


def test_rough_streaks_are_marked_and_old_reports_are_renewed(web):
    """打つ所が写っていない打球が多い動画：画面に目安と理由を出し、前の版のレポートも、開いたときに書き直す。"""
    client, dd = web
    _fake_drill(dd)
    h = pd.read_csv(dd / drill.HITS_FILE)
    h["method"] = "audio+track"
    h.to_csv(dd / drill.HITS_FILE, index=False)
    r = client.get("/api/drill").get_json()
    assert "rough_share" not in r["stats"] and not client.get("/api/sessions").get_json()["rows"][0]["rough"]
    assert "（目安）" not in client.get("/report/drill").get_data(as_text=True)
    h["method"] = "audio"                        # レポートは書き直していない：前の版が書いたものにあたる
    h.to_csv(dd / drill.HITS_FILE, index=False)
    r = client.get("/api/drill").get_json()
    assert r["stats"]["rough_share"] == 1.0 and "カメラを離すか向きを変えて" in r["stats"]["rough_words"]
    assert client.get("/api/sessions").get_json()["rows"][0]["rough"]
    assert "（目安）" in client.get("/report/drill").get_data(as_text=True)
