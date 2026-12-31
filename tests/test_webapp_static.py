"""画面の JavaScript と、サーバー側の言葉・決まりがずれていないかのテスト（ブラウザは使わない）。"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "smash_speed" / "webapp" / "static"


def _js(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8")


def test_every_calibration_warning_has_words_for_the_screen():
    """コート合わせの注意書き（計算の言葉）は、どれも ``calibWarnText`` で画面の言葉に直る。"""
    solve = (ROOT / "smash_speed" / "calibration" / "solve.py").read_text(encoding="utf-8")
    core = _js("core.js")
    fn = core[core.index("function calibWarnText"):core.index("// ---------------- 処理パネル")]
    starts = re.findall(r'w\.startsWith\("([^"]+)"\)', fn)
    plain = re.findall(r'warnings\.append\("([^"]+)"\)', solve)
    assert len(plain) >= 4
    assert [w for w in plain if not any(w.startswith(s) for s in starts)] == []
    # 点の名前が入る注意書きは、形（正規表現）で直す
    regs = [re.compile(r.replace("\\/", "/")) for r in re.findall(r"m = /(.+?)/\.exec\(w\)", fn)]
    assert len(regs) == 2
    for w in ("post_top_n: 再投影誤差 7.5 px（閾値 5.0 px）。クリック位置を確認してください。",
              "net_top_center: ネットの上の端の線からのずれ 6.1 px（閾値 5.0 px）。クリック位置を確認してください。",
              "post_top_n: 再投影誤差 153 px。ほかの点と合わないため、推定から外しました（別の場所をクリックした可能性があります）。"):
        assert any(r.search(w) for r in regs), w
        assert re.sub(r"^\w+: ", "", w)[:5] in solve


def test_screens_usable_while_the_video_opens_exist():
    """動画を開き直している間も使える画面（``WITHOUT_VIDEO``）は、どれもメニューにあり、動画を求めない。"""
    core = _js("core.js")
    ids = re.findall(r'"(\w+)"', re.search(r"const WITHOUT_VIDEO = \[(.+?)\]", core).group(1))
    nav = re.findall(r'id: "(\w+)"', core[core.index("const NAV = ["):core.index("];", core.index("const NAV = ["))])
    assert ids and set(ids) <= set(nav)
    views = "".join(_js(f.name) for f in STATIC.glob("*.js"))
    for i in ids:
        body = views.split(f"App.views.{i} = {{", 1)[1].split("\n};", 1)[0]
        assert "requireVideo" not in body, i


def test_queue_starts_with_nothing_selected():
    """まとめて解析は時間がかかるので、最初はどの動画も選ばれていない。"""
    row = re.search(r'<input type="checkbox" \$\{it\.done \? "(\w*)" : "(\w*)"\}', _js("queue.js"))
    assert row.groups() == ("disabled", "")


def test_reopening_a_video_uses_the_saved_times(tmp_path, monkeypatch):
    """同じ動画をもう一度開くときは、集めておいたコマの時刻を使う。ファイルか撮影 fps が変われば調べ直す。"""
    from smash_speed.video_io import VideoMeta
    from smash_speed.webapp import server

    calls = []

    def fake(path, fps=None):
        calls.append(fps)
        return VideoMeta(path=str(path), width=64, height=36, fps_meta=30.0, capture_fps=fps or 30.0, time_scale=1.0, n_frames=3,
                         duration_s=0.1, rotation_deg=0, is_vfr=False, has_audio=True, timestamps=np.array([0.0, 1 / 30, 2 / 30]),
                         tags={"model": "x"})

    monkeypatch.setattr(server, "probe", fake)
    monkeypatch.setattr(server, "S", server.Session())
    server.S.state = {"out_root": str(tmp_path / "out")}
    v = tmp_path / "動画.mp4"
    v.write_bytes(b"abc")
    a, b = server._probe_cached(str(v), None), server._probe_cached(str(v), None)
    assert len(calls) == 1
    assert np.array_equal(a.timestamps, b.timestamps) and b.timestamps.dtype == float
    assert (a.width, a.has_audio, a.tags, a.path) == (b.width, b.has_audio, b.tags, b.path)
    server._probe_cached(str(v), 240.0)
    v.write_bytes(b"abcd")
    server._probe_cached(str(v), None)
    assert calls == [None, 240.0, None]
    for f in (tmp_path / "out" / "web_cache").glob("*.json"):     # 壊れたファイルは使わない
        f.write_text("{", encoding="utf-8")
    server._probe_cached(str(v), None)
    assert len(calls) == 4
    for f in (tmp_path / "out" / "web_cache").glob("*.json"):     # 前の版の、項目が足りないファイルも使わない
        if (s := f.read_text(encoding="utf-8")) != "{":
            f.write_text(json.dumps({k: x for k, x in json.loads(s).items() if k != "tags"}), encoding="utf-8")
    assert server._probe_cached(str(v), None).tags == {"model": "x"} and len(calls) == 5


def test_choosing_a_candidate_does_not_rebuild_the_page():
    """候補に印を付けるたびに画面を作り直すと、いちばん上へ飛んで、続けて選べない（N23）。"""
    line = next(x for x in _js("fastest.js").splitlines() if "selected: e.target.checked" in x)
    assert "count()" in line and "go(" not in line


def test_same_page_again_keeps_the_place():
    """絞り込み・並べかえで同じ画面を出し直すときは、見ていた所を覚えて戻す（N23）。"""
    js = _js("core.js")
    assert "id === App.current ? boxes.map((b) => b.scrollTop)" in js


def test_starting_twice_sends_one_request():
    """始まるまで時間がかかっても、もう一度押した分は送らない。失敗しても、次は押せる。"""
    s = _js("core.js").split("async start(kind", 1)[1].split("this.watch(", 1)[0]
    assert s.index("if (this.starting) return false") < s.index("api.post(") < s.index("finally") < s.rindex("this.starting = false")
    assert "始めています" in s


def test_a_finished_task_does_not_take_over_another_screen():
    """終わったときに画面を移すのは ``Task.finished`` だけ（始めた画面を見ていなければ、移らずにボタンを出す）（N24）。"""
    for name in ("drill.js", "fastest.js", "form.js", "queue.js", "shots.js"):
        for k in re.finditer(r"Task\.start\(.*?\n    [};]", _js(name), re.S):
            assert not re.search(r"[^.]go\(", k[0].split("okk) =>", 1)[-1].split("onclick", 1)[0]), (name, k[0][:300])


def test_impossible_speed_limit_is_the_same_everywhere():
    """ありえない速さの境目は 1 つ。結果の画面・一覧・いちばん速いスマッシュが同じ決まりを使う（N25）。"""
    from smash_speed.batch import MAX_PLAUSIBLE_KMH

    assert float(re.search(r"const MAX_KMH = (\d+);", _js("core.js"))[1]) == MAX_PLAUSIBLE_KMH
    assert "MAX_KMH =" not in _js("fastest.js") and "resultDoubt(" in _js("fastest.js")
    assert _js("views.js").count("resultDoubt(R)") == 3


def test_shot_list_made_with_a_provisional_calibration_can_be_opened():
    """「まとめて解析」が仮の合わせで作った一覧は、コートを合わせる前でも見られる（前は「先にコートを合わせて」で止まった）。"""
    js = _js("shots.js")
    render = js[js.index("  async render(el) {"):js.index("  renderExport(")]
    assert "!requireCalib(el)) return;" not in render and "else if (!mine) { requireCalib(el); return; }" in render
    assert "calib_provisional" in render and "r.camera_center" in render


def test_analysis_warnings_reach_the_screens():
    """処理の途中の「[注意]」はログにしか出ないので、保存された注意（途中で切れた動画・スロー動画・カメラが動いた）を画面に出す。"""
    from smash_speed.slow_motion import slow_motion_warning

    core = _js("core.js")
    assert "warnBox(App.meta.warnings)" in core and "video_warnings" in _js("shots.js") and "camera_moved" in _js("shots.js")
    assert "warnBox((r.warnings" in _js("drill.js")
    # 画面では、コマンドの書き方を消す（元の文が変わったら、ここで気づく）
    src = Path(slow_motion_warning.__code__.co_filename).read_text(encoding="utf-8")
    assert "（コマンドでは --capture-fps）" in src and "（コマンドでは --capture-fps）" in core and "1 秒のコマ数" in src


def test_low_confidence_mark_matches_what_is_left_out_of_the_average():
    """一覧の「低い」は、平均・最高に入れない初速と同じ境目（ずれると、「低い」スマッシュが印なしで最高になる）。"""
    from smash_speed.speed_range import MIN_CONFIDENCE

    assert float(re.search(r"const LOW_CONF = ([\d.]+);", _js("shots.js"))[1]) == MIN_CONFIDENCE


def test_wide_mark_uses_the_narrow_range_when_there_is_one():
    """「幅が広い」は、足す前の範囲（same_*）があればそちらで決める。なければ今までどおり、出している範囲で決める。"""
    core = _js("core.js")
    funcs = core[core.index("const MAX_KMH"):core.index("/** 入れた数を読む")]
    cases = """[{kmh: 300, ci_low_kmh: 220, ci_high_kmh: 380}, {kmh: 300, ci_low_kmh: 220, ci_high_kmh: 380, same_low_kmh: 270, same_high_kmh: 330},
      {kmh: 300, ci_low_kmh: 270, ci_high_kmh: 330}, {kmh: 300, ci_low_kmh: null, ci_high_kmh: null}, {kmh: 460, ci_low_kmh: 450, ci_high_kmh: 470},
      {speed_initial_kmh: 300, speed_initial_ci_low_kmh: 220, speed_initial_ci_high_kmh: 380},
      {speed_initial_kmh: 300, speed_initial_ci_low_kmh: 220, speed_initial_ci_high_kmh: 380, same_video_ci_low_kmh: 270, same_video_ci_high_kmh: 330},
      {speed_initial_kmh: 300, speed_initial_ci_low_kmh: 150, speed_initial_ci_high_kmh: 450, same_video_ci_low_kmh: 200, same_video_ci_high_kmh: 400}]"""
    if not shutil.which("node"):
        pytest.skip("node がない")
    out = subprocess.run(["node", "-e", f"{funcs}\nconsole.log(JSON.stringify({cases}.map(resultDoubt)))"],
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    assert json.loads(out) == ["wide", "", "", "wide", "odd", "wide", "", "wide"]


def test_drill_table_says_why_its_numbers_differ():
    """まとめは数え直した本数、表は見つけたままの本数。違うときは理由を出す（N26）。"""
    js = _js("drill.js")
    assert "st.streak_hits.max !== Math.max(" in js and "この表は見つけたままの数です" in js


def test_big_calibration_misfits_are_gathered():
    """「ずれが大きめ」をまとめる形（正規表現）は、``calibWarnText`` が作る言葉と合っている（N27）。"""
    core = _js("core.js")
    line = next(x for x in core.splitlines() if "px と大きめです。点の位置を" in x)
    text = re.search(r"return `(.+)`;", line)[1].replace("${label(m[1])}", "手前・左の角").replace("${m[3]}", "15.0")
    rx = re.search(r"const m = /(\^\(「.+?)/\.exec\(t\)", core)[1]
    assert re.search(rx, text).groups() == ("「手前・左の角」", "15.0")
    assert "calibWarnList(c.warnings" in _js("calib.js")


def test_near_and_far_follow_the_camera_everywhere():
    """「手前・奥」はカメラの位置で決まる。決める所は 1 つだけで、``h`` を手前と決め打ちしない（N28）。"""
    js = _js("shots.js")
    assert js.count("(cx < 0) ?") == 1
    assert "手前 ${" not in js and "奥 ${" not in js


def test_long_result_lists_are_folded():
    """結果の一覧は 2 つの表とも、長いときは途中まで出す（N29）。"""
    views = _js("views.js")
    body = views.split("App.views.list = {", 1)[1].split("\n};", 1)[0]
    assert body.count("foldRows(") == 2 and "function foldRows(table, view, key" in _js("core.js")


def test_drill_scene_moves_to_the_next_rally_in_table_order():
    """場面の「前の・次の打ち合い」は、表の今の並び（時刻の順・本数の順）のまま移る（N30）。"""
    js = _js("drill.js")
    assert 'const order = $$("tbody tr", card).map((tr) => +tr.dataset.i)' in js
    assert js.count('id="prevseg"') == js.count('id="nextseg"') == 1


def test_files_are_opened_through_one_door():
    """ファイル・フォルダを開く所は ``openPath`` だけ（スマホからはデスクトップのアプリで開けないため。N31）。"""
    for f in STATIC.glob("*.js"):
        assert f.read_text(encoding="utf-8").count("/api/open") == (1 if f.name == "core.js" else 0), f.name


def test_first_screen_leads_to_real_screens():
    """最初の画面の「調べること」は、どれもメニューにある画面へ行く（N32）。"""
    views, core = _js("views.js"), _js("core.js")
    ids = re.findall(r'\{ id: "(\w+)"', views[views.index("const AIMS = ["):views.index("];", views.index("const AIMS = ["))])
    nav = re.findall(r'id: "(\w+)"', core[core.index("const NAV = ["):core.index("];", core.index("const NAV = ["))])
    assert ids == ["drill", "fastest", "shots"] and set(ids) <= set(nav)


def test_menu_keeps_developer_screens_apart():
    """開発用の画面は、メニューのいちばん下のまとまりだけに置く。画面の並びに重なりはない（N35）。"""
    core = (STATIC / "core.js").read_text(encoding="utf-8")
    nav = core[core.index("const NAV = ["):core.index("];", core.index("const NAV = ["))]
    parts = {g.split('"')[0]: re.findall(r'id: "(\w+)"', g) for g in nav.split('group: "')[1:]}
    dev = [k for k in parts if k.startswith("開発用")]
    assert dev == [list(parts)[-1]] and parts[dev[0]] == ["posejoints", "tools", "agent"]
    ids = sum(parts.values(), [])
    assert len(ids) == len(set(ids)) == 17


def test_long_videos_get_a_zoomed_timeline():
    """長い動画には広げた時間軸も出し、2 本とも同じ描き方・なぞり方をする。打球音の一覧は一度に全部は出さない（N38）。"""
    view = (STATIC / "frameview.js").read_text(encoding="utf-8")
    body = view[view.index("class Timeline {"):]
    assert "this.strip(this.canvas, 0, this.dur)" in body and "this.strip(this.zoom, this.z0, this.z0 + ZOOM_S)" in body
    assert "for (const c of [this.canvas, this.zoom])" in body
    clip = (STATIC / "views.js").read_text(encoding="utf-8")
    assert "rows.slice(n, n + 30).forEach(add)" in clip


def test_calib_draft_stays_with_its_video():
    """コート合わせの途中で別の動画を開いたとき（下の帯のボタンなど）、前の動画の点を今の動画に書かない（N43）。"""
    js = (STATIC / "calib.js").read_text(encoding="utf-8")
    assert "saveDraft() { if (this.points && App.meta && App.meta.path === this.video) App.save(" in js
    assert "this.video = App.meta.path;" in js


def test_calibration_returns_to_the_purpose():
    """「ショットの一覧」などのためにコートを合わせたら、済んだ後はその画面に戻る（スマッシュ 1 本の手順 3 へ連れて行かない）。"""
    calib, core, views = ((STATIC / f).read_text(encoding="utf-8") for f in ("calib.js", "core.js", "views.js"))
    assert calib.count("calibDone()") == 2 and 'calibDone("home")' in calib and 'go("plane")' not in calib
    assert "calibFor(App.current)" in core and "a.video === App.meta.path" in core
    assert "calibFor(view)" in views and 'calibFor("home")' in views and "calibFor(null)" in views


def test_task_bar_shows_how_far_it_is_when_the_time_is_known():
    """残りの目安があるときは、下の帯の棒を進んだ割合にし、ほかの文に押されても見える幅を残す。"""
    core, css = ((STATIC / f).read_text(encoding="utf-8") for f in ("core.js", "style.css"))
    assert "100 * r.elapsed_s / (r.elapsed_s + r.left_s)" in core and "this.bar(r);" in core
    assert "min-width: 90px" in css[css.index(".taskbar .prog {"):css.index(".taskbar .prog i {")]
    assert css.index(".taskbar.known .prog i") < css.index(".taskbar.done .prog i")      # 終わったら、端まで緑にする


def test_single_hits_are_folded_in_the_drill_table():
    """1 本だけの打ち合いは、はじめは表に出さない。数は見出しに書き、全部が 1 本のときと、選んでいる 1 本は隠さない。"""
    js = (STATIC / "drill.js").read_text(encoding="utf-8")
    assert "fold = nOne > 0 && nOne < segs.length" in js and "うち 1 本だけ ${nOne} 回" in js
    assert "apart = fold && st.n_single != null" in js and "${segs.length - nOne} 回・ほかに 1 本だけ ${nOne} 回" in js   # まとめの回数とそろえる
    assert "!fold || this.ones || s.n_hits > 1 || s.i === this.sel" in js


def test_a_finished_video_is_shown_when_coming_back_from_another_screen():
    """動画を作っている間に別の画面へ移っても、戻るボタンで「開く」ボタンの所が出る（前は画面の一番上に出て、探さないと見つからなかった）。"""
    js = {n: _js(n) for n in ("core.js", "drill.js", "shots.js", "views.js")}
    assert "scrollIntoView" in js["core.js"].split("finished(okk, view", 1)[1].split("\n  },", 1)[0]
    for name, spot in (("drill.js", "hlopen"), ("shots.js", "xopen"), ("shots.js", "hopen"), ("views.js", "hs-hlopen")):
        assert re.search(rf'Task\.finished\(okk, "\w+", "\w+", "#{spot}"\)', js[name]) and f'id="{spot}"' in js[name], (name, spot)


def test_the_fastest_ranking_says_what_was_not_analyzed():
    """順位は詳しく解析したものの中だけ。残りの数・1 位より速いかもしれない数と、手で足す方法を画面に書く。"""
    js = _js("fastest.js")
    assert "個の中</b>でのものです" in js and "まだ解析していません" in js and "個に印を付ける" in js
    assert "c.too_fast || (c.rough_kmh ?? 0) * 1.3 >= best.result.kmh" in js      # だいたいの初速の誤差（±30% ほど）を見る
    assert 'id="byhand"' in js and 'go("clip")' in js and "F.n_rest" in _js("views.js")


def test_drills_that_cannot_be_compared_lead_to_the_queue():
    """比べられない前の練習があるときは、理由と、まとめて解析し直す道を出す。"""
    d, q = _js("drill.js"), _js("queue.js")
    assert "このままでは比べられません" in d and 'go("queue", { again: ' in d
    assert "済んだ基礎打ちも選ぶ" in q and "again: again.checked" in q and "このフォルダにない動画" in q


def test_low_confidence_speeds_are_marked_on_phones():
    """スマホの幅では確かさの列が隠れるので、「低い」初速だけ、初速の下に印を出す（パソコンの幅では出さない）。"""
    js, css = _js("shots.js"), (STATIC / "style.css").read_text(encoding="utf-8")
    assert re.search(r'const lowSm = c != null && c < LOW_CONF \? \'<div class="only-sm">.*確かさ低い', js)
    assert "${fmt(s.speed_kmh, 0)}</b>${lowSm}`" in js and '<td class="not-sm">${conf}</td>' in js
    wide, phone = css.split(".only-sm { display: none; }", 1)
    assert "only-sm" not in wide and ".only-sm { display: block; }" in phone.split("@media (max-width: 700px) {", 1)[1].split("\n}", 1)[0]
