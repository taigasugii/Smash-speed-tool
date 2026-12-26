"""打球の仮の正解を人が確かめる画面（``smash_speed/hit_check.py``）。"""

import csv
import json
import subprocess

import cv2
import numpy as np
import pandas as pd
import pytest

from smash_speed import hit_check as hc
from smash_speed.video_io import find_tool

TRUTH = pd.DataFrame({"t_s": [1.0, 2.0, 3.0, 4.0, 5.0, 90.0],
                      "note": ["", "画面の外", "決められない", "つなぎ（拾った球をすくい上げる）", None, ""]})


def test_pools_sort_places_by_agreement_and_skip_pickups():
    p = hc.pools(TRUTH, [1.1, 3.05, 4.1, 7.0], [1.05, 2.0, 5.2, 7.2, 8.0, 95.0], [[0.0, 10.0]])
    assert p == {"unsure": [3.0], "truth_only": [2.0, 5.0], "found_only": [7.0], "agree": [1.0], "neither": [8.0]}


def test_draw_is_repeatable_and_mixes_the_kinds():
    pools = {"A": {k: list(np.arange(50) + 0.1 * i) for i, k in enumerate(hc.KINDS)}}
    plan = hc.draw(pools)
    assert plan == hc.draw(pools) and len(plan["items"]) == sum(hc.KINDS.values()) == 80
    assert plan["population"] == dict.fromkeys(hc.KINDS, 50)
    half = [i["kind"] for i in plan["items"][:40]]       # 半分でやめても、どの種類もほぼ半分
    assert all(abs(half.count(k) - n / 2) <= 1.5 for k, n in hc.KINDS.items())


def test_real_plan_leaves_the_unused_windows_alone():
    unused = json.loads((hc.TRUTH / "drill_n16_windows.json").read_text(encoding="utf-8"))
    used = [json.loads((hc.TRUTH / f).read_text(encoding="utf-8")) for f in ("drill_windows.json", "drill_extra_windows.json")]
    assert all(b <= lo or a >= hi for n in unused for a, b in unused[n] for f in used for lo, hi in f[n])


def _plan(answers: dict[str, list[str]], population: dict[str, int]):
    items = [{"id": f"{k}{i}", "video": "A", "t_s": float(i), "kind": k} for k, v in answers.items() for i in range(len(v))]
    return {"population": population, "items": items}, {f"{k}{i}": {"answer": a} for k, v in answers.items() for i, a in enumerate(v)}


def test_error_rates_weight_each_kind_by_its_size():
    population = {"unsure": 1, "truth_only": 20, "found_only": 40, "agree": 180, "neither": 100}
    plan, ans = _plan({"unsure": ["unknown"], "truth_only": ["hit", "no"], "found_only": ["hit"] + ["no"] * 3,
                       "agree": ["hit"] * 9 + ["no", "unknown"], "neither": ["no"] * 5}, population)
    r = hc.error_rates(plan, ans)
    assert r["wrong"][0] == pytest.approx(1 - (180 * 0.9 + 20 * 0.5) / 200)
    assert r["missed"][0] == pytest.approx(10 / (10 + 172))
    for v in (r["wrong"], r["missed"]):
        assert 0 <= v[1] < v[0] < v[2] <= 1
    assert r["kinds"]["agree"]["unknown"] == 1
    assert hc.error_rates(plan, {})["wrong"] is None and "まだ出せない" in hc.report(plan, {})


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """音つきの合成の動画（1.5・3・4.5 秒に白い点が光って鳴る）から、用意まで済ませた場所（日本語の名前）。"""
    d = tmp_path_factory.mktemp("確かめ")
    flash = "+".join(f"between(t,{t},{t + 0.05})" for t in (1.5, 3.0, 4.5))
    subprocess.run([find_tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=640x360:r=30:d=6",
                    "-f", "lavfi", "-i", f"aevalsrc='sin(2*PI*1000*t)*({flash})':d=6",
                    "-vf", f"drawbox=x=300:y=160:w=40:h=40:color=white:t=fill:enable='{flash}'",
                    "-pix_fmt", "yuv420p", str(d / "A.mp4")], check=True)
    plan = {"population": {"agree": 3}, "items": [{"id": f"A_{t:.2f}", "video": "A", "t_s": t, "kind": "agree"} for t in (0.4, 1.5, 3.0)]}
    hc.prepare(plan, d, d / "out")
    return d / "out"


def test_clip_shows_the_mark_at_the_asked_moment(made):
    cap = cv2.VideoCapture(str(made / "clips" / "A_1.50.mp4"))
    marked, flashed = [], []
    for i in range(200):
        ok, img = cap.read()
        if not ok:
            break
        b, g, r = img[5, 320].astype(int)
        if r > 180 and g > 180 and b < 100:
            marked.append(i / 30)
        if img[180, 320].min() > 200:
            flashed.append(i / 30)
    cap.release()
    assert 1.7 <= i / 30 <= 1.9
    assert np.mean(marked) == pytest.approx(hc.HALF_S, abs=0.05) and 0.13 <= len(marked) / 30 <= 0.27
    assert flashed[0] == pytest.approx(hc.HALF_S, abs=0.04)      # 打った瞬間（光）が印の真ん中
    start = (made / hc.START_FILE).read_text(encoding="utf-8")
    assert str(made.resolve()) in start and "hit_check serve" in start


def test_answers_are_kept_and_nothing_is_given_away(made):
    app = hc.make_app(made).test_client()
    page = app.get("/").get_data(as_text=True)
    assert "打っていない" in page and "分からない" in page
    listing = app.get("/api/items")
    assert listing.json == [None] * 3
    clip = app.get("/clip/1.mp4", headers={"Range": "bytes=0-99"})
    assert clip.status_code == 206
    told = listing.get_data(as_text=True) + str(clip.headers) + page      # 種類・時刻・動画の名前は渡さない
    assert not any(w in told for w in ("agree", "A_1.50", "truth_only", "found_only"))
    assert app.post("/api/answer", json={"n": 1, "answer": "hit", "seconds": 4.2}).json["ok"]
    assert app.post("/api/answer", json={"n": 0, "answer": "no", "seconds": 3}).json["ok"]
    assert app.post("/api/answer", json={"n": 1, "answer": "unknown"}).json["ok"]        # 付け直し
    for bad in ({"n": 9, "answer": "hit"}, {"n": 0, "answer": "x"}, {}):
        assert app.post("/api/answer", json=bad).status_code == 400
    again = hc.make_app(made).test_client()          # 開き直しても続きから
    assert again.get("/api/items").json == ["no", "unknown", None]
    with (made / hc.ANSWERS_FILE).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["id"] for r in rows] == ["A_1.50", "A_0.40"] and {r["labeled_by"] for r in rows} == {"human"}


def test_only_its_own_page_can_answer(made):
    app = hc.make_app(made).test_client()
    assert app.post("/api/answer", json={"n": 0, "answer": "hit"}, headers={"Origin": "http://example.com"}).status_code == 403
    assert app.get("/api/items", headers={"Host": "example.com"}).status_code == 403
