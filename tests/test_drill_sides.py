"""基礎打ちの打った側（drill.py の G3。コート合わせなし・画像の上の 2 人）のテスト。"""

import json

import numpy as np
import pandas as pd
import pytest

from smash_speed.config import load_config
from smash_speed.drill import (DETECT_INFO_FILE, DRILL_PEOPLE_FILE, HITS_FILE, SIDES_INFO_FILE, assign_drill_sides,
                               group_people, hits_table, sides_for_dir, synthetic_sides_benchmark)
from smash_speed.hits import Hit
from smash_speed.shot_list import DETECTIONS_FILE
from smash_speed.synth_drill import DrillOptions

CFG = load_config()
W, H, FPS = 1920, 1080, 30.0


def _scene(n_hits: int = 10, interval: float = 0.8, bystander: bool = True, near_visible: bool = True):
    """画像の上の簡単な場面：手前の人（左下、大きく下の端で切れる）と奥の人（右上、小さい）が交互に打ち、
    シャトルは打った人の手元から相手の手元へまっすぐ飛ぶ。``bystander`` なら、画面の右の端で止まっている人を足す。"""
    near = np.array([400.0, 700.0])   # 手前の人の手元
    far = np.array([1400.0, 450.0])   # 奥の人の手元
    t_hits = 0.5 + interval * np.arange(n_hits)
    frames = np.arange(int((t_hits[-1] + 1.0) * FPS))
    t = frames / FPS
    xy = np.full((len(t), 2), np.nan)
    for k, th in enumerate(t_hits):
        a, b = (near, far) if k % 2 == 0 else (far, near)
        m = (t >= th) & (t < th + interval)
        f = (t[m] - th) / interval
        xy[m] = a + f[:, None] * (b - a)
    det = pd.DataFrame({"frame": frames, "timestamp": t, "x_px": xy[:, 0], "y_px": xy[:, 1],
                        "visible": np.isfinite(xy[:, 0]).astype(int), "confidence": 1.0, "track_id": 0})
    rows = []
    rng = np.random.default_rng(0)
    for f, tt in zip(frames, t):
        j = rng.normal(0, 5, 4)
        if near_visible:
            rows.append((f, tt, 250 + j[0], 500 + j[1], 550 + j[0], H, 0.9))          # 下の端で切れる
        rows.append((f, tt, 1340 + j[2], 380 + j[3], 1440 + j[2], 650 + j[3], 0.9))
        if bystander:
            rows.append((f, tt, 1800, 300, 1880, 520, 0.8))
    people = pd.DataFrame(rows, columns=["frame", "t", "x0", "y0", "x1", "y1", "score"])
    hits = [Hit(float(th), t_track=float(th)) for th in t_hits]
    return det, people, hits, ["h" if k % 2 == 0 else "o" for k in range(n_hits)]


def test_group_people_finds_the_two_hitters_and_drops_a_bystander():
    det, people, hits, _ = _scene()
    g, info = group_people(people, hits, det, W, H)
    assert info["split"] == "near_far"
    # 止まっている人（右の端）は打った瞬間のシャトルの近くにいないので外れる
    assert (g.person[g.x0 >= 1790] == "").all()
    assert (g.person[g.x0 < 600] == "h").all() and (g.person[(g.x0 > 1300) & (g.x0 < 1500)] == "o").all()


def test_assign_drill_sides_alternates_and_matches_truth():
    det, people, hits, truth = _scene()
    _, ev, info = assign_drill_sides(hits, det, people, W, H)
    assert [h.side for h in hits] == truth
    assert info["alternate_rate"] == 1.0 and info["n_sided"] == len(hits)
    assert len(ev) == len(hits) and set(ev.columns) >= {"reach_vote", "move_vote", "vote"}


def test_only_the_far_person_visible_still_gives_sides():
    # 手前の人がずっと画面の外でも、奥の人がシャトルに届く・届かないと、シャトルが奥の人から離れるかで決まる
    det, people, hits, truth = _scene(near_visible=False)
    _, _, info = assign_drill_sides(hits, det, people, W, H)
    assert info["split"] == "one_far"
    assert np.mean([h.side == s for h, s in zip(hits, truth)]) >= 0.9


def test_weak_points_on_the_only_visible_person_do_not_take_the_near_hits():
    # 手前の人が写らず、手前の人が打つ瞬間に、ふつうの見つけ方が奥の人の体の上の弱い点（確からしさ 0.6）を拾う（S66。IMG_5289）。
    # 弱い点を外して票にすれば、手前の人の打球は手前のまま。学習したモデルの検出（``length_px`` の列がない）はそのまま使う
    det, people, hits, truth = _scene(near_visible=False)
    det["length_px"] = 10.0
    for h, s in zip(hits, truth):
        if s == "h":
            m = (det.timestamp - h.t).abs() <= 0.07
            det.loc[m, ["x_px", "y_px", "confidence"]] = [1390.0, 500.0, 0.6]
    _, _, info = assign_drill_sides(hits, det, people, W, H)
    assert info["split"] == "one_far"
    assert np.mean([h.side == s for h, s in zip(hits, truth)]) >= 0.9
    model = det.drop(columns="length_px")
    assign_drill_sides(hits, model, people, W, H)
    assert np.mean([h.side == s for h, s in zip(hits, truth)]) < 0.9


def test_no_people_leaves_sides_empty():
    det, _, hits, _ = _scene()
    empty = pd.DataFrame(columns=["frame", "t", "x0", "y0", "x1", "y1", "score"])
    _, _, info = assign_drill_sides(hits, det, empty, W, H)
    assert info["n_sided"] == 0 and all(h.side == "" for h in hits)


def test_sides_for_dir_writes_hits_and_summary(tmp_path):
    det, people, hits, truth = _scene()
    det.to_csv(tmp_path / DETECTIONS_FILE, index=False)
    people.to_csv(tmp_path / DRILL_PEOPLE_FILE, index=False)
    hits_table(hits).to_csv(tmp_path / HITS_FILE, index=False)
    (tmp_path / DETECT_INFO_FILE).write_text(json.dumps({"frame_size": [W, H]}), encoding="utf-8")
    info = sides_for_dir(tmp_path, progress=lambda s: None)
    out = pd.read_csv(tmp_path / HITS_FILE)
    assert out.side.tolist() == truth
    saved = json.loads((tmp_path / SIDES_INFO_FILE).read_text(encoding="utf-8"))
    assert saved["n_sided"] == info["n_sided"] == len(truth)
    assert not json.loads((tmp_path / DETECT_INFO_FILE).read_text(encoding="utf-8")).get("video_warnings")


def test_sides_for_dir_notices_slow_motion_from_the_people_size(tmp_path):
    # シャトルが 1 秒に人の高さの 1.2 倍ほどしか動かない（画面の幅では 0.27 倍/秒で、画面の幅だけでは知らせない）
    det, people, hits, _ = _scene(interval=2.0)
    det.to_csv(tmp_path / DETECTIONS_FILE, index=False)
    people.to_csv(tmp_path / DRILL_PEOPLE_FILE, index=False)
    hits_table(hits).to_csv(tmp_path / HITS_FILE, index=False)
    (tmp_path / DETECT_INFO_FILE).write_text(json.dumps({"frame_size": [W, H], "video_warnings": []}), encoding="utf-8")
    said = []
    for _ in range(2):                                        # 打った側だけを決め直しても、2 回は足さない
        sides_for_dir(tmp_path, progress=said.append)
    warns = json.loads((tmp_path / DETECT_INFO_FILE).read_text(encoding="utf-8"))["video_warnings"]
    assert len(warns) == 1 and "スローモーション" in warns[0]
    assert sum(s.startswith("[注意]") for s in said) == 1


def test_sides_for_dir_checks_slow_motion_even_when_sides_are_not_decided(tmp_path):
    # シャトルの近くに誰もいない（打った人が 2 人とも画面の外・人として出ない）と打った側は決まらないが、
    # 写っている人の枠の高さ（300 px）で割った速さで確かめる（S29。画面の幅では 0.27 倍/秒で知らせない）
    det, _, hits, _ = _scene(interval=2.0, bystander=False)
    people = pd.DataFrame([(f, t, 1820, 400, 1900, 700, 0.9) for f, t in zip(det.frame, det.timestamp)],
                          columns=["frame", "t", "x0", "y0", "x1", "y1", "score"])
    det.to_csv(tmp_path / DETECTIONS_FILE, index=False)
    people.to_csv(tmp_path / DRILL_PEOPLE_FILE, index=False)
    hits_table(hits).to_csv(tmp_path / HITS_FILE, index=False)
    (tmp_path / DETECT_INFO_FILE).write_text(json.dumps({"frame_size": [W, H], "video_warnings": []}), encoding="utf-8")
    info = sides_for_dir(tmp_path, progress=lambda s: None)
    assert info.get("split") is None
    warns = json.loads((tmp_path / DETECT_INFO_FILE).read_text(encoding="utf-8"))["video_warnings"]
    assert len(warns) == 1 and "スローモーション" in warns[0]


@pytest.fixture(scope="module")
def bench():
    small = DrillOptions(n_streaks=2, streak_hits=(4, 10), pause_s=(3.0, 5.0))
    return synthetic_sides_benchmark(("drive", "smash_receive"), opts=small, extra_people="off_court", cfg=CFG)


def test_synthetic_drill_sides(bench):
    # 合成の斜めのカメラ（手前の人はほとんど画面の外）で、コートの外の人・隣のコートの人がいても 0.95 以上（完了の条件）
    assert bench["n_found"] >= 15
    assert bench["found"] >= 0.95 and bench["truth_hits"] >= 0.95
