"""基礎打ちの動画のショットの一覧で、基礎打ちの打球を使う（N2）。"""

import json

import numpy as np

from smash_speed.config import load_config
from smash_speed.drill import STATS_FILE, drill_kind_for, drill_tracks
from smash_speed.hits import match_hits
from smash_speed.physics import PhysicsParams
from smash_speed.shot_list import analyze_hits, drill_shot_hits
from smash_speed.synth_drill import DrillOptions, make_drill_scene, observe_drill
from smash_speed.synth_rally import named_rally_camera

CFG = load_config()
PHYS = PhysicsParams.from_config(CFG)


def test_drill_kind_comes_from_the_screen_or_the_known_labels(tmp_path):
    out = tmp_path / "IMG_1_shots"
    assert drill_kind_for(tmp_path / "IMG_1.MOV", out) is None               # 分からない動画は今までどおり
    assert drill_kind_for(tmp_path / "IMG_5286.MOV", out) == "drive"          # 種類の分かっている練習の動画
    d = tmp_path / "drills" / "IMG_1"
    d.mkdir(parents=True)
    (d / STATS_FILE).write_text(json.dumps({"kind": None}), encoding="utf-8")
    assert drill_kind_for(tmp_path / "IMG_1.MOV", out) is None
    (d / STATS_FILE).write_text(json.dumps({"kind": "smash"}), encoding="utf-8")
    assert drill_kind_for(tmp_path / "IMG_1.MOV", out) == "smash"
    (d / STATS_FILE).write_text("こわれた", encoding="utf-8")
    assert drill_kind_for(tmp_path / "IMG_1.MOV", out) is None


def test_drill_shot_hits_have_court_sides():
    rng = np.random.default_rng([3, 5])
    cam = named_rally_camera("oblique", CFG)
    opts = DrillOptions(n_streaks=5, streak_hits=(6, 12), pause_s=(3.0, 6.0))
    ob = observe_drill(make_drill_scene(rng, PHYS, "drive", opts), cam, 30.0, rng, opts)
    truth_t, truth_side = ob.truth.hits.t.to_numpy(), list(ob.truth.hits.side)
    det, _ = drill_tracks(ob.det.drop(columns=["source"], errors="ignore"), cam.width)
    hits = drill_shot_hits(det, 30.0, ob.onsets, cam, ob.players)
    m = match_hits(hits, truth_t, truth_side, tol_s=0.3)
    assert m["tp"] >= 0.7 * len(truth_t) and m["side_correct"] >= 0.9 * m["tp"]
    assert drill_shot_hits(det, 30.0, [], cam) is None                     # 打球音がなければ使わない


def test_short_range_keeps_the_drill_hits():
    """短い範囲で並びから選べないときも、試合用の見つけ方に替えず、基礎打ちの決まりの打球を使う。"""
    from smash_speed.drill import drill_rule_hits
    from smash_speed.drill_pick import pick_drill_hits
    from smash_speed.hits import find_hits

    cam = named_rally_camera("oblique", CFG)
    size = (cam.width, cam.height)
    opts = DrillOptions(n_streaks=1, streak_hits=(10, 12))
    total = {"drill": 0, "match": 0}
    for seed in range(3):
        rng = np.random.default_rng([6, seed])
        ob = observe_drill(make_drill_scene(rng, PHYS, "smash_receive", opts), cam, 30.0, rng, opts)
        truth_t, truth_side = ob.truth.hits.t.to_numpy(), list(ob.truth.hits.side)
        det, _ = drill_tracks(ob.det.drop(columns=["source"], errors="ignore"), cam.width)
        rule = drill_rule_hits(det, 30.0, ob.onsets, size)
        assert rule and pick_drill_hits(det, 30.0, ob.onsets, size, rule) is None    # 手がかりが足りない短さ
        hits = drill_shot_hits(det, 30.0, ob.onsets, cam, ob.players)
        assert [h.t for h in hits] == [h.t for h in rule] and all(h.side in ("h", "o") for h in hits)
        for name, hs in (("drill", hits), ("match", find_hits(det, 30.0, ob.onsets, camera=cam, players=ob.players))):
            m = match_hits(hs, truth_t, truth_side)
            total[name] += m["side_correct"] - m["fp"]
    assert total["drill"] > total["match"]


def test_drill_shots_get_the_right_hit_time_and_speed():
    """音の遅れを 2 回引くと、打った時刻が 1 コマ（30 ms）ほど早くなり、初速が 2 割ずれていた。"""
    rng = np.random.default_rng([4, 5])
    cam = named_rally_camera("oblique", CFG)
    opts = DrillOptions(n_streaks=3, streak_hits=(8, 10), pause_s=(3.0, 4.0))
    scene = make_drill_scene(rng, PHYS, "drive", opts)
    ob = observe_drill(scene, cam, 30.0, rng, opts)
    det, _ = drill_tracks(ob.det.drop(columns=["source"], errors="ignore"), cam.width)
    hits = drill_shot_hits(det, 30.0, ob.onsets, cam, ob.players)
    shots = analyze_hits(det, hits, cam, PHYS, CFG, ci=False, players=ob.players, progress=lambda m: None, fit_backend="batch")
    truth = [s for r in scene.rallies for s in r.segments]
    t = np.array([s.t_hit for s in truth])
    pairs = [(s, truth[int(np.argmin(np.abs(t - s.t_hit_s)))]) for s in shots if s.speed_kmh is not None]
    pairs = [(s, x) for s, x in pairs if abs(s.t_hit_s - x.t_hit) < 0.1]
    assert len(pairs) >= 0.6 * len(truth)
    assert np.median([abs(s.t_hit_s - x.t_hit) for s, x in pairs]) < 0.012
    assert np.median([abs(s.speed_kmh / 3.6 / x.speed0 - 1) for s, x in pairs]) < 0.12
