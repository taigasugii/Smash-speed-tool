"""基礎打ちの動画のショットの一覧で、基礎打ちの打球を使う（N2）。"""

import json

import numpy as np

from smash_speed.config import load_config
from smash_speed.drill import STATS_FILE, drill_kind_for, drill_tracks
from smash_speed.hits import match_hits
from smash_speed.physics import PhysicsParams
from smash_speed.shot_list import drill_shot_hits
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
