"""お手本との類似度スコア（form_score.py、E5）のテスト。合成のスイングの角度・タイミングを変えて比べる。"""

import numpy as np
import pytest

from smash_speed.form_score import (
    Reference, dtw, main, make_reference, reference_from, reference_sensitivity, score, score_dir,
)
from smash_speed.pose_prep import normalize
from smash_speed.synth_pose import SwingParams, project_swing, side_camera, swing_times, vary

P = SwingParams()


def _pose(p=P, fps=60.0, time_scale=1.0, noise_px=0.0, seed=0, shot_id=""):
    seq = project_swing(p, side_camera(), swing_times(fps, 1.5, 0.8), noise_px=noise_px,
                        rng=np.random.default_rng(seed))
    seq.t = seq.t * time_scale
    n = normalize(seq.slice(-1.3, 0.8), 0.0)
    n.meta["shot_id"] = shot_id
    return n


REF = reference_from(_pose(), "base")


def test_dtw_aligns_a_shifted_series():
    a = np.sin(np.linspace(0, 6, 80))[:, None]
    b = np.sin(np.linspace(0, 6, 80) - 0.3)[:, None]
    d, path = dtw(a, b)
    assert path[0] == (0, 0) and path[-1] == (79, 79)
    assert d < np.sqrt(np.mean((a - b) ** 2)) * 0.5
    assert dtw(a, a)[0] == 0.0


def test_same_swing_scores_100_regardless_of_fps_and_size():
    for n in (_pose(), _pose(fps=120.0), _pose(vary(P, height_m=1.85))):
        s = score(n, REF)
        assert s.score_dtw > 98.5 and s.score_cos > 99.5


def test_score_falls_with_the_size_of_the_change():
    scores = [score(_pose(vary(P, elbow_impact_deg=e)), REF).score_dtw for e in (160, 150, 140, 120)]
    assert scores[0] > scores[1] > scores[2] > scores[3]
    assert scores[3] < 80
    cos = [score(_pose(vary(P, elbow_impact_deg=e)), REF).score_cos for e in (160, 140, 120)]
    assert cos[0] > cos[1] > cos[2]


def test_dtw_forgives_timing_but_not_shape():
    """10% ゆっくりのスイング（形は同じ）は、時間をずらして合わせると高い点。時間をずらさない比べ方では差が出る。"""
    slow = score(_pose(time_scale=1.1), REF)
    assert slow.score_dtw > 97 and slow.lockstep_deg > 3 * slow.dtw_deg
    bent = score(_pose(vary(P, elbow_impact_deg=130)), REF)
    assert bent.score_dtw < slow.score_dtw - 10


def test_small_noise_keeps_a_high_score():
    assert score(_pose(noise_px=1.0, seed=2), REF).score_dtw > 85


def test_average_reference_and_sensitivity(tmp_path):
    """お手本を差し替えると点は変わる。平均のお手本は、元のどのショットにも近い。"""
    group = [_pose(vary(P, elbow_impact_deg=e), shot_id=f"s{e}") for e in (150, 160, 170)]
    avg = make_reference(group, "avg")
    assert avg.sources == ["s150", "s160", "s170"]
    assert all(score(n, avg).score_dtw > 90 for n in group)
    path = avg.save(tmp_path / "avg.npz")
    back = Reference.load(path)
    assert back.name == "avg" and np.allclose(back.angles, avg.angles, equal_nan=True)
    with pytest.raises(ValueError):
        make_reference([])
    # お手本によって点の付き方が変わる（伸ばした肘のお手本では、伸ばしたショットほど点が高い）
    straight = reference_from(_pose(vary(P, elbow_impact_deg=175)), "straight")
    bent = reference_from(_pose(vary(P, elbow_impact_deg=125)), "bent")
    shots = {f"e{e}": _pose(vary(P, elbow_impact_deg=e)) for e in (125, 140, 155, 170)}
    table = {r.name: {k: score(n, r).score_dtw for k, n in shots.items()} for r in (straight, bent, REF)}
    sens = reference_sensitivity(table)
    assert sens["n_shots"] == 4
    assert sens["rank_correlation"]["straight / bent"] == pytest.approx(-1.0)
    assert set(sens["per_reference"]) == {"straight", "bent", "base"}


def test_score_dir_and_cli(tmp_path):
    form = tmp_path / "out" / "form"
    for e in (140, 160):
        _pose(vary(P, elbow_impact_deg=e), shot_id=f"v_{e}").save(form / "poses" / f"v_{e}.npz")
    rows, sens = score_dir(form, [REF])
    assert [r["shot_id"] for r in rows] == ["v_140", "v_160"] and rows[1]["score_dtw"] > rows[0]["score_dtw"]
    ref = tmp_path / "ref.npz"
    assert main(["make-ref", str(ref), str(form / "poses" / "v_160.npz")]) == 0
    assert main(["score", str(tmp_path / "out"), "--ref", str(ref)]) == 0
    text = (form / "scores.csv").read_text(encoding="utf-8-sig")
    assert text.splitlines()[0].startswith("shot_id,reference,score_dtw,score_cos")
    assert (form / "scores_sensitivity.json").exists()


# --- M5：関節の揺れ・欠けと点の動き ---

from smash_speed.form_score import (  # noqa: E402
    MISS_DROP, NOISE_DROP, _synth_pose, compare, jitter, missing, noise_effect, noise_table,
)


def test_jitter_estimate_matches_the_added_noise():
    """コマごとの揺れ（胴体の長さに対する割合）を、姿勢の列だけから 15% 以内で見積もる。揺れがなければ 0。"""
    for fps in (30.0, 60.0, 120.0):
        assert jitter(_synth_pose(P, fps, 0.0, 1)) < 1e-4
        for rel in (0.005, 0.01, 0.03):
            est = np.mean([jitter(_synth_pose(P, fps, rel, k)) for k in range(3)])
            assert est == pytest.approx(rel, rel=0.15)


def test_missing_joints_are_counted_and_lower_the_score():
    clean = _synth_pose(P, 60.0, 0.01, 1)
    holed = _synth_pose(P, 60.0, 0.01, 1, drop=0.3, run=6)
    assert missing(clean) == 0.0 and 0.15 < missing(holed) < 0.5
    ref = reference_from(_synth_pose(P, 60.0, 0.0, 0), "c")
    a, b = score(clean, ref), score(holed, ref)
    assert b.missing == pytest.approx(missing(holed))
    assert b.noise_drop > a.noise_drop + 2 and b.score_sd > a.score_sd


def test_noise_lowers_the_score_less_than_before():
    """胴体の 1% の揺れ（1 px）で、同じスイングは 60 fps で 94 点以上（前の版は 90 点）。形の違いは見分けられるまま。"""
    ref = reference_from(_synth_pose(P, 60.0, 0.0, 0), "c")
    same = [score(_synth_pose(P, 60.0, 0.01, k + 1), ref).score_dtw for k in range(8)]
    bent = [score(_synth_pose(vary(P, elbow_impact_deg=150), 60.0, 0.01, k + 1), ref).score_dtw for k in range(8)]
    assert 94 < np.mean(same) < 99
    assert np.mean(same) - np.mean(bent) > 5 and max(bent) < min(same)
    # 表の目安と合う（下がり方 ±1 点）
    s = score(_synth_pose(P, 60.0, 0.01, 1), ref)
    assert s.noise_drop == pytest.approx(NOISE_DROP[60][2], abs=1.0)
    assert 100 - np.mean(same) == pytest.approx(s.noise_drop, abs=1.0)


def test_compare_does_not_call_a_noise_difference_an_improvement():
    """同じ形で揺れだけ小さくなった（2% → 1%）2 本は、点がいつも上がっても「変わらない」。本当の形の違いは見つける。"""
    ref = reference_from(_synth_pose(P, 60.0, 0.0, 0), "c")
    noisy_to_clean = [compare(score(_synth_pose(P, 60.0, 0.02, 2 * k + 1), ref),
                              score(_synth_pose(P, 60.0, 0.01, 2 * k + 2), ref)) for k in range(16)]
    assert all(c["diff"] > 0 for c in noisy_to_clean)              # 何もしなければ 16 本とも「上がった」
    assert sum(c["changed"] for c in noisy_to_clean) <= 1
    better = [compare(score(_synth_pose(vary(P, elbow_impact_deg=140), 60.0, 0.01, 2 * k + 1), ref),
                      score(_synth_pose(P, 60.0, 0.01, 2 * k + 2), ref)) for k in range(8)]
    assert all(c["verdict"] == "上がった" for c in better)
    worse = compare(score(_synth_pose(P, 60.0, 0.01, 1), ref),
                    score(_synth_pose(vary(P, elbow_impact_deg=140), 60.0, 0.01, 2), ref))
    assert worse["verdict"] == "下がった" and worse["margin"] >= 1.0


def test_compare_reads_rows_without_noise_columns():
    """前の版の scores.csv の行（揺れの列がない・文字列）は、胴体の 1% の揺れとみなす。点がなければ比べない。"""
    old_a, old_b = {"score_dtw": "80.0"}, {"score_dtw": "81.5"}
    c = compare(old_a, old_b)
    assert c["verdict"] == "変わらない" and c["margin"] >= 1.0
    assert compare(old_a, {"score_dtw": "95"})["verdict"] == "上がった"
    assert compare(old_a, {"score_dtw": None})["verdict"] == "比べられない"


def test_noise_effect_interpolates_fps_and_extrapolates_large_noise():
    d30, s30 = noise_effect(0.01, 30.0)
    d45, _ = noise_effect(0.01, 45.0)
    d60, s60 = noise_effect(0.01, 60.0)
    assert d30 > d45 > d60 and s30 > s60
    assert noise_effect(0.08, 60.0)[0] > noise_effect(0.05, 60.0)[0]
    assert noise_effect(0.01, 240.0) == noise_effect(0.01, 120.0)
    assert noise_effect(0.01, 60.0, miss=0.1)[0] == pytest.approx(d60 + MISS_DROP[1])
    assert all(np.isnan(noise_effect(np.nan, 60.0)))


def test_noise_table_reproduces_the_stored_values():
    t = noise_table(fps_list=(60.0,), rels=(0.0, 0.01), n=8, miss_runs_s=(0.1,))
    assert t["fps"][60]["drop"][0] == pytest.approx(0.0, abs=0.01)
    assert t["fps"][60]["drop"][1] == pytest.approx(NOISE_DROP[60][2], abs=1.0)
    assert t["fps"][60]["jitter_est"][1] == pytest.approx(0.01, rel=0.15)
    assert t["miss"]["drop"][0] == 0.0 and t["miss"]["drop"][2] > t["miss"]["drop"][1] > 0


def test_old_reference_is_resmoothed_on_load(tmp_path):
    """前の版のお手本（angles_version なし）は、読むときに同じ幅でならし直す（新しく作ったお手本に近くなる）。"""
    import json as _json
    from smash_speed.form_score import ANGLES_VERSION, _score_smooth

    n = _synth_pose(P, 60.0, 0.02, 3)
    new = reference_from(n, "new")
    rough = new.angles + np.random.default_rng(0).normal(0, 3.0, new.angles.shape)
    path = tmp_path / "old.npz"
    np.savez_compressed(path, t=new.t, angles=rough, vectors=new.vectors,
                        info=_json.dumps({"name": "old", "sources": []}))
    old = Reference.load(path)
    assert np.sqrt(np.mean((old.angles - new.angles) ** 2)) < 0.5 * np.sqrt(np.mean((rough - new.angles) ** 2))
    assert np.allclose(old.angles[:, 0], _score_smooth(rough[:, 0], 60.0))
    back = Reference.load(new.save(tmp_path / "new.npz"))
    assert np.allclose(back.angles, new.angles, equal_nan=True) and ANGLES_VERSION == 2


def test_compare_cli(tmp_path, capsys):
    form = tmp_path / "out" / "form"
    _synth_pose(vary(P, elbow_impact_deg=140), 60.0, 0.01, 1).save(form / "poses" / "v_a.npz")
    _synth_pose(P, 60.0, 0.01, 2).save(form / "poses" / "v_b.npz")
    ref = tmp_path / "ref.npz"
    reference_from(_synth_pose(P, 60.0, 0.0, 0), "clean").save(ref)
    assert main(["score", str(tmp_path / "out"), "--ref", str(ref)]) == 0
    header = (form / "scores.csv").read_text(encoding="utf-8-sig").splitlines()[0]
    assert header.endswith("jitter_px,jitter_rel,missing,noise_drop,score_sd,fps")
    capsys.readouterr()
    assert main(["compare", str(tmp_path / "out"), "v_a", "v_b"]) == 0
    assert "上がった" in capsys.readouterr().out
    assert main(["compare", str(tmp_path / "out"), "v_a", "nothing"]) == 1
