"""初速の 95% の範囲と確かさ（speed_range.py）。"""

import math

import numpy as np
import pytest

from smash_speed.config import load_config
from smash_speed.physics import PhysicsParams
from smash_speed.shot_fit import synthetic_benchmark
from smash_speed.speed_range import (FREE_RANGE, MAX_RMS_PX, Z_TABLE, confidence_of, join_gap, range_of, relative_sigma, shot_ranges,
                                     shot_sigma)

K = PhysicsParams.from_config(load_config()).k


def test_each_cause_widens_the_range():
    base = relative_sigma(40.0, 0.4, 3.0, 1.5, K)
    assert relative_sigma(40.0, 4.0, 3.0, 1.5, K) > base          # 当てはめの誤差
    assert relative_sigma(80.0, 0.8, 3.0, 1.5, K) > base          # 速い球（打った時刻の誤差）
    assert relative_sigma(40.0, 0.4, 7.0, 1.5, K) > base          # 遠くまで見えていた球（落ちる速さ）
    assert relative_sigma(40.0, 0.4, 3.0, 6.0, K) > base          # 画像の上のずれ
    assert relative_sigma(40.0, 0.4, 3.0, 3.0, K, 3840) == pytest.approx(base)     # 4K の 3 px は、横 1920 の 1.5 px と同じ


def test_missing_or_broken_numbers_give_a_wide_range():
    base = relative_sigma(40.0, 0.4, 3.0, 1.5, K)
    for s in (relative_sigma(40.0, None, 3.0, 1.5, K), relative_sigma(40.0, math.nan, 3.0, 1.5, K),
              relative_sigma(40.0, 0.4, 3.0, math.inf, K)):
        assert math.isfinite(s) and s > 5 * base
    assert relative_sigma(40.0, 0.4, 3.0, 1e9, K) == relative_sigma(40.0, 0.4, 3.0, MAX_RMS_PX, K)


def test_range_and_confidence_follow_sigma():
    lo, hi = range_of(200.0, 0.05)
    assert lo < 200 < hi and lo * hi == pytest.approx(200.0**2)
    assert range_of(200.0, 0.4) is not None and range_of(200.0, 0.6) is None        # 広すぎる範囲は出さない
    c = [confidence_of(s) for s in (0.05, 0.1, 0.2, 0.6)]
    assert c == sorted(c, reverse=True) and 0 < c[-1] < 0.3 and 0.7 < c[0] <= 0.95
    assert list(Z_TABLE) == sorted(Z_TABLE)


def test_clues_widen_the_range():
    base = shot_sigma(0.05, 0.05, 0.1)
    assert shot_sigma(0.10, 0.05, 0.1) > base and shot_sigma(0.05, 0.10, 0.1) > base
    assert shot_sigma(0.05, 0.05, 1.0) > 2 * base                   # つなぎ目が 1 m 離れている
    assert base < shot_sigma(0.05, 0.05, None) < shot_sigma(0.05, 0.05, 1.0)      # 前のショットがない
    assert shot_sigma(0.05, 0.05, 3.0) == shot_sigma(0.05, 0.05, 50.0)
    assert shot_sigma(0.05, 1e9, 0.1) == shot_sigma(0.05, FREE_RANGE[1], 0.1)


def test_shot_ranges_without_fits():
    from smash_speed.shot_fit import ShotFit

    assert shot_ranges([], None) == [] and shot_ranges([ShotFit(1.0, "h", 2.0), ShotFit(2.0, "o", 3.0)], None) == [None, None]
    assert join_gap(None, ShotFit(1.0, "h", 2.0), None) is None


def test_shots_carry_the_wider_range():
    """ショットの一覧の範囲は、条件の正しい合成ラリーの初速をほぼ全部含む（前の当てはめだけの幅では 3 割ほど）。"""
    cfg = load_config()
    r = synthetic_benchmark(2, 60.0, 3, hits="audio", backend="batch", keep_shots=True, cfg=cfg)["rows"]
    assert r["shot"].map(lambda s: s.speed_ci_low_kmh is None).all()       # 範囲を頼まない当てはめには付けない
    from smash_speed import shot_fit
    from smash_speed.physics import FitOptions
    from smash_speed.synth_rally import make_rally, observe_rally, rally_camera

    phys, cam = PhysicsParams.from_config(cfg), rally_camera(cfg)
    rally = make_rally(np.random.default_rng(5), phys, n_shots=6)
    det = observe_rally(rally, cam, 60.0, phys, np.random.default_rng(6))
    s = rally.segments
    fits = shot_fit.fit_shots(det, [x.t_hit for x in s], cam, phys, [x.side for x in s], FitOptions.from_config(cfg), backend="batch")
    shots = shot_fit.shot_fits_to_shots(fits, phys)
    got = [(a.speed_ci_low_kmh <= b.speed0 * 3.6 <= a.speed_ci_high_kmh, 0 < a.confidence < 1) for a, b in zip(shots, s)]
    assert len(got) == 6 and sum(x for x, _ in got) >= 5 and all(y for _, y in got)
    before = join_gap(fits[1], fits[2], phys)
    c = shots[2].confidence
    fits[1].fit.v0 = fits[1].fit.v0 * 0.6           # 前のショットの軌道が、この打点に届かなくなる
    assert join_gap(fits[1], fits[2], phys) > before + 0.3 and shot_fit.shot_fits_to_shots(fits, phys)[2].confidence < c


def test_smash_range_covers_realistic_errors_and_keeps_the_speed():
    """1 本のスマッシュ：落ちる速さと音のずれがあると当てはめだけの範囲は外れ、足した範囲は正解を含む。"""
    import dataclasses

    from smash_speed import synth
    from smash_speed.physics import FitOptions, Observations, fit_trajectory
    from smash_speed.speed_range import widen_ci

    cfg = load_config()
    phys, cam = PhysicsParams.from_config(cfg), synth.default_camera(cfg)
    real = dataclasses.replace(phys, terminal_velocity=6.3)
    rng = np.random.default_rng(2)
    shot = synth.make_shot(80.0, cfg, real, elevation_deg=-12.0)
    d = synth.observe(shot, cam, 60.0, real, rng, noise_px=0.5, dropout=0.0)
    d = d[d.visible == 1]
    obs = Observations(cam, d.timestamp.to_numpy(), d[["x_px", "y_px"]].to_numpy())
    fit = fit_trajectory(obs, shot.t_impact - 0.005, "plane", shot.plane, phys, FitOptions(refine_plane=True, t_ref_sigma=0.002))
    v = fit.speed0
    narrow = widen_ci(fit, obs, phys)
    lo, hi = fit.speed0_ci
    assert fit.speed0 == v and lo < narrow[0] < v < narrow[1] < hi
    assert not narrow[0] <= 80.0 <= narrow[1] and lo <= 80.0 <= hi
    fit.speed0_ci = None
    assert widen_ci(fit, obs, phys) is None and fit.speed0_ci is None        # 範囲が出ない当てはめには付けない


def test_low_confidence_speeds_do_not_become_the_maximum():
    from smash_speed.rally_stats import type_table
    from smash_speed.shots import Shot
    from smash_speed.speed_range import reliable

    def shot(v, c):
        return Shot(t_hit_s=0.0, side="h", shot_type="smash", speed_kmh=v, confidence=c)

    good = [shot(250.0, 0.6), shot(270.0, None)]
    r = type_table([*good, shot(480.0, 0.2), shot(None, 0.9)])["smash"]
    assert (r["n"], r["n_speed"], r["n_low_confidence"], r["mean_kmh"], r["max_kmh"]) == (4, 3, 1, 260.0, 270.0)
    assert reliable([shot(480.0, 0.2)])[0].speed_kmh == 480.0        # どれも低いときは、ある分で出す
    assert reliable([]) == []


def test_hits_where_nobody_can_reach_are_not_trusted():
    """床の下・コートのはるか外の打点は、当てはめの失敗。初速は残し、範囲を出さず、確かさを低くする。"""
    from smash_speed import synth
    from smash_speed.physics import FitOptions, Observations, fit_trajectory
    from smash_speed.shot_fit import ShotFit
    from smash_speed.speed_range import IMPOSSIBLE_CONFIDENCE, possible_hit

    assert possible_hit([-6.0, 2.5, 2.8]) and possible_hit([-8.0, 3.5, 0.2])
    assert not any(map(possible_hit, ([5.8, -6.4, 1.0], [10.2, -2.0, 1.0], [1.8, 2.4, -0.5], [0.0, 0.0, 4.5], [np.nan, 0.0, 1.0])))
    cfg = load_config()
    phys, cam = PhysicsParams.from_config(cfg), synth.default_camera(cfg)
    shot = synth.make_shot(70.0, cfg, phys)
    d = synth.observe(shot, cam, 60.0, phys, np.random.default_rng(1), noise_px=0.5, dropout=0.0)
    d = d[d.visible == 1]
    obs = Observations(cam, d.timestamp.to_numpy(), d[["x_px", "y_px"]].to_numpy())
    fit = fit_trajectory(obs, shot.t_impact, "plane", shot.plane, phys, FitOptions())
    fit.ci_method = "hessian"
    sf = ShotFit(shot.t_impact, "h", 9.0, fit=fit, obs=obs)
    assert shot_ranges([sf], phys)[0][0] < fit.speed0
    fit.p0 = fit.p0 - np.array([0.0, 0.0, 4.0])
    lo, hi, conf = shot_ranges([sf], phys)[0]
    assert lo is None and hi is None and conf <= IMPOSSIBLE_CONFIDENCE


def test_fits_without_a_range_and_shots_after_the_net():
    """範囲の出ない当てはめは確かさを低くする（空のままだと最高に使われる）。ネットで終わったショットは、つなぎ目に使わない。"""
    from smash_speed import shot_fit
    from smash_speed.physics import FitOptions
    from smash_speed.speed_range import MIN_CONFIDENCE, is_reliable
    from smash_speed.synth_rally import make_rally, observe_rally, rally_camera

    cfg = load_config()
    phys, cam = PhysicsParams.from_config(cfg), rally_camera(cfg)
    s = make_rally(np.random.default_rng(5), phys, n_shots=3)
    det, s = observe_rally(s, cam, 60.0, phys, np.random.default_rng(6)), s.segments
    fits = shot_fit.fit_shots(det, [x.t_hit for x in s], cam, phys, [x.side for x in s], FitOptions.from_config(cfg), backend="batch")
    assert join_gap(fits[0], fits[1], phys) is not None
    alone = shot_ranges(fits[1:], phys)[0]
    fits[0].t_cut = fits[0].t_end
    assert join_gap(fits[0], fits[1], phys) is None and shot_ranges(fits, phys)[1] == alone
    assert alone[2] > MIN_CONFIDENCE
    f = fits[1].fit
    f.speed0_ci, f.ci_method = None, "jacobian(unreliable)"
    lo, hi, c = shot_ranges(fits, phys)[1]
    assert lo is None and hi is None and c < MIN_CONFIDENCE
    fits[1].obs = None                              # 誤差を見積もれないときも、確かさは空にしない
    assert shot_ranges(fits, phys)[1] == (None, None, 0.0)
    assert not is_reliable(shot_fit.shot_fits_to_shots(fits, phys)[1])


def test_net_scene_of_the_coverage_tool_is_continuous():
    """範囲を測る合成（agent/checks/speed_range_coverage.py）：次の打点は前の球が届いた所にあり、ネットの球は 1 本だけ。"""
    import importlib.util
    from pathlib import Path

    from smash_speed.config import load_config
    from smash_speed.physics import PhysicsParams
    from smash_speed.synth_rally import named_rally_camera

    path = Path(__file__).resolve().parents[1] / "agent" / "checks" / "speed_range_coverage.py"
    spec = importlib.util.spec_from_file_location("speed_range_coverage", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    cfg = load_config()
    phys, cam = PhysicsParams.from_config(cfg), named_rally_camera("side", cfg)
    for seed in range(4):
        det, hits = tool.net_scene(np.random.default_rng(seed), phys, cam)
        assert sum(h["net"] for h in hits) <= 1 and len(hits) >= 2
        assert det.timestamp.is_monotonic_increasing
        for a, b in zip(hits[:-1], hits[1:]):
            assert a["side"] != b["side"]
            if not a["net"]:
                # 次の打点は、打った人の側の、前の球がそのとき届く高さにある
                assert (b["p0"][0] < 0) == (b["side"] == "h") and 0.4 < b["p0"][2] < 4.0


def test_more_frames_do_not_shrink_the_free_sigma_forever():
    """奥行きの分の誤差は、1 秒 90 コマより細かく撮っても小さくならない（隣り合うコマの誤差は同じ向き）。それより粗ければ今までどおり。"""
    from types import SimpleNamespace

    from smash_speed import speed_range
    from smash_speed.config import load_config
    from smash_speed.physics import PhysicsParams, simulate
    from smash_speed.synth_rally import named_rally_camera

    cfg = load_config()
    phys, cam = PhysicsParams.from_config(cfg), named_rally_camera("corner", cfg)
    p0, v0 = np.array([-5.0, 0.5, 2.4]), np.array([35.0, 1.0, 3.0])

    def sigma(fps: float) -> float:
        t = np.arange(1, int(0.6 * fps) + 1) / fps
        obs = SimpleNamespace(t=t, uv=cam.project(simulate(p0, v0, 0.0, t, phys)[0]), camera=cam)
        fit = SimpleNamespace(p0=p0, v0=v0, t_ref=0.0, speed0=float(np.linalg.norm(v0)), rms_px=1.5, phys=lambda base: base)
        return speed_range.free_sigma(fit, obs, phys)

    assert sigma(240) == pytest.approx(sigma(120), rel=0.05)
    assert sigma(240) > 0.75 * sigma(60)       # 上限がなければ 0.54
    old, speed_range.FREE_MAX_FPS = speed_range.FREE_MAX_FPS, 1e9
    try:
        no_cap = {fps: sigma(fps) for fps in (30, 60, 240)}
    finally:
        speed_range.FREE_MAX_FPS = old
    assert sigma(30) == no_cap[30] and sigma(60) == no_cap[60]
    assert sigma(240) > 1.2 * no_cap[240]


def test_type_summary_counts_reliable_speeds():
    """確かな初速が 1 本もない種類が、画面で分かるように本数を付ける。"""
    from smash_speed.shot_list import summarize
    from smash_speed.shots import Shot

    shots = [Shot(t_hit_s=float(i), side="h", shot_type=t, speed_kmh=v, confidence=c)
             for i, (t, v, c) in enumerate((("net", 488.0, 0.1), ("smash", 300.0, 0.6), ("smash", 471.0, 0.05), ("lob", None, None)))]
    r = summarize(shots)
    assert (r["net"]["n_reliable"], r["net"]["max_kmh"]) == (0, 488.0)
    assert (r["smash"]["n_reliable"], r["smash"]["max_kmh"]) == (1, 300.0)
    assert (r["lob"]["n_reliable"], r["lob"]["max_kmh"]) == (0, None)


def test_only_unsure_speeds_are_marked_or_left_out():
    """確かさの低い初速しかないとき、レポートには「？」を付け、日ごとの記録の平均・最高には入れない。"""
    from smash_speed.history import Session, day_row
    from smash_speed.overlay import pick_fastest
    from smash_speed.rally_report import build_report
    from smash_speed.shots import Shot

    low = [Shot(t_hit_s=float(i), side="h", shot_type="smash", speed_kmh=200.0 + 20 * i, confidence=0.1) for i in range(8)]
    good = Shot(t_hit_s=9.0, side="h", shot_type="smash", speed_kmh=250.0, confidence=0.6)
    row = {}
    for name, shots in (("low", low), ("good", [*low, good])):
        row[name] = day_row("2026-12-01", [Session(path=None, date="2026-12-01", date_source="", video="a", shots=shots, rallies=[])])
    assert row["low"]["smash_n"] == 8 and row["low"]["smash_max_kmh"] is None and row["low"]["max_kmh"] is None
    assert row["good"]["smash_mean_kmh"] == row["good"]["smash_max_kmh"] == row["good"]["max_kmh"] == 250
    tile = '<div class="v">{} km/h{}</div>'
    assert tile.format(340, "？") in build_report(low, []) and tile.format(250, "") in build_report([*low, good], [])
    assert pick_fastest(low)[0].title.endswith("km/h？") and pick_fastest([good])[0].title.endswith("km/h")
def test_net_scene_of_the_coverage_tool_is_continuous():
    """範囲を測る合成（agent/checks/speed_range_coverage.py）：次の打点は前の球が届いた所にあり、ネットの球は 1 本だけ。"""
    import importlib.util
    from pathlib import Path

    from smash_speed.config import load_config
    from smash_speed.physics import PhysicsParams
    from smash_speed.synth_rally import named_rally_camera

    path = Path(__file__).resolve().parents[1] / "agent" / "checks" / "speed_range_coverage.py"
    spec = importlib.util.spec_from_file_location("speed_range_coverage", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    cfg = load_config()
    phys, cam = PhysicsParams.from_config(cfg), named_rally_camera("side", cfg)
    for seed in range(4):
        det, hits = tool.net_scene(np.random.default_rng(seed), phys, cam)
        assert sum(h["net"] for h in hits) <= 1 and len(hits) >= 2
        assert det.timestamp.is_monotonic_increasing
        for a, b in zip(hits[:-1], hits[1:]):
            assert a["side"] != b["side"]
            if not a["net"]:
                # 次の打点は、打った人の側の、前の球がそのとき届く高さにある
                assert (b["p0"][0] < 0) == (b["side"] == "h") and 0.4 < b["p0"][2] < 4.0


def test_more_frames_do_not_shrink_the_free_sigma_forever():
    """奥行きの分の誤差は、1 秒 90 コマより細かく撮っても小さくならない（隣り合うコマの誤差は同じ向き）。それより粗ければ今までどおり。"""
    from types import SimpleNamespace

    from smash_speed import speed_range
    from smash_speed.config import load_config
    from smash_speed.physics import PhysicsParams, simulate
    from smash_speed.synth_rally import named_rally_camera

    cfg = load_config()
    phys, cam = PhysicsParams.from_config(cfg), named_rally_camera("corner", cfg)
    p0, v0 = np.array([-5.0, 0.5, 2.4]), np.array([35.0, 1.0, 3.0])

    def sigma(fps: float) -> float:
        t = np.arange(1, int(0.6 * fps) + 1) / fps
        obs = SimpleNamespace(t=t, uv=cam.project(simulate(p0, v0, 0.0, t, phys)[0]), camera=cam)
        fit = SimpleNamespace(p0=p0, v0=v0, t_ref=0.0, speed0=float(np.linalg.norm(v0)), rms_px=1.5, phys=lambda base: base)
        return speed_range.free_sigma(fit, obs, phys)

    assert sigma(240) == pytest.approx(sigma(120), rel=0.05)
    assert sigma(240) > 0.75 * sigma(60)       # 上限がなければ 0.54
    old, speed_range.FREE_MAX_FPS = speed_range.FREE_MAX_FPS, 1e9
    try:
        no_cap = {fps: sigma(fps) for fps in (30, 60, 240)}
    finally:
        speed_range.FREE_MAX_FPS = old
    assert sigma(30) == no_cap[30] and sigma(60) == no_cap[60]
    assert sigma(240) > 1.2 * no_cap[240]
