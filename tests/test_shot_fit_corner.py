"""角・低いカメラでの短いショットの当てはめ（shot_fit.py の plausible_start・hit_point_options・choose_hit_points）のテスト。"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from smash_speed.config import load_config
from smash_speed.physics import MPS_TO_KMH, FitOptions, PhysicsParams, simulate_until_ground
from smash_speed.shot_fit import (LINK_MAX_DEPTH_M, ShotFit, choose_hit_points, hit_point_options, initial_fit, joint_hit_points,
                                  plausible_start, split_observations)
from smash_speed.synth_rally import (RALLY_CAMERAS, SyntheticRally, _segment, corner_rally_camera,
                                     named_rally_camera, observe_rally)

PHYS = PhysicsParams()


def test_named_rally_cameras_see_the_court():
    """名前で選べる合成のカメラは、どれも奥のコートの角とネットの上を画面の中に写す（低いカメラは手前の角が切れる）。"""
    cfg = load_config()
    pts = np.array([[-6.7, 3.05, 0.0], [6.7, 3.05, 0.0], [0.0, 0.0, 1.55], [0.0, 3.05, 1.55]])
    for name in RALLY_CAMERAS:
        cam = named_rally_camera(name, cfg)
        uv = cam.project(pts)
        assert ((uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)).all(), name
    with pytest.raises(ValueError):
        named_rally_camera("top", cfg)


def test_plausible_start():
    """打点が自分の側にあり、相手側へ向かう打ち出しだけを、ありえるとする。"""
    v = np.array([10.0, 2.0, 3.0])
    assert plausible_start(np.array([-3.0, 0.5, 1.0]), v, "h")
    assert not plausible_start(np.array([-3.0, 0.5, 1.0]), -v, "h")          # 自分の側へ飛ぶ
    assert not plausible_start(np.array([2.5, 0.5, 1.0]), v, "h")            # 相手の側から打つ
    assert plausible_start(np.array([0.5, 0.5, 1.0]), v, "h")                # ネットの少し向こう（はみ出し）
    assert not plausible_start(np.array([-3.0, 0.5, 1.0]), np.array([0.5, 9.0, 3.0]), "h")  # ほぼ横へ飛ぶ
    assert plausible_start(np.array([3.0, 0.5, 1.0]), np.array([-10.0, 1.0, 3.0]), "o")
    assert plausible_start(np.array([3.0, 0.5, 1.0]), v, "")                 # 打った側が分からない
    assert not plausible_start(np.array([12.0, 0.5, 1.0]), v, "")            # コートから遠い
    assert not plausible_start(np.array([np.nan, 0.5, 1.0]), v, "h")


def _corner_serve():
    """角のカメラで、ネットの反対側から逆向きに飛ぶ軌道と見分けにくい、斜めのショートサーブ（30 fps）。"""
    seg = _segment("serve_short", np.array([2.29, 2.11, 0.97]), np.array([-9.9, -8.0, 4.8]), 0.0, PHYS)
    cam = corner_rally_camera()
    det = observe_rally(SyntheticRally([seg]), cam, 30.0, PHYS, np.random.default_rng(1), dropout=0.1)
    return seg, cam, det


def test_initial_fit_rejects_a_flight_from_the_wrong_side():
    """いちばん合う格子から大きく動かすと、打ったのと反対の側から逆向きに飛ぶ軌道になるサーブでも、
    打った側から見てありえる軌道を返す。"""
    seg, cam, det = _corner_serve()
    obs = split_observations(det, cam, [seg.t_hit])[0]
    f = initial_fit(obs, seg.t_hit, seg.side, PHYS, FitOptions())
    assert f is not None
    assert plausible_start(f.p0, f.v0, seg.side)
    assert f.p0[0] > 0.5                                       # 打った側（o は x > 0）
    assert abs(f.speed0 / seg.speed0 - 1) < 0.6                # 正しい側の軌道（逆向きの軌道は 14 km/h ほど）


def _fake_fit(p0, v0, rms, n, dpsi=0.0, dn=0.0):
    return SimpleNamespace(p0=np.asarray(p0, float), v0=np.asarray(v0, float), rms_px=rms, n_obs=n, mode="plane",
                           theta=np.array([0.0, 0.0, 0.0, 0.0, dpsi, dn]))


def test_choose_hit_points_uses_both_shots():
    """打点の候補が 2 つあるときは、前のショットの終わりと次のショットの始まりの両方のずれで選ぶ。

    次のショットだけなら候補 1 がわずかに合うが、前のショットは候補 1 を終わりにすると平面を大きく回すので、
    候補 0 にする。前のショットの罰がなければ候補 1。
    """
    fits = [ShotFit(0.0, "h", 1.0), ShotFit(1.0, "o", 1.3)]
    pts = [[np.array([-3.0, 0.0, 1.0])], [np.array([4.0, 0.0, 2.5]), np.array([2.0, -2.5, 2.8])],
           [np.array([-2.0, 0.0, 0.0])]]
    v_h, v_o = [10.0, 0.0, 3.0], [-30.0, 0.0, -5.0]
    res = {(0, 0, 0): _fake_fit(pts[0][0], v_h, 1.4, 40),
           (0, 0, 1): _fake_fit(pts[0][0], v_h, 1.4, 40, dpsi=0.7),
           (1, 0, 0): _fake_fit(pts[1][0], v_o, 1.71, 11),
           (1, 1, 0): _fake_fit(pts[1][1], v_o, 1.69, 11)}
    opts = FitOptions(refine_plane=True)
    assert choose_hit_points(fits, pts, res, opts) == [0, 0, 0]
    res[(0, 0, 1)] = _fake_fit(pts[0][0], v_h, 1.4, 40)
    assert choose_hit_points(fits, pts, res, opts) == [0, 1, 0]
    # 打った側から見てありえない当てはめの候補は選ばない
    res[(1, 1, 0)] = _fake_fit(pts[1][1], [30.0, 0.0, -5.0], 1.0, 11)
    assert choose_hit_points(fits, pts, res, opts) == [0, 0, 0]


def test_hit_point_options_drop_points_on_the_wrong_side():
    """打点の候補は、打った側から見てありえない所（相手側）を外し、離れた 2 つは両方残す。"""
    def fake(p0, t_end):
        sf = ShotFit(0.0, "o", t_end)
        # x の負の向きへ飛ぶ軌道（打点 p0、終わりは t_end の位置）
        sf.fit = SimpleNamespace(p0=np.asarray(p0, float), v0=np.array([-5.0, 0.0, 3.0]), t_ref=0.0,
                                 phys=lambda phys: phys)
        return sf

    a, b = fake([3.0, 0.0, 1.5], 0.6), fake([-1.0, 0.0, 1.5], 1.2)
    b.t_hit, b.side, b.fit.t_ref = 0.6, "h", 0.6
    opts = hit_point_options([a, b], PHYS)
    assert len(opts) == 3 and len(opts[0]) == 1
    # 打点 1 の候補：a の終わり（x ≈ 0、h の側として ありえる）と b の始まり（x = −1）。近いので平均の 1 つ
    assert len(opts[1]) == 1 and opts[1][0][0] < 0.5
    assert joint_hit_points([a, b], PHYS)[1] is not None
    # b の始まりを相手側（x = 3）に置くと、その候補は外れて a の終わりだけになる
    b.fit.p0 = np.array([3.0, 0.0, 1.5])
    opts = hit_point_options([a, b], PHYS)
    assert len(opts[1]) == 1 and opts[1][0][0] < 1.0


def test_serve_hit_point_moves_along_the_plane_by_uncertainty():
    """サーブの打点は、当てはめの不確かさが大きいほど深さの目安に寄り、飛行平面の上を動く。"""
    from smash_speed.geometry import FlightPlane
    from smash_speed.shot_fit import serve_hit_point

    d = np.array([-np.cos(0.3), -np.sin(0.3), 0.0])
    plane = FlightPlane(np.array([3.6, 0.0, 0.0]), d)

    def fit(var):
        cov = np.zeros((6, 6))
        cov[0, 0] = var
        return SimpleNamespace(plane=plane, mode="plane", cov_theta=cov)

    a = np.array([3.6, 0.0, 0.9])
    far = serve_hit_point(a, fit(100.0), "o", (2.5, 0.5))      # 奥行きが決まらない（角のカメラ）→ 目安まで
    assert abs(far[0] - 2.5) < 0.05 and far[2] == a[2]
    assert abs(np.cross(far - a, d)[2]) < 1e-9                 # 平面に沿って動く
    near = serve_hit_point(a, fit(1e-4), "o", (2.5, 0.5))      # よく決まっている（横のカメラ）→ ほぼ動かない
    assert np.linalg.norm(near - a) < 0.01
    half = serve_hit_point(a, fit((0.5 / np.cos(0.3)) ** 2), "o", (2.5, 0.5))
    assert abs(half[0] - 3.05) < 0.01                          # 同じ不確かさなら真ん中
    assert np.array_equal(serve_hit_point(a, fit(100.0), "", (2.5, 0.5)), a)


def test_partial_serve_reaches_the_next_hit_point():
    """角のカメラで、打った直後に見えなくなるショートサーブ（飛行の 4 分の 1 だけ見える）は、短い軌道だけでは打点の奥行きが
    決まらず、ほとんど真上に上がる遅い解（12 km/h）になる。次の打点（よく見えるロブの始まり）を飛行の終わりの目安にすると、
    相手の側へ届く速さになる（ROADMAP S47）。"""
    from smash_speed.config import load_config
    from smash_speed.shot_fit import fit_shots
    from smash_speed.synth_rally import make_rally

    cfg = load_config()
    cam = named_rally_camera("corner", cfg)
    rally = make_rally(np.random.default_rng(2), PHYS, n_shots=10)
    serve, lob = rally.segments[:2]
    det = observe_rally(rally, cam, 120.0, PHYS, np.random.default_rng(0))
    hide = (det.shot_index == 0) & (det.timestamp > 0.2)
    det.loc[hide, ["x_px", "y_px"]] = np.nan
    det.loc[hide, "visible"] = 0
    det = det[det.timestamp < lob.t_hit + 0.8]
    got = {}
    for sigma in (None, 0.5):
        fits = fit_shots(det, [serve.t_hit, lob.t_hit], cam, PHYS, [serve.side, lob.side], FitOptions.from_config(cfg),
                         link_end_sigma_m=sigma, workers=4)
        got[sigma] = fits[0]
    true_kmh = serve.speed0 * MPS_TO_KMH
    assert got[None].speed_kmh < 0.5 * true_kmh                     # つながなければ遅い解
    assert abs(got[0.5].speed_kmh / true_kmh - 1) < 0.4             # つなぐと 41.6 → 54.7 km/h（ノイズ 1.5 px で奥行きはまだあいまい）
    assert got[0.5].fit.p0[0] < 0                                   # 打った側（h は x < 0）から
    assert abs(got[0.5].fit.p0[0] - serve.p0[0]) < abs(got[None].fit.p0[0] - serve.p0[0])


def test_a_partial_flight_is_not_linked_to_a_start_behind_the_court():
    """次のショットの始まりがコートの後ろの線の外なら、見えている区間が短くてもつながない。奥行きがずれた当てはめで、前の飛行の
    終わりという歯止めを外さない（実動画で 334 → 589 km/h になっていた）。コートの中から始まるスマッシュへはつなぎ、正解に近づく。"""
    from smash_speed.config import load_config
    from smash_speed.shot_fit import fit_shots

    cfg = load_config()
    cam = named_rally_camera("corner", cfg)
    got = {}
    for vx, vz, seed in ((-16.0, 14.0, 0), (-34.0, 20.0, 1)):
        lift = _segment("lob", np.array([2.0, 0.5, 0.8]), np.array([vx, 0.5, vz]), 0.0, PHYS)
        tr = simulate_until_ground(lift.p0, lift.v0, 0.0, PHYS, t_max=8.0, n_dense=2000)
        k = int(np.flatnonzero((tr["vel"][:, 2] < 0) & (tr["pos"][:, 2] < 2.6))[0])
        smash = _segment("smash", tr["pos"][k], np.array([68.0, -4.0, -9.0]), float(tr["t"][k]), PHYS)
        det = observe_rally(SyntheticRally([lift, smash]), cam, 30.0, PHYS, np.random.default_rng(seed))
        hide = (det.shot_index == 0) & (det.timestamp > 0.5)
        det.loc[hide, ["x_px", "y_px"]] = np.nan
        det.loc[hide, "visible"] = 0
        got[vx] = [np.array([smash.p0[0], lift.speed0 * MPS_TO_KMH, smash.speed0 * MPS_TO_KMH])]
        for sigma in (None, 0.5):
            fits = fit_shots(det, [lift.t_hit, smash.t_hit], cam, PHYS, [lift.side, smash.side],
                             FitOptions.from_config(cfg), link_end_sigma_m=sigma, workers=4)
            got[vx].append(np.array([fits[1].fit.p0[0], fits[0].speed_kmh, fits[1].speed_kmh]))
    true, off, on = got[-16.0]
    assert (abs(on - true) < abs(off - true))[1:].all()     # 初速 57・276 → 73・253 km/h（正解 77・247）
    true, off, on = got[-34.0]
    assert true[0] < -LINK_MAX_DEPTH_M and off[0] < -LINK_MAX_DEPTH_M
    assert on == pytest.approx(off)


def test_a_flight_that_lands_is_not_linked_to_the_next_rally():
    """ラリーの最後のネット（自分の側に落ちる）の次が、つぎのラリーのサーブのとき、見えている区間が短くても
    サーブの打点へはつながない（つなぐと、落ちた所がネットの向こうへ引かれて終わり方が「イン」になっていた。check_rallies）。"""
    from smash_speed.config import load_config
    from smash_speed.shot_fit import fit_shots
    from smash_speed.synth_rally import make_rally

    cfg = load_config()
    cam = named_rally_camera("corner", cfg)
    net = _segment("net", np.array([-1.5, 0.3, 0.9]), np.array([1.5, 0.2, 3.5]), 0.0, PHYS)   # x −0.42 m に落ちる
    first = make_rally(np.random.default_rng(2), PHYS, n_shots=2).segments[0]
    serve = _segment("serve_short", first.p0, first.v0, 2.0, PHYS)
    det = pd.concat([observe_rally(SyntheticRally([net]), cam, 120.0, PHYS, np.random.default_rng(0)),
                     observe_rally(SyntheticRally([serve]), cam, 120.0, PHYS, np.random.default_rng(1))])
    got = []
    for sigma in (None, 0.5):
        fits = fit_shots(det, [net.t_hit, serve.t_hit], cam, PHYS, [net.side, serve.side], FitOptions.from_config(cfg),
                         link_end_sigma_m=sigma, workers=4)
        got.append(fits[0].speed_kmh)
    assert got[1] == pytest.approx(got[0])


def test_receiver_feet_end_prior_on_the_corner_camera():
    """角のカメラで、次の打つ人の足元を飛行の終わりの目安にすると、短いショットの初速の誤差が下がる（ROADMAP v2 の J2）。"""
    from smash_speed.config import load_config
    from smash_speed.shot_fit import synthetic_benchmark
    from smash_speed.synth_rally import named_rally_camera

    cfg = load_config()
    cam = named_rally_camera("corner", cfg)
    short = ("drive", "drop", "net", "serve")
    errs = {}
    for sigma in (None, 1.0):
        r = synthetic_benchmark(2, 30.0, 0, "audio", camera=cam, cfg=cfg, feet_noise_m=0.3, receiver_sigma_m=sigma,
                                workers=4)
        df = r["rows"]
        errs[sigma] = float(df[df.shot_type.isin(short)].err_pct.dropna().abs().mean())
    assert errs[1.0] < errs[None]
