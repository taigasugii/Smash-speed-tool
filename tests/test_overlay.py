"""重ねた動画と見どころの書き出し（``smash_speed.overlay``）のテスト。合成のラリー動画を使う。"""

import json
import shutil

import cv2
import numpy as np
import pytest

from smash_speed.cli import main as cli_main
from smash_speed.config import load_config
from smash_speed.overlay import (DrawOptions, HighlightOptions, OverlayData, OverlayOptions, TextStamp, pick_fastest,
                                 pick_longest_rallies, render_overlay, shot_label, write_highlights)
from smash_speed.physics import PhysicsParams
from smash_speed.shot_list import DETECTIONS_FILE, SHOT_LIST_FILE
from smash_speed.shots import SHOTS_FILE, Rally, Shot, read_shots, write_rallies, write_shots
from smash_speed.speed_range import MIN_CONFIDENCE
from smash_speed.synth_rally import make_rally, rally_camera, render_rally_video

CFG = load_config()
PHYS = PhysicsParams.from_config(CFG)
CAM = rally_camera(CFG).scaled(0.5)     # 960x540（テストを速くする）
FPS = 30.0
HAS_FFMPEG = shutil.which("ffmpeg") is not None or bool(
    list((__import__("pathlib").Path(__import__("os").environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet"
          / "Packages").glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe")))


@pytest.fixture(scope="module")
def shots_dir(tmp_path_factory):
    """合成のラリー動画と、その正解で作ったショットの一覧の出力先（解析は動かさない）。"""
    d = tmp_path_factory.mktemp("overlay")
    rally = make_rally(np.random.default_rng(6), PHYS, n_shots=5)
    truth = render_rally_video(rally, CAM, CFG, PHYS, d / "rally.mp4", fps=FPS, pre_s=0.3)
    (d / "calibration.json").write_text(json.dumps({"camera": CAM.to_dict()}), encoding="utf-8")
    out = d / "list"
    out.mkdir()
    shots = rally.to_shots(0.3 - rally.t_start, phys=PHYS)
    write_shots(out / "shots.csv", shots)
    write_rallies(out / "rallies.csv", [Rally(1, shots[0].t_hit_s, shots[-1].t_land_s, len(shots))])
    truth.to_csv(out / DETECTIONS_FILE, index=False)
    (out / SHOT_LIST_FILE).write_text(json.dumps({"video": str(d / "rally.mp4"), "calib": str(d / "calibration.json"),
                                                  "capture_fps": None}), encoding="utf-8")
    return out, shots, truth


def _frames(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


def _yellow(img):
    """軌跡の色（黄色）に近い画素の数。"""
    b, g, r = (img[..., k].astype(int) for k in range(3))
    return int(((b < 90) & (g > 180) & (r > 180)).sum())


@pytest.mark.parametrize("ffmpeg", [True, False])
def test_overlay_draws_trail_trajectory_and_label(shots_dir, tmp_path, ffmpeg):
    if ffmpeg and not HAS_FFMPEG:
        pytest.skip("ffmpeg がない")
    d, shots, truth = shots_dir
    out = render_overlay(OverlayOptions(d, tmp_path / "o.mp4"), CFG, progress=lambda m: None, use_ffmpeg=ffmpeg)
    plain = render_overlay(OverlayOptions(d, tmp_path / "plain.mp4", draw=DrawOptions(False, 0.4, False, False)), CFG,
                           progress=lambda m: None, use_ffmpeg=ffmpeg)
    fo, fp = _frames(out), _frames(plain)
    assert len(fo) == len(fp) == len(truth)
    assert fo[0].shape[:2] == (CAM.height, CAM.width)
    # 何も描かなければ元の画像と同じ（書き方による違いだけ）。描くと軌跡の色の画素が増える
    k = int(truth.index[truth.visible > 0][10])
    assert _yellow(fp[k]) == 0 and _yellow(fo[k]) > 20
    # 打った直後は、打点の近くに文字の箱（半透明の黒）が出る
    data = OverlayData(d, cfg=CFG)
    sd = data.draws[2]
    assert sd.anchor is not None and len(sd.uv) > 5
    kh = int(np.searchsorted(truth.timestamp, sd.shot.t_hit_s)) + 3
    x, y = sd.anchor
    box_o = fo[kh][max(0, y - 80):y, max(0, x - 60):x + 60].astype(int)
    box_p = fp[kh][max(0, y - 80):y, max(0, x - 60):x + 60].astype(int)
    assert box_o.mean() < box_p.mean() - 20
    # 2 秒以上たつと文字は消える（文字の箱の暗さがなくなる）
    k_late = int(np.searchsorted(truth.timestamp, shots[-1].t_land_s or shots[-1].t_hit_s)) - 1
    assert abs(fo[k_late].astype(int).mean() - fp[k_late].astype(int).mean()) < 8


def test_overlay_time_range_and_height(shots_dir, tmp_path):
    d, shots, truth = shots_dir
    msgs = []
    t0, t1 = float(shots[1].t_hit_s), float(shots[1].t_hit_s) + 1.0
    out = render_overlay(OverlayOptions(d, tmp_path / "part.mp4", start_s=t0, end_s=t1, height=270), CFG,
                         progress=msgs.append, use_ffmpeg=HAS_FFMPEG)
    f = _frames(out)
    assert abs(len(f) - FPS * (t1 - t0)) <= 2
    assert f[0].shape[:2] == (270, 480)
    assert any("完了" in m for m in msgs) and any("%" in m for m in msgs)


def test_shot_label_and_pickers():
    s = [Shot(1.0, "h", "smash", 300.0, rally_id=1), Shot(2.0, "o", "clear", 200.0, rally_id=1),
         Shot(5.0, "h", "smash", 350.4, rally_id=2), Shot(6.0, "o", "drive", None, rally_id=2),
         Shot(7.0, "h", "smash", 280.0, rally_id=2)]
    assert shot_label(s[2]) == "スマッシュ 350 km/h" and shot_label(s[3]) == "ドライブ"
    hl = pick_fastest(s, 2)
    assert [h.t_hit_s for h in hl] == [5.0, 1.0] and hl[0].rank == 1 and "350" in hl[0].title
    assert hl[0].start_s == pytest.approx(4.0) and hl[0].end_s == pytest.approx(7.0)
    assert [h.shot_type for h in pick_fastest(s, 5, None)] == ["smash", "smash", "smash", "clear"]
    ra = [Rally(1, 1.0, 3.0, 2), Rally(2, 5.0, 8.0, 3)]
    lr = pick_longest_rallies(ra, s, 2)
    assert [h.rally_id for h in lr] == [2, 1] and lr[0].n_shots == 3
    assert lr[0].start_s == pytest.approx(4.0) and lr[0].end_s == pytest.approx(9.5)


def test_unsure_speeds_are_marked_in_the_overlay_and_the_highlights(shots_dir, tmp_path, monkeypatch):
    """確かさの低い初速には、重ねた動画でも見どころの動画でも「？」が付く。確かなもの・確かさのないもの（手で入れた値）には付かない。"""
    low, ok = MIN_CONFIDENCE - 0.01, MIN_CONFIDENCE
    assert [shot_label(Shot(1.0, "h", "smash", 332.0, confidence=c)) for c in (low, ok, None)] == [
        "スマッシュ 332 km/h？", "スマッシュ 332 km/h", "スマッシュ 332 km/h"]
    assert shot_label(Shot(1.0, "h", "smash", None, confidence=low)) == "スマッシュ"

    d = tmp_path / "list"
    shutil.copytree(shots_dir[0], d)
    shots = read_shots(d / SHOTS_FILE)
    for i, s in enumerate(shots):
        s.confidence = 0.9 if i == 0 else low
    write_shots(d / SHOTS_FILE, shots)
    drawn: set[str] = set()
    paste = TextStamp.paste
    monkeypatch.setattr(TextStamp, "paste", lambda self, f, text, *a, **k: (drawn.add(text), paste(self, f, text, *a, **k))[1])
    want = {shot_label(s) for s in shots}
    assert sum(w.endswith("？") for w in want) == len(want) - 1
    render_overlay(OverlayOptions(d, tmp_path / "o.mp4", height=270), CFG, progress=lambda m: None, use_ffmpeg=HAS_FFMPEG)
    assert drawn == want
    drawn.clear()
    write_highlights(HighlightOptions(d, tmp_path / "hl", n_fastest=0, n_rallies=1, height=270), CFG,
                     progress=lambda m: None, use_ffmpeg=HAS_FFMPEG)
    assert want <= drawn


def test_highlights_write_clips_and_joined_video(shots_dir, tmp_path):
    d, shots, truth = shots_dir
    info = write_highlights(HighlightOptions(d, tmp_path / "hl", n_fastest=2, shot_type=None, n_rallies=1,
                                             after_s=1.0), CFG, progress=lambda m: None, use_ffmpeg=HAS_FFMPEG)
    assert len(info["clips"]) == 3
    speeds = [c["speed_kmh"] for c in info["clips"] if c["kind"] == "fastest"]
    assert speeds == sorted([s.speed_kmh for s in shots], reverse=True)[:2]
    n = 0
    for c in info["clips"]:
        f = _frames(tmp_path / "hl" / c["file"])
        assert abs(len(f) - FPS * (c["end_s"] - c["start_s"])) <= 2
        n += len(f)
    assert abs(len(_frames(tmp_path / "hl" / "highlights.mp4")) - n) <= 3
    saved = json.loads((tmp_path / "hl" / "highlights.json").read_text(encoding="utf-8"))
    assert saved["joined"] == "highlights.mp4" and len(saved["clips"]) == 3


def test_highlights_fall_back_to_all_types_without_smashes(shots_dir, tmp_path):
    d, shots, truth = shots_dir
    msgs = []
    info = write_highlights(HighlightOptions(d, tmp_path / "hl", n_fastest=1, shot_type="net", after_s=0.5,
                                             join=False), CFG, progress=msgs.append, use_ffmpeg=HAS_FFMPEG)
    if any(s.shot_type == "net" for s in shots):
        assert info["clips"][0]["shot_type"] == "net"
    else:
        assert any("すべてのショット" in m for m in msgs) and len(info["clips"]) == 1
    assert info["joined"] is None


def test_cli_overlay(shots_dir, tmp_path):
    d, shots, truth = shots_dir
    out = tmp_path / "cli.mp4"
    assert cli_main(["overlay", str(d), "--out", str(out), "--start", "0", "--end", "0.5", "--no-audio"]) == 0
    assert out.exists() and len(_frames(out)) > 10
    # 一覧がないフォルダは、原因を出して 2 で終わる
    assert cli_main(["overlay", str(tmp_path)]) == 2


def test_gui_starts_overlay_and_highlights(shots_dir, tmp_path, monkeypatch):
    """ショットの一覧の画面の「動画に書き出す」：裏で ``overlay`` を動かすコマンドを組み、できた動画を一覧に出す。"""
    from smash_speed.webapp import server

    d, shots, truth = shots_dir
    monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(server, "S", server.Session())
    server.S.state = {"out_root": str(tmp_path / "out")}
    started = []
    monkeypatch.setattr(server, "start_task", lambda title, cmds: started.append((title, cmds[0])) or server.Task(title, []))
    client = server.app.test_client()
    assert not client.post("/api/run/overlay", json={}).get_json()["ok"]   # 一覧がない
    server.S.state["shots_dir"] = str(d)
    assert client.post("/api/run/overlay", json={"mode": "video", "start": 1, "end": 3}).get_json()["ok"]
    assert not client.post("/api/run/overlay", json={"mode": "video", "start": 3, "end": 1}).get_json()["ok"]
    assert client.post("/api/run/overlay", json={"mode": "highlights", "top": 3, "rallies": 1, "type": "all"}).get_json()["ok"]
    (_, a), (_, b) = started
    assert a[a.index("overlay") + 1] == str(d) and a[a.index("--start") + 1] == "1.000" and a[-1] == "3.000"
    assert a[a.index("--out") + 1].endswith("overlay.mp4")
    assert "--highlights" in b and b[b.index("--top") + 1] == "3" and b[b.index("--type") + 1] == "all"
    assert b[b.index("--rallies") + 1] == "1"
    # 書き出した動画は一覧の files に出る
    (d / "overlay.mp4").write_bytes(b"x")
    try:
        files = client.get("/api/shots").get_json()["files"]
        assert files["overlay"].endswith("overlay.mp4") and "highlights" not in files
    finally:
        (d / "overlay.mp4").unlink()


# ---- 重ねた位置・時刻・音のずれ（ROADMAP v2 の M3）
def _trail_centroids(frames, i0=0):
    """軌跡だけ（いまの点だけ）を描いたコマの、黄色の点の中心（元のフレームの番号 → (x, y)）。"""
    out = {}
    for j, f in enumerate(frames):
        b, g, r = (f[..., k].astype(int) for k in range(3))
        ys, xs = np.nonzero((b < 110) & (g > 160) & (r > 160))
        if len(xs) >= 3:
            out[i0 + j] = np.array([xs.mean(), ys.mean()])
    return out


def _expected_uv(truth, data):
    """正解の点を、書き出す大きさの画像の座標に（画素の中心を合わせる）。"""
    k = np.array([data.size[0] / data.meta.width, data.size[1] / data.meta.height])
    return (truth[["x_px", "y_px"]].to_numpy(float) + 0.5) * k - 0.5


def _check_positions(cs, uv, vis):
    """点の位置のずれ（中央値・最大・平均の向き）と、いちばん合うコマのずれ。"""
    err = np.array([np.linalg.norm(c - uv[i]) for i, c in cs.items() if vis[i]])
    bias = np.mean([c - uv[i] for i, c in cs.items() if vis[i]], axis=0)
    shift = {}
    for dd in (-1, 0, 1):
        e = [np.linalg.norm(c - uv[i + dd]) for i, c in cs.items() if 0 <= i + dd < len(uv) and vis[i + dd]]
        shift[dd] = np.mean(e)
    return err, bias, min(shift, key=shift.get)


TRAIL_ONLY = DrawOptions(trail=True, trail_s=1e-4, trajectory=False, labels=False)


@pytest.mark.parametrize("height", [None, 270])
def test_overlay_trail_is_on_the_detection_of_the_same_frame(shots_dir, tmp_path, height):
    """軌跡の点は、そのコマの検出の位置から 2 px 以内（切り捨てで左上へ寄らない）で、前後のコマにずれない。縮めても同じ。"""
    d, shots, truth = shots_dir
    out = render_overlay(OverlayOptions(d, tmp_path / "t.mp4", height=height, draw=TRAIL_ONLY), CFG,
                         progress=lambda m: None, use_ffmpeg=HAS_FFMPEG)
    data = OverlayData(d, height=height, cfg=CFG)
    frames = _frames(out)
    assert len(frames) == len(truth)
    err, bias, shift = _check_positions(_trail_centroids(frames), _expected_uv(truth, data),
                                        truth.visible.to_numpy() > 0)
    assert len(err) > 50
    assert np.median(err) < 1.0 and err.max() < 2.0
    assert np.abs(bias).max() < 0.25          # 前は切り捨てで (-0.47, -0.47) px
    assert shift == 0


def test_overlay_trajectory_is_on_the_true_path(shots_dir, tmp_path):
    """当てはめた軌道の線は、正解の軌道の投影から 2 px 以内（打った瞬間のコマの細い線を列ごとに見る）。"""
    from smash_speed.synth_rally import make_rally, rally_positions

    d, shots, truth = shots_dir
    draw = DrawOptions(trail=False, trajectory=True, labels=False)
    fo = _frames(render_overlay(OverlayOptions(d, tmp_path / "a.mp4", draw=draw), CFG, progress=lambda m: None,
                                use_ffmpeg=HAS_FFMPEG))
    fp = _frames(render_overlay(OverlayOptions(d, tmp_path / "b.mp4", draw=DrawOptions(False, 0.4, False, False)),
                                CFG, progress=lambda m: None, use_ffmpeg=HAS_FFMPEG))
    data = OverlayData(d, cfg=CFG)
    rally = make_rally(np.random.default_rng(6), PHYS, n_shots=5)     # shots_dir と同じ乱数
    dy = []
    for sd in data.draws:
        j = int(np.searchsorted(data.meta.timestamps, sd.shot.t_hit_s - 1e-6))
        diff = np.abs(fo[j].astype(int) - fp[j].astype(int)).sum(axis=2) > 60
        pos, _ = rally_positions(rally, np.linspace(sd.shot.t_hit_s, sd.t_end, 4000) - (0.3 - rally.t_start), PHYS)
        tr = data.to_out(data.camera.project(pos[np.isfinite(pos).all(axis=1)]))
        for x in range(diff.shape[1]):
            ys = np.flatnonzero(diff[:, x])
            near = tr[np.abs(tr[:, 0] - x) < 0.5]
            if len(ys) and len(near) and np.ptp(ys) <= 8 and np.ptp(near[:, 1]) <= 3:
                dy.append(ys.mean() - near[:, 1].mean())
    dy = np.array(dy)
    assert len(dy) > 100
    assert np.median(np.abs(dy)) < 1.0 and np.percentile(np.abs(dy), 95) < 2.0
    assert abs(dy.mean()) < 0.25               # 前は切り捨てで -0.40 px


def test_frame_plan_keeps_steady_videos_and_fills_dropped_frames():
    from types import SimpleNamespace

    from smash_speed.overlay import frame_plan, output_rate

    # 一定の fps（スロー動画の実時間も）：元のフレームをそのまま 1 枚ずつ
    for fps in (30.0, 60.0, 240.0):
        m = SimpleNamespace(timestamps=np.arange(500) / fps, capture_fps=fps, fps_meta=fps, time_scale=1.0)
        assert np.array_equal(frame_plan(m, None, None), np.arange(500))
        assert np.array_equal(frame_plan(m, 1.0, 1.5), np.arange(int(fps), int(1.5 * fps) + 1))
    # 240 fps で撮って 30 fps で書いたスロー動画：30 fps で書き、元のフレームをそのまま
    m = SimpleNamespace(timestamps=np.arange(500) / 240.0, capture_fps=240.0, fps_meta=30.0, time_scale=0.125)
    assert output_rate(m) == pytest.approx((30.0, 1 / 240)) and np.array_equal(frame_plan(m, None, None), np.arange(500))
    # 51〜53 コマ目が抜けた 30 fps：抜けた所は近い方のコマ（50・54 コマ目）をくり返す。
    # 動画の fps（平均）は 116 / (119 / 30) = 29.2 になるが、書き出すのはコマの間の中央値の 30 fps
    ts = np.delete(np.arange(120) / 30.0, [51, 52, 53])
    avg = 116 / ts[-1]
    m = SimpleNamespace(timestamps=ts, capture_fps=avg, fps_meta=avg, time_scale=1.0)
    assert output_rate(m)[0] == pytest.approx(30.0)
    plan = frame_plan(m, None, None)
    assert len(plan) == 120 and list(plan[49:56]) == [49, 50, 50, 50, 51, 51, 52]
    gap = np.abs(ts[plan] - np.arange(120) / 30.0)
    assert gap.max() <= 2 / 30 + 1e-9 and np.delete(gap, [51, 52, 53]).max() < 1e-9
    assert len(frame_plan(m, 5.0, 4.0)) == 0


@pytest.fixture(scope="module")
def phone_dir(tmp_path_factory):
    """スマホの縦の動画（横に倒して保存し、表示の回転で縦にする）・音あり・処理落ちで 3 コマ抜けた、合成のラリー。"""
    import subprocess

    from smash_speed.camera import look_at
    from smash_speed.video_io import find_tool

    if not HAS_FFMPEG:
        pytest.skip("ffmpeg がない")
    ff = find_tool("ffmpeg", CFG)
    d = tmp_path_factory.mktemp("phone")
    cam = look_at(np.array([0.0, -15.0, 5.0]), np.array([0.0, 0.0, 3.2]), 500.0, 540, 960)
    rally = make_rally(np.random.default_rng(6), PHYS, n_shots=4)
    truth = render_rally_video(rally, cam, CFG, PHYS, d / "raw.mp4", fps=FPS, pre_s=0.3, audio_path=d / "a.wav",
                               speed_of_sound=None)
    subprocess.run([ff, "-v", "error", "-y", "-i", str(d / "raw.mp4"), "-i", str(d / "a.wav"),
                    "-vf", "select='not(between(n\\,51\\,53))',transpose=1", "-fps_mode", "passthrough",
                    "-c:v", "libx264", "-crf", "12", "-c:a", "aac", str(d / "tmp.mp4")], check=True)
    subprocess.run([ff, "-v", "error", "-y", "-display_rotation", "-90", "-i", str(d / "tmp.mp4"), "-c", "copy",
                    str(d / "phone.mp4")], check=True)
    truth = truth[~truth.frame.between(51, 53)].reset_index(drop=True)
    truth["frame"] = np.arange(len(truth))
    (d / "calibration.json").write_text(json.dumps({"camera": cam.to_dict()}), encoding="utf-8")
    out = d / "list"
    out.mkdir()
    shots = rally.to_shots(0.3 - rally.t_start, phys=PHYS)
    write_shots(out / "shots.csv", shots)
    write_rallies(out / "rallies.csv", [Rally(1, shots[0].t_hit_s, shots[-1].t_land_s, len(shots))])
    truth.to_csv(out / DETECTIONS_FILE, index=False)
    (out / SHOT_LIST_FILE).write_text(json.dumps({"video": str(d / "phone.mp4"), "calib": str(d / "calibration.json"),
                                                  "capture_fps": None}), encoding="utf-8")
    return out, shots, truth


@pytest.mark.parametrize("part", [False, True])
def test_overlay_of_a_phone_video_keeps_length_sound_and_sync(phone_dir, tmp_path, part):
    """縦の動画は縦のまま重なり（2 px 以内・同じコマ）、長さと音は元のまま、抜けたコマがあっても映像と音が 1 コマ以内でそろう。"""
    from smash_speed.overlay import frame_plan
    from smash_speed.video_io import extract_audio, load_wav, probe

    d, shots, truth = phone_dir
    t0, t1 = (float(shots[0].t_hit_s) - 0.5, float(shots[2].t_hit_s)) if part else (None, None)
    out = render_overlay(OverlayOptions(d, tmp_path / "p.mp4", start_s=t0, end_s=t1, draw=TRAIL_ONLY), CFG,
                         progress=lambda m: None)
    data = OverlayData(d, cfg=CFG)
    assert data.size == (540, 960) and data.meta.is_vfr
    plan = frame_plan(data.meta, t0, t1)
    mo = probe(out, None, CFG)
    assert (mo.width, mo.height) == (540, 960) and mo.n_frames == len(plan)
    ts = data.meta.timestamps
    # 映像：元のコマが最初に出る時刻と、元の時刻（区間の始めから）の差が 1 コマ以内（前は抜けた所から後ろが 2 コマ早かった）
    first = np.r_[True, np.diff(plan) > 0]
    assert np.abs(mo.timestamps[first] - (ts[plan[first]] - ts[plan[0]])).max() <= 1.0 / FPS + 1e-3
    # 位置：使った元のコマの検出の上（くり返したコマは同じ位置）
    frames = _frames(out)
    uv, vis = _expected_uv(truth, data), truth.visible.to_numpy() > 0
    cs = {}
    for j, c in _trail_centroids(frames).items():
        cs.setdefault(int(plan[j]), c)
    err, bias, shift = _check_positions(cs, uv, vis)
    assert np.median(err) < 1.0 and err.max() < 2.0 and shift == 0
    # 音：長さが書き出した映像と同じで、打球のクリックが元と同じ時刻（区間の始めから）
    a_in, ra = load_wav(extract_audio(data.meta.path, tmp_path / "in.wav", 48000))
    a_out, rb = load_wav(extract_audio(out, tmp_path / "out.wav", 48000))
    assert abs(len(a_out) / rb - len(plan) / FPS) < 0.03
    if not part:
        assert abs(len(a_out) / rb - len(a_in) / ra) < 0.03

    def onsets(a, r):
        e = np.abs(a.astype(float))
        idx = np.flatnonzero(e > 0.2 * e.max())
        keep = idx[np.r_[True, np.diff(idx) > r // 10]]
        return keep / r
    oi = onsets(a_in, ra) - ts[plan[0]]
    oo = onsets(a_out, rb)
    oi = oi[oi >= -1e-3][:len(oo)]
    assert len(oo) >= 2 and np.abs(oo - oi).max() < 0.005


# ---- 基礎打ちの見どころ（コート合わせなし。ROADMAP v2 の K2）
@pytest.fixture(scope="module")
def drill_dir(shots_dir, tmp_path_factory):
    """合成のラリー動画を、基礎打ちの解析の出力（検出・打球・drill_detect.json。コート合わせなし）の形にしたもの。"""
    out, shots, truth = shots_dir
    d = tmp_path_factory.mktemp("drill")
    truth.to_csv(d / DETECTIONS_FILE, index=False)
    pd = __import__("pandas")
    pd.DataFrame({"t": [s.t_hit_s for s in shots], "side": "", "method": "track"}).to_csv(d / "hits.csv", index=False)
    video = json.loads((out / SHOT_LIST_FILE).read_text(encoding="utf-8"))["video"]
    (d / "drill_detect.json").write_text(json.dumps({"video": video, "n_hits": len(shots)}), encoding="utf-8")
    return d, shots


def test_drill_streaks_split_at_long_gaps():
    from smash_speed.overlay import drill_streaks

    t = np.array([0.0, 0.6, 1.2, 5.0, 5.5, 9.0])
    assert drill_streaks(t, 2.5) == [(0, 3), (3, 5), (5, 6)]
    assert drill_streaks(np.zeros(0)) == []


@pytest.mark.parametrize("ffmpeg", [False] + ([True] if HAS_FFMPEG else []))
def test_drill_highlights_without_calibration(drill_dir, tmp_path, ffmpeg):
    """コート合わせなしで、長く続いた打ち合いの上位 3 本を書き出す。シャトルの通り道（黄）・打球の印（赤い輪）・
    続いた本数（右上）が描かれ、長い方が先に並ぶ。"""
    from smash_speed.overlay import (DrillHighlightOptions, DrillOverlayData, is_drill_dir, pick_longest_streaks,
                                     write_drill_highlights)

    d, shots = drill_dir
    assert is_drill_dir(d)
    t = np.array([s.t_hit_s for s in shots])
    gap = float(np.sort(np.diff(t))[-3]) - 1e-3        # いちばん長い 3 つの間で区切る → 4 本の打ち合い
    data = DrillOverlayData(d, max_gap_s=gap)
    assert len(data.streaks) == 4
    hl = pick_longest_streaks(data, 3)
    assert [h.rank for h in hl] == [1, 2, 3] and hl[0].n_shots >= hl[1].n_shots >= hl[2].n_shots
    info = write_drill_highlights(DrillHighlightOptions(d, tmp_path / "hl", n=3, max_gap_s=gap, after_s=0.5),
                                 CFG, progress=lambda m: None, use_ffmpeg=ffmpeg)
    assert len(info["clips"]) == 3 and (tmp_path / "hl" / "highlights.mp4").exists()
    h0 = info["clips"][0]
    frames = _frames(tmp_path / "hl" / h0["file"])
    assert abs(len(frames) - round((h0["end_s"] - h0["start_s"]) * FPS)) <= 2
    # 打った直後のコマ：黄色の通り道と、右上の続いた本数の文字（白い字に黒い縁取り）
    k = int(round((h0["t_hit_s"] + 0.15 - h0["start_s"]) * FPS))
    f = frames[k]
    assert _yellow(f) > 20
    h, w = f.shape[:2]
    corner = f[: h // 8, -w // 4:]
    assert (corner.max(axis=2) > 200).sum() > 30
    # 打った所の赤い輪
    red = (f[..., 2].astype(int) > 200) & (f[..., 1].astype(int) < 120) & (f[..., 0].astype(int) < 120)
    assert red.sum() > 10


def test_drill_highlights_from_the_command_line(drill_dir, tmp_path):
    """``smash-speed overlay <基礎打ちの出力先> --highlights --streaks 2``（GUI のホームの「見どころの動画を作る」と同じ）。"""
    d, _ = drill_dir
    try:
        cli_main(["overlay", str(d), "--highlights", "--streaks", "2", "--out", str(tmp_path / "hl"), "--opencv"])
    except SystemExit as e:
        assert e.code in (0, None)
    info = json.loads((tmp_path / "hl" / "highlights.json").read_text(encoding="utf-8"))
    assert len(info["clips"]) <= 2 and info["clips"][0]["kind"] == "streak"
