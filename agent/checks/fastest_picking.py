"""「いちばん速いスマッシュ」が、本当に速い球を最初から選べるかを、合成の動画で測る（品質チェックでは動かさない。1 組 2〜3 分）。

使い方: python agent/checks/fastest_picking.py <出力先> <組の番号...>

本当の初速が分かるスマッシュ 16 本（160〜415 km/h）を、角の低いカメラ（実動画に多い位置）から見た動画に描いて 1 本につなぎ、
画質を変えて保存し直してから ``find-smashes`` で候補を探す。組の番号は乱数の種（0〜14 は 2026-12-26 の P23 で使った。
0〜8 は決めるのに、9〜14 は確かめに使ったので、次に確かめるときは新しい番号を使う）。
同じ出力先でもう一度動かすと、動画は使い回し、候補だけ探し直す。
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from smash_speed import synth  # noqa: E402
from smash_speed.camera import look_at  # noqa: E402
from smash_speed.config import load_config  # noqa: E402
from smash_speed.physics import PhysicsParams  # noqa: E402
from smash_speed.video_io import find_tool  # noqa: E402

FPS, N_SHOTS, PRE_S = 30, 16, 0.6
CAMERAS = [((-7.8, -5.3, 1.0), 840.0), ((-9.5, -6.5, 1.5), 1000.0), ((-6.9, -7.5, 1.0), 850.0)]
ENCODINGS = {"1080p": (1080, 14), "1080p 強い圧縮": (1080, 30), "720p": (720, 28), "540p": (540, 32)}  # 高さ、x264 の crf


def make_session(d: Path, k: int) -> list[dict[str, float]]:
    """1 組分の動画・コート合わせ・正解を作る（あれば使い回す）。"""
    if (d / "truth.json").exists():
        return json.loads((d / "truth.json").read_text(encoding="utf-8"))
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1000 + k)
    cfg = load_config()
    phys = PhysicsParams.from_config(cfg)
    eye, f = CAMERAS[k % len(CAMERAS)]
    cam = look_at(np.array(eye) + rng.uniform(-0.4, 0.4, 3) * [1, 1, 0.5], np.array([0, 0, rng.uniform(1.4, 2.0)]),
                  f * rng.uniform(0.9, 1.1), 1920, 1080)
    truth, audio, names, t0, rate = [], [], [], 0.0, 48000
    for i in range(N_SHOTS):
        c = copy.deepcopy(cfg)
        hit = [rng.uniform(-6.3, -3.8), rng.uniform(-2.6, 1.6), rng.uniform(2.4, 2.9)]
        land = [rng.uniform(2.5, 6.3), rng.uniform(-2.4, 2.4)]
        c["synthetic"]["smash"].update(impact_m=hit, landing_xy_m=land)
        v = rng.uniform(45, 115)
        dist = np.hypot(land[0] - hit[0], land[1] - hit[1])
        lo, hi = -40.0, 5.0
        for _ in range(25):                          # 決めた所に落ちる打ち出し角
            mid = (lo + hi) / 2
            shot = synth.make_shot(v, c, phys, mid)
            lo, hi = (mid, hi) if np.hypot(*(shot.landing_xy - np.array(hit[:2]))) < dist else (lo, mid)
        name = f"{i:02d}.mp4"
        rows = synth.render_cluttered_video(
            shot, cam, c, phys, d / name, fps=FPS, exposure_s=rng.choice([1 / 250, 1 / 120, 1 / 60]),
            pre_s=PRE_S + rng.uniform(0, 1 / FPS), post_s=0.6, audio_path=d / f"{i:02d}.wav", seed=int(rng.integers(1e9)),
            walkers=[((rng.uniform(-6, 5), rng.uniform(4, 6)), (rng.uniform(-1.5, 1.5), 0.0))])
        rate, x = wavfile.read(d / f"{i:02d}.wav")
        n = int(round(len(rows) / FPS * rate))
        audio.append(np.pad(x, (0, max(0, n - len(x))))[:n])
        names.append(name)
        truth.append({"t_onset": t0 + int(np.argmax(np.abs(x.astype(float)))) / rate, "kmh": v * 3.6})
        t0 += len(rows) / FPS
    wavfile.write(d / "audio.wav", rate, np.concatenate(audio))
    (d / "list.txt").write_text("\n".join(f"file '{x}'" for x in names), encoding="utf-8")
    for en, (h, crf) in ENCODINGS.items():
        subprocess.run([find_tool("ffmpeg", cfg), "-v", "error", "-y", "-f", "concat", "-i", str(d / "list.txt"), "-i", str(d / "audio.wav"),
                        "-vf", f"scale=-2:{h}", "-r", str(FPS), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", "-crf", str(crf), "-c:a", "aac", "-b:a", "128k", str(d / f"{en}.mp4")], check=True)
    camera = {"f_px": float(cam.f), "cx_px": 960.0, "cy_px": 540.0, "width": 1920, "height": 1080,
              "rvec": np.ravel(cam.rvec).tolist(), "tvec_m": np.ravel(cam.tvec).tolist(), "k1": 0.0, "k2": 0.0}
    (d / "calib.json").write_text(json.dumps({"camera": camera, "method": "synthetic", "rmse_px": 0.0, "points": []}), encoding="utf-8")
    (d / "truth.json").write_text(json.dumps(truth), encoding="utf-8")
    return truth


def main() -> int:
    out, sessions = Path(sys.argv[1]), [int(a) for a in sys.argv[2:]]
    total: dict[str, np.ndarray] = {en: np.zeros(4, int) for en in ENCODINGS}
    for k in sessions:
        d = out / f"s{k}"
        truth = sorted(make_session(d, k), key=lambda t: -t["kmh"])
        for en in ENCODINGS:
            subprocess.run([sys.executable, "-m", "smash_speed.cli", "find-smashes", "--video", str(d / f"{en}.mp4"),
                            "--calib", str(d / "calib.json"), "--out", str(d / en)], check=True, stdout=subprocess.DEVNULL)
            cands = [c for c in json.loads((d / en / "candidates.json").read_text(encoding="utf-8"))["candidates"] if c["selected"]]
            hit = [any(abs(c["t_onset"] - t["t_onset"]) < 0.1 for c in cands) for t in truth]
            total[en] += [hit[0], sum(hit[:3]), sum(hit[:5]), len(cands)]
    n = len(sessions)
    for en, a in [*total.items(), ("計", sum(total.values()))]:
        m = n * (len(total) if en == "計" else 1)
        print(f"{en}：最初から選ばれた数 1 位 {a[0]}/{m}・上位 3 本 {a[1]}/{3 * m}・上位 5 本 {a[2]}/{5 * m}（選んだ数 {a[3]}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
