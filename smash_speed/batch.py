"""動画の中のスマッシュを一括で探し、いちばん速いものを見つける（2 段階）。

1. 候補探し（自動・数分）：
   動画全体の打球音を探し、強い音ごとに直後のシャトルを検出して、だいたいの初速を出す。
   打つ人・着地点は分からないので、「最初に写ったシャトルの位置を打点の高さ（hit_height）とみなし、
   そこを通る縦の面の向きを格子探索する」大まかな推定にする。動画は 1 回だけ縮小して読み、
   音の前後の区間だけを検出に回す（4K の動画を区間ごとに読み直すより 10 倍以上速い）。
2. 確認と詳しい解析：
   利用者が上位の候補の「打つ人の足元」「着地点」を確認（推定値を直す）し、その値で通常の解析を行う。
   候補探しで検出したシャトルの位置をそのまま使うので、検出のやり直しはしない。

``BatchOptions.players`` を真にすると、候補探しの後に候補ごとの前後 ``player_window_s`` だけ選手を検出・追跡し、
打つ人の足元の初めの値を選手の足元（``hitter.hitter_at``）にする（ROADMAP D3b。既定は切）。

結果は ``<出力先>/candidates.json`` にまとめ、GUI はこのファイルを読み書きする。
"""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import IO, Any, Callable, Generator, Iterator

import cv2
import numpy as np
import pandas as pd

from smash_speed import events
from smash_speed.calibration.io import load_calibration
from smash_speed.camera import Camera
from smash_speed.detection import guided
from smash_speed.detection.baseline import BaselineParams, detect_frames
from smash_speed.errors import AnalysisError
from smash_speed.geometry import FlightPlane
from smash_speed.physics import FitOptions, Observations, PhysicsParams, fit_trajectory, simulate_until_ground
from smash_speed.video_io import VideoMeta, check_video, extract_audio, find_tool, load_wav, probe

CANDIDATES_FILE = "candidates.json"


@dataclass
class Candidate:
    """スマッシュの候補 1 つ。"""

    id: int
    t_onset: float                    # 打球音の時刻（映像の時刻）[s]
    strength: float                   # 打球音の強さ
    start_s: float                    # 詳しい解析の区間 [s]
    end_s: float
    status: str = "pending"           # ok | no_track | off_court | fit_failed
    smash_like: bool = False          # 下向きで速い（スマッシュらしい）
    doubtful: bool = False            # 推定が怪しい（ありえない速さ・ずれが大きいなど）
    too_fast: bool = False            # 怪しいのは速すぎることだけ（本当に速いスマッシュのことがある）
    redone: bool = False              # だいたいの初速を、軌道の後ろを切るか画像から探し直して出した（はじめの推定では決まらなかった）
    note: str = ""
    n_frames: int = 0
    t_impact: float | None = None
    rough_kmh: float | None = None    # 候補探しでのだいたいの初速
    rough_rms_px: float | None = None
    hitter: dict[str, float] | None = None   # 打つ人の足元の推定（確認後は確認した値）[m]
    hitter_source: str = ""           # 打つ人の足元の出どころ："players"（選手の位置）、""（大まかな推定・確認した値）
    hitter_rough: dict[str, float] | None = None  # 選手の足元に置き換える前の、大まかな推定 [m]
    landing: dict[str, float] | None = None
    confirmed: bool = False           # 利用者が打つ人・着地点を確認した
    selected: bool = False            # 詳しく解析する
    thumb: str | None = None          # サムネイル（出力先からの相対パス）
    detections: str | None = None     # 検出結果 CSV（同）
    result: dict[str, Any] | None = None  # 詳しい解析の結果

    @property
    def label(self) -> str:
        return f"smash_{self.id:02d}_{self.t_onset:.1f}s"


@dataclass
class BatchOptions:
    video: Path
    calib: Path
    out_dir: Path
    capture_fps: float | None = None
    start_s: float | None = None
    end_s: float | None = None
    min_strength: float = 0.25        # 最も強い打球音に対する割合。これ以上の音を候補にする
    merge_s: float = 0.08             # これより近い音は 1 つにまとめる（反響など。速い打ち合いの返球は 0.15 s 前後で来るので、まとめすぎない）[s]
    pre_s: float = 0.25               # 検出に使う区間：音の pre_s 前〜post_s 後 [s]
    post_s: float = 0.85
    n_select: int = 8                 # 最初から「詳しく解析する」にしておく候補の数（速い順）。だいたいの初速は ±30% ほどずれるので多めに
    roi: list[float] | None = None    # 検出する範囲 [x0, y0, x1, y1]（元解像度 px）
    audio: Path | None = None         # 別の音声ファイル（動画の時刻と同じ時刻の WAV）
    players: bool = False             # 打つ人の足元の初めの値を、選手の位置から入れる（人の検出のモデルを使うので遅くなる）
    player_window_s: float = 1.0      # 選手を検出する区間：打った時刻の前後この幅 [s]
    extra: dict[str, Any] = field(default_factory=dict)


# =============================================================================
# 動画を 1 回だけ読む
# =============================================================================
def stream_gray(meta: VideoMeta, width: int, cfg: dict[str, Any] | None = None,
                start_s: float | None = None, end_s: float | None = None
                ) -> Iterator[tuple[int, float, np.ndarray]]:
    """ffmpeg で動画を縮小したグレースケールで先頭から順に読み、(番号, 実時間 [s], 画像) を返す。"""
    return _stream(meta, width, cfg, start_s, end_s, "gray", 1)


def stream_bgr(meta: VideoMeta, width: int, cfg: dict[str, Any] | None = None,
               start_s: float | None = None, end_s: float | None = None
               ) -> Iterator[tuple[int, float, np.ndarray]]:
    """``stream_gray`` のカラー版（画像は BGR の (h, w, 3)。人の検出に使う）。"""
    return _stream(meta, width, cfg, start_s, end_s, "bgr24", 3)


SEEK_AFTER_S = 20.0   # 読み始めがこれより後なら、先頭から復号せずに途中から読む [s]
SEEK_LEAD_S = 2.0     # 途中から読むときの、読み始めより前の余裕 [s]
DAMAGED_EXIT = 69     # 読めないコマが多すぎるときの ffmpeg の終わりの値（壊れた動画。読めた所までで終わる）


def _stream(meta: VideoMeta, width: int, cfg: dict[str, Any] | None, start_s: float | None, end_s: float | None,
            pix_fmt: str, channels: int, seek: bool = True) -> Iterator[tuple[int, float, np.ndarray]]:
    """コマを順に返す。ffmpeg が途中で止まったら（4K の復号でメモリが足りなくなったときなど）、続きから読み直す。

    長い動画の後ろの方は、少し手前から読み始める（4K では、先頭から読むと 1 分につき 10 秒ほど余分にかかる）。
    位置を指定して読めない形式（TS など）は、いつも先頭から読む。
    """
    ts = meta.timestamps
    k = 0 if start_s is None else max(0, int(np.searchsorted(ts, start_s)) - 1)
    i1 = len(ts) - 1 if end_s is None else min(len(ts) - 1, int(np.searchsorted(ts, end_s, side="right")))
    seek = seek and "mp4" in (meta.container or "")
    fails, threads = 0, None
    while k <= i1:
        upto, how = yield from _read_part(meta, width, cfg, k, i1, pix_fmt, channels, seek, threads)
        if how == "end":
            return
        if how == "no_seek":
            seek = False
            continue
        fails = 1 if upto > k else fails + 1
        if fails > 2:
            raise AnalysisError(f"動画の {ts[k]:.1f} 秒から先を読めません（{ts[i1]:.1f} 秒まで読む途中で、動画を読むプログラムが止まりました）。",
                                ["メモリが足りないことがあります。ほかのアプリや、同時に動いている解析を閉じて、もう一度試してください。"])
        k, threads = upto, 2
        time.sleep(1.0)


def _read_part(meta: VideoMeta, width: int, cfg: dict[str, Any] | None, i0: int, i1: int, pix_fmt: str, channels: int,
               seek: bool, threads: int | None) -> Generator[tuple[int, float, np.ndarray], None, tuple[int, str]]:
    """ffmpeg を 1 回動かして、コマ i0〜i1 を返す。戻り値は（次に読む番号、終わり方）。

    終わり方：``end``（読み終えた・動画の終わり）、``no_seek``（途中から読めないので先頭から）、``stopped``（途中で止まった）。
    """
    w = int(width)
    h = int(round(meta.height * w / meta.width / 2)) * 2
    ts = meta.timestamps
    raw = ts / meta.time_scale + meta.pts_offset_s  # ファイルの中の時刻
    seek = seek and raw[i0] - raw[0] > SEEK_AFTER_S
    # 壊れた所のコマは抜けて出てくるので、番号は数えるだけでなく、showinfo が書く各コマの時刻で確かめる
    cmd = [find_tool("ffmpeg", cfg), "-v", "info", "-nostats", "-hide_banner", "-nostdin",
           *(["-threads", str(threads)] if threads else []), *(["-ss", f"{raw[i0] - SEEK_LEAD_S:.3f}"] if seek else []),
           "-copyts", "-i", str(meta.path), "-vf", f"scale={w}:{h}:flags=area,showinfo=checksum=0",
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", pix_fmt, "pipe:1"]
    n = w * h * channels
    shape = (h, w) if channels == 1 else (h, w, channels)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=n * 4)
    times: queue.Queue[float | None] = queue.Queue()   # None は出力の終わり
    no_memory = threading.Event()
    log = threading.Thread(target=_read_frame_times, args=(proc.stderr, times, no_memory), daemon=True)
    log.start()
    timed = True
    first = seek            # 途中から読むときは、最初のコマの時刻で番号を決める
    k = 0
    try:
        while True:
            buf = proc.stdout.read(n)
            if buf is None or len(buf) < n:
                try:
                    code = proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    code = 0
                log.join(timeout=5)
                if no_memory.is_set() or code not in (0, DAMAGED_EXIT):
                    return max(k, i0), "stopped"
                return max(k, i0), "no_seek" if first else "end"
            if k >= len(ts):
                return k, "end"
            t = times.get() if timed else None
            timed = t is not None
            if first:
                j = int(np.argmin(np.abs(raw - t))) if timed else i0 + 1
                if j > i0 or abs(raw[j] - t) > 0.25 * _step(raw, j):
                    return i0, "no_seek"
                k, first = j, False
            if t is not None and abs(t - raw[k]) > 0.5 * _step(raw, k):
                j = int(np.argmin(np.abs(raw - t)))
                if j < k:
                    continue
                if no_memory.is_set() and j > i0:      # 抜けたのは、動画ではなくメモリのせい
                    return max(k, i0), "stopped"
                k = j
                if k > i1:
                    return k, "end"
            if k >= i0:
                yield k, float(ts[k]), np.frombuffer(buf, np.uint8).reshape(shape)
            if k >= i1:
                return k + 1, "end"
            k += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
        log.join(timeout=5)
        proc.stderr.close()


def _step(ts: np.ndarray, k: int) -> float:
    """コマ k の前後のコマとの間隔の小さい方 [s]。"""
    gaps = [ts[k] - ts[k - 1]] if k > 0 else []
    if k + 1 < len(ts):
        gaps.append(ts[k + 1] - ts[k])
    return float(min(gaps)) if gaps else float("inf")


def _read_frame_times(stream: IO[bytes], out: queue.Queue[float | None], no_memory: threading.Event) -> None:
    """ffmpeg の showinfo の行から、コマごとの時刻 [s] を ``out`` に入れ、終わりに None を入れる。

    メモリが足りないという行があれば ``no_memory`` を立てる。

    ``pts_time`` は有効数字 6 桁なので長い動画では足りない。整数の ``pts`` と時刻の単位から求める。
    """
    base = 0.0
    for line in stream:
        if b"showinfo" not in line:
            if b"Cannot allocate memory" in line:
                no_memory.set()
            continue
        if m := re.search(rb"config in time_base: (\d+)/(\d+)", line):
            base = float(Fraction(int(m[1]), int(m[2])))
        elif m := re.search(rb" n: *\d+ pts: *(-?\d+) ", line):
            out.put(int(m[1]) * base)
    out.put(None)


# =============================================================================
# 候補探し
# =============================================================================
def strong_onsets(onsets: list[tuple[float, float]], min_strength: float, merge_s: float
                  ) -> list[tuple[float, float]]:
    """強い打球音だけを残し、近すぎる音は強い方の 1 つにまとめる。"""
    if not onsets:
        return []
    smax = max(s for _, s in onsets)
    keep = sorted([(t, s) for t, s in onsets if s >= min_strength * smax], key=lambda o: -o[1])
    out: list[tuple[float, float]] = []
    for t, s in keep:
        if all(abs(t - u) >= merge_s for u, _ in out):
            out.append((t, s))
    return sorted(out)


def _ray_at_height(camera: Camera, uv: np.ndarray, z: float) -> np.ndarray | None:
    c, d = camera.rays(np.asarray(uv, float)[None])
    c, d = np.asarray(c).reshape(3), np.asarray(d).reshape(3)
    if abs(d[2]) < 1e-6:
        return None
    s = (z - c[2]) / d[2]
    return c + s * d if s > 0 else None


def _approx_positions(p0: np.ndarray, v0: np.ndarray, tau: np.ndarray, k: float, g: float) -> np.ndarray:
    """2 乗抵抗の近似解（向きは一定・重力は別に足す）。打った直後（v ≫ 終端速度）でよく合う。

    速さ v(τ) = v0 / (1 + k v0 τ)、進んだ距離 = ln(1 + k v0 τ) / k。
    """
    sp = float(np.linalg.norm(v0))
    u = v0 / max(sp, 1e-9)
    dist = np.log1p(k * sp * tau) / k
    pos = p0 + dist[:, None] * u
    pos[:, 2] -= 0.5 * g * tau**2
    return pos


MAX_PLAUSIBLE_KMH = 450.0  # これより速い推定は失敗とみなす（男子の公式最速が約 565 km/h。一般でも上級者・軽量の攻撃型ラケットなら 400 km/h 前後まで出うる）


# だいたいの初速がありえない速さになった球のうち、詳しく解析してみる条件。本当に速いスマッシュほど、最初の数コマが
# ラケットと重なったり流れて写ったりして、だいたいの推定では探す範囲の上の端（612 km/h）に張り付くことがある
TOO_FAST_MIN_FRAMES = 6    # 4〜5 コマしかない軌道は、別の物をつないだだけのことが多いので、下のずれまでのものだけにする
TOO_FAST_SHORT_RMS_PX = 3.0  # 本当に速いスマッシュは 4 コマしか写らないことがあり、そのときのずれは 1 px 前後（別の物をつないだものは数十 px）
MAX_ROUGH_RMS_PX = 10.0    # だいたいの当てはめで、画像上のずれがこれより大きいと怪しいとみなす
TRIM_RMS_PX = 3.0          # 軌道の後ろを切って当てはめ直すとき、ここまでずれが減れば使う
TRIM_MIN_FRAMES = 8        # 後ろを切って残す、いちばん少ないコマ数
MAX_BLIND_S = 3.5 / 30     # 打ってから最初に写るまでがこれより長いと怪しいとみなす（30 fps で 3.5 コマ。fps の高い動画でも同じ時間）
SHORT_TRACK_FRAMES = 5     # つながったコマがこれ以下だと、だいたいの初速はほとんど決まらない（本当は 380 km/h でも 20〜290 km/h になる）
SHORT_TRACK_KMH = 200.0    # 短い軌道でこれより遅く出たものは、画像から探し直す（1 個 2 秒弱かかるので、速く出たものはそのまま使う）
SHORT_TRACK_SCORE = 6.0    # 探し直した軌道の点数の下限（通ったコマ数くらい。本物は 5〜13、別の物をつないだ軌道は 4 以下だった）
MAX_UNSURE = 4             # はじめの推定で速さが決まらなかった候補を、上位 n_select 個に足す数（1 個に数十秒かかる）


def select_candidates(cands: list[Candidate], n_select: int) -> list[Candidate]:
    """最初から詳しく解析する候補に印を付ける。スマッシュらしいものを速い順に返す。

    はじめの推定でスマッシュらしかったものを速い順に ``n_select`` 個選び、はじめの推定では速さが決まらなかったもの
    （``too_fast``・``redone``）を速い順に足す。足すのは、合わせて ``n_select + MAX_UNSURE`` 個まで。
    速さが確かでないものは別に数え、確かなものを上位から押し出さないようにする。
    """
    ok = [c for c in cands if c.status == "ok"]
    ranked = sorted([c for c in ok if c.smash_like], key=lambda c: -(c.rough_kmh or 0))
    sure = [c for c in ranked if not c.redone][:n_select]
    unsure = sorted([c for c in ok if c.too_fast or (c.smash_like and c.redone)], key=lambda c: -(c.rough_kmh or 0))
    for c in sure + (unsure[:n_select + MAX_UNSURE - len(sure)] if n_select > 0 else []):
        c.selected = True
    return ranked


def _back_extrapolate(t: np.ndarray, uv: np.ndarray, t_ref: float) -> tuple[np.ndarray, float]:
    """画像上の軌道を時刻 t_ref まで戻す。戻すコマ数も返す。

    打った直後は 1 コマごとに移動量が一定の比で変わる（遠ざかると減速して見える）とみなし、
    最初の 3 点の移動量の比で、等比級数として逆向きにたどる（戻すのは 3 コマ分まで）。
    """
    if len(t) < 2:
        return uv[0], 0.0
    dt = float(t[1] - t[0])
    n = float(np.clip((t[0] - t_ref) / max(dt, 1e-9), 0.0, 3.0))
    v1 = uv[1] - uv[0]
    r = 1.0
    if len(t) >= 3 and np.linalg.norm(v1) > 1e-6:
        r = float(np.clip(np.linalg.norm(uv[2] - uv[1]) / np.linalg.norm(v1), 0.3, 1.2))
    back, step, k = np.zeros(2), v1 / r, 0.0
    while k < n - 1e-9:
        frac = min(1.0, n - k)
        back += step * frac
        step = step / r
        k += 1.0
    return uv[0] - back, n


def _quick_plane_fit(camera: Camera, t: np.ndarray, uv: np.ndarray, t_ref: float, plane: FlightPlane,
                     X0: np.ndarray, k: float, g: float) -> tuple[float, np.ndarray] | None:
    """近似解で、面の中の打点・初速を当てはめる。戻り値は（画像上のずれの RMS [px], θ）。"""
    from scipy.optimize import least_squares

    from smash_speed.geometry import intersect_plane

    X = intersect_plane(camera, uv, plane)
    ok = np.isfinite(X).all(axis=1)
    if ok.sum() < 3:
        return None
    s0, z0 = plane.to_plane(X0[None])[0]
    sx = plane.to_plane(X[ok])
    tt = t[ok] - t_ref
    v_guess = (sx[min(2, len(sx) - 1)] - sx[0]) / max(tt[min(2, len(tt) - 1)] - tt[0], 1e-3)
    th0 = np.array([s0, z0, v_guess[0] * 1.5, v_guess[1] * 1.5])
    tau = t - t_ref

    def resid(th: np.ndarray) -> np.ndarray:
        p0 = plane.to_world(np.array([th[0]]), np.array([th[1]]))[0]
        v0 = th[2] * plane.direction + th[3] * np.array([0.0, 0.0, 1.0])
        q = camera.project(_approx_positions(p0, v0, tau, k, g))
        r = (q - uv).ravel()
        prior = 3.0 * (p0 - X0) / np.array([1.0, 1.0, 0.8])  # 打点は最初のシャトルの近く
        return np.concatenate([np.where(np.isfinite(r), r, 1e3), prior])

    sol = least_squares(resid, th0, loss="soft_l1", f_scale=3.0, x_scale=[1.0, 1.0, 30.0, 30.0], max_nfev=200)
    r = sol.fun[:2 * len(t)]
    return float(np.sqrt(np.mean(r**2))), sol.x


def rough_estimate(obs_t: np.ndarray, obs_uv: np.ndarray, t_onset: float, camera: Camera,
                   cfg: dict[str, Any], yaw_step_deg: float = 5.0) -> dict[str, Any]:
    """打つ人・着地点が分からないまま、だいたいの初速を出す（``_rough_estimate``）。

    打った直後のコマは振ったラケットと重なって写ることがあるので、打点が決まらない・合わないときは
    最初の 1 点を除いてもう一度試す。
    """
    r = _rough_estimate(obs_t, obs_uv, t_onset, camera, cfg, yaw_step_deg)
    if len(obs_t) >= 5 and (r["status"] in ("off_court", "fit_failed") or (r.get("rough_rms_px") or 0) > 10):
        r2 = _rough_estimate(obs_t[1:], obs_uv[1:], t_onset, camera, cfg, yaw_step_deg)
        if r2["status"] == "ok" and (r["status"] != "ok" or r2["rough_rms_px"] < 0.5 * r["rough_rms_px"]):
            r2["note"] = ("。".join(x for x in [r2.get("note", ""), "打った直後の 1 コマ目はラケットなどと重なっているとみなして除きました"] if x))
            return r2
    return r


def _trimmed_estimate(r: dict[str, Any], obs_t: np.ndarray, obs_uv: np.ndarray, t_onset: float, camera: Camera,
                      cfg: dict[str, Any]) -> dict[str, Any]:
    """画像上のずれが大きい候補を、軌道の後ろを切って見直す。

    長い軌道は、着地した後・打ち返された後までつながっていることが多い。ずれが小さくなるまで切り、ならなければ ``r`` の
    まま返す。どの軌道を使うかを決めた後にかける（前にかけると、別の物の軌道が、切ってずれが小さくなって選ばれてしまう）。
    """
    if r["status"] != "ok" or r["rough_rms_px"] <= MAX_ROUGH_RMS_PX:
        return r
    n = len(obs_t)
    for m in range(n - max(1, n // 10), TRIM_MIN_FRAMES - 1, -max(1, n // 10)):
        r2 = _rough_estimate(obs_t[:m], obs_uv[:m], t_onset, camera, cfg)
        if r2["status"] == "ok" and r2["rough_rms_px"] <= TRIM_RMS_PX:
            return {**r2, "redone": True}
    return r


def _rough_estimate(obs_t: np.ndarray, obs_uv: np.ndarray, t_onset: float, camera: Camera,
                    cfg: dict[str, Any], yaw_step_deg: float = 5.0) -> dict[str, Any]:
    """打つ人・着地点が分からないまま、だいたいの初速を出す。

    最初に写ったシャトルを打点の高さ（``events.hit_height_m``）にあるとみなして打点の位置 X0 を決め、
    X0 を通る縦の面の向き（相手コートの方向から ±30°）を、2 乗抵抗の近似解で速く格子探索する。
    画像上のずれが最小の向きで、最後に運動方程式をきちんと当てはめる。
    打球音の伝搬遅れは X0 までの距離で補正する。
    """
    ev = cfg.get("events", {})
    c = cfg["court"]
    c_sound = ev.get("speed_of_sound_mps", 343.0)
    dt = float(np.median(np.diff(obs_t))) if len(obs_t) >= 2 else 1 / 30
    # 打点：画像上の軌道を打った瞬間まで戻した位置を、打点の高さにあるとみなす。
    # 最初に写ったシャトルは、打ってから数コマ後でもうかなり先にいることがあるので、そのまま使うと
    # 打点が前に寄りすぎ、速さが何倍にもなる。音の伝搬遅れは距離に依存するので 2 回繰り返す。
    # （高さを決め打ちするので、カメラが横にあって視線が浅いと奥行きがずれやすい。その場合は確認で直す）
    t_impact = t_onset - 0.015
    X0 = None
    for _ in range(2):
        u_imp, _n = _back_extrapolate(obs_t, obs_uv, t_impact)
        X0 = _ray_at_height(camera, u_imp, ev.get("hit_height_m", 2.5))
        if X0 is None:
            return {"status": "off_court", "note": "打点の位置を決められません（軌道がカメラより低い所から始まっています）"}
        t_impact = t_onset - float(np.linalg.norm(camera.center - X0)) / c_sound
    if abs(X0[0]) > c["half_length_m"] + 1.5 or abs(X0[1]) > c["half_width_doubles_m"] + 1.5:
        return {"status": "off_court", "note": f"打点が合わせたコートの外（x {X0[0]:.1f}, y {X0[1]:.1f} m）。別のコートの音の可能性"}
    use = obs_t > t_impact
    if use.sum() < 4:
        return {"status": "no_track", "note": "打った後のシャトルが 4 コマ未満"}
    t, uv = obs_t[use], obs_uv[use]
    phys = PhysicsParams.from_config(cfg)
    toward = -np.sign(X0[0]) if abs(X0[0]) > 0.3 else 1.0  # 相手コートの方向
    early = t - t_impact <= 0.35  # 近似解が合うのは序盤だけ

    def plane_of(yaw_deg: float) -> FlightPlane:
        y = np.radians(yaw_deg)
        return FlightPlane(np.array([X0[0], X0[1], 0.0]), np.array([toward * np.cos(y), np.sin(y), 0.0]))

    scores = {}
    for yaw in list(np.arange(-30, 30 + 1e-9, yaw_step_deg)):
        r = _quick_plane_fit(camera, t[early], uv[early], t_impact, plane_of(yaw), X0, phys.k, phys.g)
        if r is not None:
            scores[float(yaw)] = r[0]
    if not scores:
        return {"status": "fit_failed", "note": "軌道を当てはめられませんでした", "t_impact": t_impact}
    plane = plane_of(min(scores, key=scores.get))
    obs = Observations(camera, t, uv)
    phys_c = PhysicsParams(phys.g, phys.terminal_velocity, phys.method, rtol=1e-7, atol=1e-9)
    opts = FitOptions(ci_method="none", loss="huber", loss_scale_px=cfg["physics"].get("loss_scale_px", 2.0))
    try:
        f = fit_trajectory(obs, t_impact, "plane", plane, phys_c, opts)
    except (ValueError, RuntimeError):
        return {"status": "fit_failed", "note": "軌道を当てはめられませんでした", "t_impact": t_impact}
    off = ev.get("contact_offset_m", 0.3)
    hit = plane.origin[:2] - off * plane.direction[:2]
    traj = simulate_until_ground(f.p0, f.v0, f.t_ref, f.phys(phys_c), n_dense=200)
    land = traj["pos"][-1, :2]
    kmh = f.speed0 * 3.6
    if kmh > 1.5 * MAX_PLAUSIBLE_KMH:  # シャトルではない物の動きか、推定の大失敗
        return {"status": "fit_failed", "t_impact": t_impact,
                "note": f"シャトルの軌道ではなさそうです（{kmh:.0f} km/h になってしまう）"}
    gap = (float(t[0]) - t_impact) / dt  # 打ってから最初に写るまでのコマ数
    doubt = []
    fast = kmh > MAX_PLAUSIBLE_KMH
    if fast:
        doubt.append(f"だいたいの推定では {kmh:.0f} km/h になり、速さが決まりません")
    if f.rms_px > MAX_ROUGH_RMS_PX:
        doubt.append(f"画像上のずれが大きい（{f.rms_px:.0f} px）")
    if gap > 3.5 and float(t[0]) - t_impact > MAX_BLIND_S:
        doubt.append(f"打ってから {gap:.0f} コマ後まで写っていません")
    return {"status": "ok", "t_impact": t_impact, "rough_kmh": float(kmh), "rough_rms_px": float(f.rms_px),
            "late": bool(gap > 3.5),
            "n_frames": int(len(t)), "doubtful": bool(doubt), "note": "。".join(doubt),
            "smash_like": bool(f.v0[2] < 0 and kmh >= 120.0 and not doubt),
            "too_fast": bool(fast and len(doubt) == 1 and f.v0[2] < 0
                             and (len(t) >= TOO_FAST_MIN_FRAMES or f.rms_px <= TOO_FAST_SHORT_RMS_PX)),
            "hitter": {"x": round(float(hit[0]), 3), "y": round(float(hit[1]), 3)},
            "landing": {"x": round(float(land[0]), 3), "y": round(float(land[1]), 3)}}


def _short_track_estimate(r: dict[str, Any], frames: list[tuple[int, float, np.ndarray]], scale: float,
                          camera: Camera, cfg: dict[str, Any]) -> dict[str, Any]:
    """軌道が短くて初速が決まらない候補を、打点から打ち出したスマッシュの軌道を画像の上で探して見直す。

    速いスマッシュは流れて写り、4 コマしかつながらないことがある。はっきり通る軌道がなければ ``r`` のまま返す。
    """
    if r["status"] != "ok" or r["n_frames"] > SHORT_TRACK_FRAMES or r["too_fast"]:
        return r
    if r["rough_kmh"] >= SHORT_TRACK_KMH and not r["doubtful"]:
        return r
    ev, phys = cfg.get("events", {}), PhysicsParams.from_config(cfg)
    hit, land = (np.array([r[k]["x"], r[k]["y"]]) for k in ("hitter", "landing"))
    off = ev.get("contact_offset_m", 0.3)
    X0 = np.r_[hit + off * (land - hit) / max(float(np.linalg.norm(land - hit)), 1e-9), ev.get("hit_height_m", 2.5)]
    toward = 1.0 if land[0] >= hit[0] else -1.0
    plane = FlightPlane(np.array([X0[0], X0[1], 0.0]), np.array([toward, 0.0, 0.0]))
    t = r["t_impact"]
    maps = guided.evidence_maps([f for f in frames if t - 0.1 <= f[1] <= t + 0.7])
    s = guided.search_launch(maps, camera, plane, X0, t, phys, scale)
    if s is None or s.score < SHORT_TRACK_SCORE or s.v0[2] >= 0:
        return r
    d = s.v0[:2] / max(float(np.linalg.norm(s.v0[:2])), 1e-9)
    hit = s.p0[:2] - off * d
    land = simulate_until_ground(s.p0, s.v0, s.t_impact, phys, n_dense=200)["pos"][-1, :2]
    return {**r, "rough_kmh": float(s.speed0 * 3.6), "doubtful": False, "smash_like": bool(s.speed0 * 3.6 >= 120.0), "redone": True,
            "note": "続けて写ったコマが少ないので、だいたいの初速は画像から探し直しました",
            "hitter": {"x": round(float(hit[0]), 3), "y": round(float(hit[1]), 3)},
            "landing": {"x": round(float(land[0]), 3), "y": round(float(land[1]), 3)}}


def _thumbnail(frame: np.ndarray, uv: np.ndarray, scale: float, path: Path) -> None:
    img = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    pts = (uv * scale).round().astype(int)
    for k, p in enumerate(pts):
        cv2.circle(img, tuple(p), 6 if k == 0 else 4, (0, 165, 255) if k == 0 else (0, 220, 0), 2, cv2.LINE_AA)
    if len(pts) >= 2:
        cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (0, 220, 0), 1, cv2.LINE_AA)
    s = 640 / img.shape[1]
    cv2.imwrite(str(path), cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 82])


def find_candidates(o: BatchOptions, cfg: dict[str, Any],
                    progress: Callable[[str], None] = print) -> list[Candidate]:
    """動画全体からスマッシュの候補を探し、``candidates.json`` に保存する。"""
    from smash_speed.pipeline import _camera_for_video, _select_tracks

    out = Path(o.out_dir).resolve()  # GUI のサーバーは作業フォルダが違うので、保存するパスは絶対パスにする
    # 探し直しを途中で止めても、前の一覧の写真・シャトルの位置が書きかわらないように、別の所に書いて最後に入れかえる
    new = out / "_new"
    for d in (out, new):
        (d / "thumbs").mkdir(parents=True, exist_ok=True)
        (d / "det").mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    meta = probe(o.video, o.capture_fps, cfg)
    check_video(meta, progress)
    camera, _ = load_calibration(o.calib)
    camera = _camera_for_video(camera, meta)
    if not meta.has_audio and o.audio is None:
        raise AnalysisError("この動画には音声がありません。打球音から候補を探すには音声が必要です。",
                            ["音声つきで撮った動画を使うか、手順 1 で 1 本ずつ区間を選んで解析してください。"])

    # --- 打球音
    if o.audio is not None:
        x, rate = load_wav(o.audio)
    else:
        wav = out / "audio.wav"
        extract_audio(o.video, wav, cfg=cfg)
        x, rate = load_wav(wav)
    ev = cfg.get("events", {})
    ons = [(t * meta.time_scale, s) for t, s in events.audio_onsets(
        x, rate, ev.get("audio_highpass_hz", 2000.0), k_mad=ev.get("audio_k_mad", 10.0))]
    t_lo = o.start_s if o.start_s is not None else 0.0
    t_hi = o.end_s if o.end_s is not None else float(meta.timestamps[-1])
    ons = [(t, s) for t, s in ons if t_lo <= t <= t_hi]
    strong = strong_onsets(ons, o.min_strength, o.merge_s)
    progress(f"[進行] 打球音の候補 {len(strong)} 個（音の候補 {len(ons)} 個のうち強いもの）")
    t_end = float(meta.timestamps[-1])
    cands = [Candidate(id=k + 1, t_onset=round(float(t), 4), strength=round(float(s), 1),
                       start_s=round(max(0.0, t - 0.3), 3), end_s=round(min(t_end, t + 1.0), 3))
             for k, (t, s) in enumerate(strong)]
    if not cands:
        raise AnalysisError("強い打球音が見つかりませんでした。",
                            ["音声が小さい・雑音が多い動画では見つからないことがあります。手順 1 で区間を選んで解析してください。"])

    # --- 動画を 1 回だけ読み、音の前後の区間ごとに検出する
    p = BaselineParams.from_config(cfg)
    if o.roi:
        p.roi = list(o.roi)
    scale = min(1.0, p.process_width / meta.width)
    n_cand = cfg.get("detection", {}).get("n_track_candidates", 40)
    windows = {c.id: (c.t_onset - o.pre_s, c.t_onset + o.post_s) for c in cands}
    by_id = {c.id: c for c in cands}
    bufs: dict[int, list[tuple[int, float, np.ndarray]]] = {k: [] for k in windows}
    done = 0

    def finish(cid: int) -> None:
        nonlocal done
        c = by_id[cid]
        frames = bufs.pop(cid)
        done += 1
        if len(frames) < 5:
            c.status, c.note = "no_track", "区間のコマが足りません"
            return
        det = detect_frames(iter(frames), scale, p, n_tracks=n_cand, exclusive=False)
        # この打球音の直後（1 コマ + 20 ms 前〜0.2 s 後）に始まる軌道だけから選ぶ（飛んできたシャトルなど、
        # 打つ前から続く長い軌道を選ばないように。最初のコマはラケットの残像のこともあるので少し前まで含める）
        vis = det[det.visible == 1]
        lead = 1.0 / meta.capture_fps + 0.02
        starts = vis.groupby("track_id").timestamp.min()
        ok_ids = starts[(starts >= c.t_onset - lead) & (starts <= c.t_onset + 0.2)].index
        # 打つ人の位置が分からないので、打球音の直後に始まる上位 3 本の軌道それぞれで大まかに推定し、
        # 打点がコートの中・ありえる速さ・画像上のずれが小さいものを選ぶ
        pool = vis[vis.track_id.isin(ok_ids)]
        tried = []
        for _ in range(3):
            out_tr, _ = _select_tracks(pool, [(c.t_onset, c.strength)], None, float(meta.width), lead_s=lead)
            if len(out_tr) < 4 or "track_id" not in out_tr or out_tr.track_id.nunique() != 1:
                break
            t0 = float(out_tr.timestamp.min())
            if c.t_onset - lead <= t0 <= c.t_onset + 0.2:
                r = rough_estimate(out_tr.timestamp.to_numpy(), out_tr[["x_px", "y_px"]].to_numpy(), c.t_onset, camera, cfg)
                tried.append((r, out_tr))
            pool = pool[pool.track_id != out_tr.track_id.iloc[0]]

        def rank(item: tuple[dict[str, Any], pd.DataFrame]) -> tuple[int, float]:
            r = item[0]
            # fps の高い動画でも、打ってすぐに始まる軌道を優先する（ゆっくり動く別の物は、ずれが小さくても後から始まる）
            return (0 if r["status"] == "ok" and not r.get("doubtful") and not r.get("late") else 1 if r["status"] == "ok" else 2,
                    r.get("rough_rms_px") or 1e9)


        if not tried:
            c.status, c.note = "no_track", "打球音の直後に始まるシャトルの軌道が見つかりません"
        else:
            r, out_tr = min(tried, key=rank)
            r = _trimmed_estimate(r, out_tr.timestamp.to_numpy(), out_tr[["x_px", "y_px"]].to_numpy(), c.t_onset, camera, cfg)
            r = _short_track_estimate(r, frames, scale, camera, cfg)
            r.pop("late", None)       # 軌道を選ぶときだけに使う
            for k, v in r.items():
                setattr(c, k, v)
            # 詳しい解析では、サムネイルに描いたのと同じ軌道（ここで選んだ軌道）だけを使う
            # （打つ人の位置が変わると、検出の全候補から別の軌道が選ばれてしまうことがあるため）
            rel = f"det/{c.label}.csv"
            out_tr.to_csv(new / rel, index=False)
            rel_all = f"det/{c.label}_all.csv"
            det.to_csv(new / rel_all, index=False)
            written.extend([rel, rel_all])
            c.detections = rel
            # サムネイル：打った 2 コマ後の画像に、使ったシャトルの位置を描く
            idx = {i: g for i, _, g in frames}
            f_show = int(out_tr.frame.iloc[min(2, len(out_tr) - 1)])
            if f_show in idx:
                rel_t = f"thumbs/{c.label}.jpg"
                _thumbnail(idx[f_show], out_tr[["x_px", "y_px"]].to_numpy(), scale, new / rel_t)
                c.thumb = rel_t
                written.append(rel_t)
        msg = f"{c.rough_kmh:.0f} km/h" if c.rough_kmh is not None else c.note
        progress(f"[進行] {done}/{len(cands)}  {c.t_onset:7.2f} s  {msg}")

    t_first = min(a for a, _ in windows.values())
    t_last = max(b for _, b in windows.values())
    for i, t, g in stream_gray(meta, int(round(meta.width * scale)), cfg, max(0.0, t_first - 0.1), t_last + 0.1):
        for cid, (a, b) in list(windows.items()):
            if a <= t <= b:
                bufs[cid].append((i, t, g))
            elif t > b:
                windows.pop(cid)
                finish(cid)
    for cid in list(windows):
        finish(cid)

    info: dict[str, Any] = {"players": None}  # 探し直したとき、前の回の要約を残さない
    if o.players:
        info["players"] = players_step(replace(o, out_dir=new), cfg, meta, camera, cands, progress=progress)

    ranked = select_candidates(cands, o.n_select)
    for rel in written:
        if (new / rel).exists():
            os.replace(new / rel, out / rel)
    save_candidates(out, cands, {"video": str(Path(o.video).resolve()), "calib": str(Path(o.calib).resolve()),
                                 "capture_fps": o.capture_fps,
                                 "n_onsets": len(ons), "fps": meta.capture_fps, "roi": o.roi,
                                 "audio": str(Path(o.audio).resolve()) if o.audio else None, **info})
    n_ok = sum(c.status == "ok" for c in cands)
    progress(f"[進行] 完了：候補 {len(cands)} 個のうち、シャトルの軌道が見つかったもの {n_ok} 個"
             f"（スマッシュらしいもの {len(ranked)} 個）")
    return cands


SHUTTLE_POINTS = 2         # 打った側を決めるのに使う、打った直後のシャトルの点の数（速いスマッシュは 0.1 秒で 9 m 進み、
                           # 相手の近くまで行くので、最初の数点だけにする）
SHUTTLE_SIDE_MARGIN = 0.3  # 両側の選手の枠からシャトルまでの距離（枠の高さが単位）がこれ以上違えば、近い方を打った側にする


def shuttle_side(players: Any, track: pd.DataFrame | None, t_hit: float, n_points: int = SHUTTLE_POINTS,
                 margin: float = SHUTTLE_SIDE_MARGIN, lead_s: float = 0.1, max_after_s: float = 0.2) -> str:
    """打った直後のシャトルの画像の位置（``t_hit - lead_s`` 以降の最初の ``n_points`` 点。打った時刻が打球音の時刻なら
    音の遅れの分だけ遅いので少し前から）に、枠が近い方の選手の側（h | o）。決められなければ ""。

    距離は ``hits.player_reach``（その選手の枠の高さが単位。枠の中なら 0）。両側の選手が測れて、近い方が
    ``margin`` 以上近いときだけ決める（ネットの近くの球など、両側から同じくらいの所は決めない）。
    最初の点が ``t_hit + max_after_s`` より後なら決めない（打った所が見えていない）。
    """
    from smash_speed.hits import Hit, player_reach

    if track is None or players is None or players.empty or track.empty:
        return ""
    det = track[track["timestamp"] >= t_hit - lead_s].sort_values("timestamp").head(n_points)
    if det.empty or float(det["timestamp"].iloc[0]) > t_hit + max_after_s:
        return ""
    t0, t1 = float(det["timestamp"].iloc[0]), float(det["timestamp"].iloc[-1])
    r = player_reach([Hit(0.5 * (t0 + t1))], det, players, 0.5 * (t1 - t0) + 1e-6)[0]
    if "h" not in r or "o" not in r or abs(r["h"] - r["o"]) < margin:
        return ""
    return "h" if r["h"] < r["o"] else "o"


def _candidate_track(c: Candidate, det_dir: Path | None, shuttle: dict[int, pd.DataFrame] | None
                     ) -> pd.DataFrame | None:
    if shuttle is not None and c.id in shuttle:
        return shuttle[c.id]
    if det_dir is not None and c.detections and (Path(det_dir) / c.detections).exists():
        return pd.read_csv(Path(det_dir) / c.detections)
    return None


def candidate_hitters(cands: list[Candidate], meta: VideoMeta, camera: Camera, cfg: dict[str, Any],
                      detector: Any, o_players: Any = None, window_s: float = 1.0,
                      progress: Callable[[str], None] = print, notes: dict[int, str] | None = None,
                      det_dir: Path | None = None, shuttle: dict[int, pd.DataFrame] | None = None) -> int:
    """軌道が見つかった候補ごとに、打った時刻の前後 ``window_s`` だけ選手を検出・追跡し、
    打つ人の足元の初めの値を選手の足元にする。置き換えた数を返す。

    打った側は、打った直後のシャトルの画像の位置に枠が近い選手の側（``shuttle_side``。候補の軌道は
    ``shuttle``（候補の番号ごとの検出）か ``det_dir`` の ``Candidate.detections``）。決められなければ、
    大まかな推定の打点（``hitter``）の側（推定の側が逆だと逆の選手を選ぶ。IMG_5109 4.34 s）。
    その側の中では打点に近い選手（ダブルス）。選手の位置が足りない・ダブルスで
    どちらか決められない候補は、大まかな推定のまま残す（``notes`` を渡すと、候補の番号ごとに理由を入れる）。
    確認済みの候補は変えない。``detector`` は ``players.PersonDetector``（``detect(img)`` で枠を返すもの）。
    """
    from smash_speed.hitter import HitterOptions, hitter_at
    from smash_speed.shots import side_of
    from smash_speed.players import PlayerOptions, detect_in_windows, track_between

    po = o_players or PlayerOptions()
    todo = [c for c in cands if c.status == "ok" and c.hitter and not c.confirmed]
    if not todo:
        return 0
    windows = {c.id: (c.t_onset - window_s, c.t_onset + window_s) for c in todo}
    # 区間が重なる候補（速い打ち合い）もあるので、検出はコマごとに 1 回だけにして、候補ごとに選び直す
    people, frame_t = detect_in_windows(meta, camera, detector, list(windows.values()), cfg, po)
    n = 0
    for c in todo:
        pl = track_between(people, frame_t, *windows[c.id], camera, cfg, po)
        t_hit = c.t_impact if c.t_impact is not None else c.t_onset
        side = shuttle_side(pl, _candidate_track(c, det_dir, shuttle), t_hit)
        e = hitter_at(pl, t_hit, side, (c.hitter["x"], c.hitter["y"]))
        if e is None or e.ambiguous:
            if notes is not None:
                notes[c.id] = _no_hitter_note(pl, t_hit, side or side_of(c.hitter["x"]), e, HitterOptions())
            continue
        c.hitter_rough = dict(c.hitter)
        c.hitter = {"x": round(e.x, 3), "y": round(e.y, 3)}
        c.hitter_source = "players"
        n += 1
    progress(f"[進行] 選手の位置から打つ人の足元を入れた候補 {n}/{len(todo)} 個")
    return n


def _no_hitter_note(players: Any, t_hit: float, side: str, e: Any, o: Any) -> str:
    """``candidate_hitters`` で足元を入れなかった理由（記録用の短い文）。"""
    if e is not None and e.ambiguous:
        return "同じ側に 2 人いて、どちらが打ったか決められない"
    if players is None or players.empty:
        return "前後の区間で選手が見つからない"
    near = players[((players["t"] - t_hit).abs() <= o.window_s) & (players["side"] == side)]
    ok = near[["x", "y"]].notna().all(axis=1)
    if not ok.any():
        return f"打った時刻の前後 {o.window_s:g} 秒に、打った側の選手の足元がない"
    return (f"打った時刻の前後 {o.window_s:g} 秒の打った側の足元が {int(ok.sum())} コマで、"
            f"揺れ（{o.spread_m:g} m より離れたもの）を外すと {o.min_frames} コマ残らない")


def players_step(o: BatchOptions, cfg: dict[str, Any], meta: VideoMeta, camera: Camera, cands: list[Candidate],
                 progress: Callable[[str], None] = print) -> dict[str, Any]:
    """``candidate_hitters`` を動かし、``candidates.json`` の ``info`` に入れる要約を返す。

    候補探しは選手がいなくても終えられるので、モデルが取れない・動かないときは止めず、``error`` に理由を残す。
    """
    from smash_speed.players import PersonDetector, PlayerOptions, ensure_model

    progress("[進行] 打つ人の足元を選手の位置から探しています")
    po = PlayerOptions()
    try:
        detector = PersonDetector(ensure_model(po.model, progress=progress), po.min_score, po.nms_iou)
        n = candidate_hitters(cands, meta, camera, cfg, detector, po, o.player_window_s, progress, det_dir=o.out_dir)
    except Exception as e:  # noqa: BLE001  （モデルの取得の失敗・onnxruntime の失敗など）
        progress(f"[注意] 選手の位置から打つ人の足元は入れられませんでした：{e}")
        return {"error": str(e)}
    return {"n_hitters": n, "window_s": o.player_window_s}


# =============================================================================
# 保存・読み込み・詳しい解析
# =============================================================================
def _num(v: Any) -> float | None:
    """JSON に書けない NaN・無限大は None にする（ブラウザの JSON.parse が読めないため）。"""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def save_candidates(out_dir: Path, cands: list[Candidate], info: dict[str, Any] | None = None) -> None:
    path = Path(out_dir) / CANDIDATES_FILE
    old = json.loads(path.read_text(encoding="utf-8")).get("info", {}) if path.exists() else {}
    rows = []
    for c in cands:
        d = asdict(c)
        for k in ("rough_kmh", "rough_rms_px", "t_impact"):
            d[k] = _num(d[k]) if d[k] is not None else None
        rows.append(d)
    data = {"info": {**old, **(info or {})}, "candidates": rows}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def load_candidates(out_dir: Path) -> tuple[list[Candidate], dict[str, Any]]:
    data = json.loads((Path(out_dir) / CANDIDATES_FILE).read_text(encoding="utf-8"))
    return [Candidate(**c) for c in data["candidates"]], data.get("info", {})


def _save_result(out_dir: Path, c: Candidate) -> None:
    """1 個の結果だけを書き足す。解析の間に画面で直した、ほかの候補の印・位置は消さない。"""
    cands, _ = load_candidates(out_dir)
    cur = next(x for x in cands if x.id == c.id)
    cur.result = c.result
    if (cur.hitter, cur.landing) != (c.hitter, c.landing):
        cur.result = {**(c.result or {}), "stale": True}       # 解析の間に位置が変わった：この結果は直す前の値
    save_candidates(out_dir, cands)


def analyze_selected(out_dir: Path, cfg: dict[str, Any], ids: list[int] | None = None,
                     overlay: bool = True, progress: Callable[[str], None] = print) -> list[Candidate]:
    """選んだ候補を、確認した打つ人・着地点で詳しく解析し、結果を ``candidates.json``・``ranking.csv``・``shots.csv`` に書く。"""
    from smash_speed.pipeline import AnalyzeOptions, analyze

    out_dir = Path(out_dir).resolve()
    cands, info = load_candidates(out_dir)
    todo = [c for c in cands if (c.id in ids if ids else c.selected) and c.status == "ok"]
    if not todo:
        raise AnalysisError("詳しく解析する候補が選ばれていません。", ["候補の一覧で「詳しく解析する」に印をつけてください。"])
    for k, cid in enumerate([c.id for c in todo], 1):
        c = next(x for x in load_candidates(out_dir)[0] if x.id == cid)     # 解析の間に画面で直した値を使う
        progress(f"[進行] {k}/{len(todo)}  {c.t_onset:.2f} s を解析しています")
        if not (c.hitter and c.landing):
            c.result = {"error": "打つ人・着地点がありません"}
            _save_result(out_dir, c)
            continue
        def run(detections: Path | None) -> dict[str, Any]:
            o = AnalyzeOptions(video=Path(info["video"]), calib=Path(info["calib"]), out_dir=out_dir / c.label,
                               capture_fps=info.get("capture_fps"), start_s=c.start_s, end_s=c.end_s,
                               detections=detections,
                               audio_path=Path(info["audio"]) if info.get("audio") else None,
                               hitter_xy=(c.hitter["x"], c.hitter["y"]), landing_xy=(c.landing["x"], c.landing["y"]),
                               overlay=overlay, force=True, name=c.label)
            return analyze(o, cfg)

        try:
            # 1 本ずつの解析と同じく、その区間で検出し直す（打点から出る軌道の探索・漏れたコマの探し直しが働き、
            # 使えるコマが増える）。うまくいかない・ずれが大きいときだけ、①で見つけた軌道を使う
            stage1 = out_dir / c.detections if c.detections else None
            row, first_err = None, None
            try:
                row = run(None)
            except AnalysisError as e:
                first_err = e
            if stage1 is not None and (row is None or not np.isfinite(row["rms_px"]) or row["rms_px"] > 5.0):
                try:
                    alt = run(stage1)
                    if row is None or alt["rms_px"] < row["rms_px"]:
                        row = alt
                    else:  # 検出し直した方がよかったので、その結果を出力先に書き直す
                        row = run(None)
                except AnalysisError:
                    if row is None:
                        raise first_err
            if row is None:
                raise first_err
            c.result = {"kmh": _num(row["speed_initial_kmh"]), "ci_low_kmh": _num(row["speed_initial_ci_low_kmh"]),
                        "ci_high_kmh": _num(row["speed_initial_ci_high_kmh"]), "rms_px": _num(row["rms_px"]),
                        "same_low_kmh": _num(row.get("same_video_ci_low_kmh")), "same_high_kmh": _num(row.get("same_video_ci_high_kmh")),
                        "n_frames": int(row["n_frames_used"]), "impact_method": row["impact_method"],
                        "confirmed": c.confirmed, "dir": str(out_dir / c.label)}
            progress(f"[進行] {c.t_onset:.2f} s → {row['speed_initial_kmh']:.1f} km/h")
        except AnalysisError as e:
            c.result = {"error": e.message, "hints": e.hints}
            progress(f"[進行] {c.t_onset:.2f} s → 解析できませんでした（{e.message}）")
        _save_result(out_dir, c)
    cands, _ = load_candidates(out_dir)
    write_ranking(out_dir, cands)
    from smash_speed.shots import export_batch
    export_batch(out_dir, PhysicsParams.from_config(cfg))  # ショットの形（shots.csv）でも書き出す
    return cands


def write_ranking(out_dir: Path, cands: list[Candidate]) -> pd.DataFrame:
    rows = [{"rank": 0, "id": c.id, "t_onset_s": c.t_onset, "speed_initial_kmh": c.result["kmh"],
             "ci_low_kmh": c.result.get("ci_low_kmh"), "ci_high_kmh": c.result.get("ci_high_kmh"),
             "rms_px": c.result.get("rms_px"), "n_frames": c.result.get("n_frames"),
             "rough_kmh": c.rough_kmh, "confirmed": c.confirmed, "dir": c.result.get("dir")}
            for c in cands if c.result and "kmh" in c.result]
    df = pd.DataFrame(rows, columns=["rank", "id", "t_onset_s", "speed_initial_kmh", "ci_low_kmh", "ci_high_kmh",
                                     "rms_px", "n_frames", "rough_kmh", "confirmed", "dir"])
    df["plausible"] = df["speed_initial_kmh"] <= MAX_PLAUSIBLE_KMH
    df = df.sort_values(["plausible", "speed_initial_kmh"], ascending=[False, False]).reset_index(drop=True)
    df["rank"] = np.where(df["plausible"], np.arange(1, len(df) + 1), 0)  # ありえない速さは順位なし（0）
    df.to_csv(Path(out_dir) / "ranking.csv", index=False, encoding="utf-8-sig")
    return df
