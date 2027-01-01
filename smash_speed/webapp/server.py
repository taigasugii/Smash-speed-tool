"""smash-speed の Web アプリ（ローカル専用）。

``smash-speed-gui.bat`` から起動すると、この PC の中だけで動くサーバー（127.0.0.1）を立ち上げ、ブラウザで画面を開く。
動画はこの PC から外に出ない。重い処理（解析・検証など）は ``smash-speed`` コマンドを裏で実行し、その出力を画面に流す。
"""

from __future__ import annotations

import copy
import http.client
import io
import ipaddress
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import unicodedata
import uuid
import webbrowser
import zipfile
import zlib
from collections import OrderedDict
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, unquote, urlsplit

import cv2
import numpy as np
import pandas as pd
from flask import Flask, abort, jsonify, make_response, request, send_file, send_from_directory

from smash_speed.calibration import calibrate, landmark_table, load_calibration, save_calibration
from smash_speed.calibration.io import (accept_provisional, agent_calibration_path, calib_hints, frame_time_for, human_calibration_path)
from smash_speed.calibration.solve import net_top_curve
from smash_speed.camera import Camera
from smash_speed.config import PROJECT_ROOT, load_config
from smash_speed.court import court_segments
from smash_speed.errors import AnalysisError
from smash_speed.geometry import floor_point
from smash_speed.safe_file import write_text
from smash_speed.video_io import VideoMeta, probe, seek_read
from smash_speed.video_queue import output_name
from smash_speed.webapp import agent, explain, form_api, keep, label_api
from smash_speed.webapp.remote import CONFIG_FILE as _REMOTE_CONFIG
from smash_speed.webapp.remote import REMOTE

RUN_ID = uuid.uuid4().hex[:10]    # アプリを開くたびに変わる。前から開いていた画面が、開き直されたことに気付くため
APP_ID = "smash-speed-web"
REMOTE_CONFIG_NAME = _REMOTE_CONFIG.name.lower()   # 合言葉のファイルの名前（/file では返さない）
STATIC = Path(__file__).parent / "static"
STATE_FILE = PROJECT_ROOT / "outputs" / "web_state.json"
DEFAULT_PORT = 8765

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 ** 3        # スマホから送る動画（240fps の長い動画は数 GB になる）
REMOTE.install(app)
agent.install(app)
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi"}


# =============================================================================
# 状態
# =============================================================================
class Session:
    """開いている動画・カメラ・設定。1人で使う前提なので、プロセスに1つだけ持つ。"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.save_lock = threading.Lock()
        self.meta: VideoMeta | None = None
        self.cap: cv2.VideoCapture | None = None
        self.pos = -1
        self.cache: OrderedDict[tuple[int, int], bytes] = OrderedDict()
        self.camera: Camera | None = None
        self.background: Background | None = None   # 人を消した画像（コート合わせの画面）
        self.state: dict[str, Any] = {"out_root": str(PROJECT_ROOT / "outputs")}
        self.last_ping = 0.0
        self.left = False              # 画面を閉じた合図が来ている
        if STATE_FILE.exists():
            try:
                self.state.update(json.loads(STATE_FILE.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                pass

    def save(self) -> None:
        with self.save_lock:
            write_text(STATE_FILE, json.dumps(self.state, ensure_ascii=False, indent=1))

    def cfg(self) -> dict[str, Any]:
        p = self.state.get("config")
        return load_config(p if p and Path(p).exists() else None)


S = Session()


# =============================================================================
# 裏で動かすコマンド
# =============================================================================
class Task:
    def __init__(self, title: str, commands: list[list[str]], keep_going: bool = False, keep: Path | None = None,
                 on_end: Callable[[str], None] | None = None, keep_each: dict[int, Path] | None = None):
        self.id = uuid.uuid4().hex[:10]
        self.title = title
        self.commands = commands
        self.keep_going = keep_going   # 真なら、失敗したコマンドがあっても次へ進む（まとめて解析。最後は failed）
        self.keep = keep               # 解析し直す出力先。止まった・失敗したら前の結果に戻す（``keep``）
        self.keep_each = keep_each or {}   # 同じことを、まとめて解析の 1 つのコマンド（番号）だけで行う
        self.video: str | None = None  # どの動画の処理か（結果を、その動画だけに付けるため）
        self.on_end = on_end           # 終わったとき（画面が閉じていても）にすること。引数は status
        self.lines: list[str] = []
        self.status = "running"   # running | done | failed | cancelled
        self.proc: subprocess.Popen | None = None
        self.cancelled = False
        self.started = time.monotonic()
        self.ended: float | None = None
        # まとめて解析の進み具合（「▶ 動画の名前」の行で 1 本進む）
        self.n_items = sum(1 for c in commands if c[1:2] == ["-c"])
        self.item, self.item_name = 0, ""
        self.item_t: list[float] = []  # 1 本ずつの始めた時刻
        self.est_s: list[float] = []   # かかる時間の目安 [s]。まとめて解析では 1 本ずつ。分からなければ空
        self.problems: list[str] = []  # うまくいかなかった動画と理由（まとめて解析）
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        status = "failed"
        awake = bool(S.state.get("keep_awake")) and _stay_awake(True)
        try:
            if self.keep is not None:
                keep.keep(self.keep)
            status = self._run_commands()
            if self.keep is not None:
                if status == "done":
                    keep.drop(self.keep)
                else:
                    keep.restore(self.keep)
                    self.lines.append("解析し直す前の結果に戻しました。")
        except PermissionError:          # 表を Excel などで開いたまま。写しは残るので、次に結果を見るときに戻す
            self.lines.append("ほかのアプリで開いているファイルがあり、前の結果をまだ戻せていません。閉じてから、結果の画面を開き直してください。")
            status = "failed" if status == "done" else status
        except (OSError, zipfile.BadZipFile) as e:
            self.lines.append(f"前の結果の写しを扱えませんでした: {e}")
            status = "failed" if status == "done" else status
        finally:
            if awake:
                _stay_awake(False)
            self.ended = time.monotonic()
            if self.on_end is not None:
                try:
                    self.on_end(status)
                except Exception as e:  # noqa: BLE001  後始末でつまずいても、終わったことは伝える
                    self.lines.append(f"（終わった後の記録ができませんでした: {e}）")
            self.status = status       # 前の結果に戻し終えてから「終わった」にする

    def _run_commands(self) -> str:
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        failed = False
        for i, cmd in enumerate(self.commands):
            if self.cancelled:
                break
            kept = self.keep_each.get(i)
            if kept is not None:
                keep.keep(kept)
            if cmd[1:3] == ["-m", "smash_speed.cli"]:
                self.lines.append("$ smash-speed " + " ".join(cmd[3:]))
            elif cmd[1:2] == ["-m"]:
                self.lines.append("$ python -m " + " ".join(cmd[2:]))
            n0 = len(self.lines)
            try:
                self.proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                             env=env, creationflags=flags, start_new_session=os.name != "nt",
                                             text=True, encoding="utf-8", errors="replace")
            except OSError as e:
                self.lines.append(f"起動できませんでした: {e}")
                return "failed"
            if self.cancelled:          # 始めるのと同時に「中止」が押された
                _kill_tree(self.proc)
            for line in self.proc.stdout:
                self.lines.append(line.rstrip("\n"))
                if self.n_items and line.startswith("▶ "):
                    self.item_t.append(time.monotonic())
                    self.item, self.item_name = self.item + 1, line[2:].strip()
            code = self.proc.wait()
            if kept is not None:
                self._keep_or_restore(kept, code == 0)
            if code != 0:
                if self.keep_going and not self.cancelled:
                    failed = True
                    why = explain.failure(self.lines[n0:])
                    self.problems.append(f"{self.item_name}：{why['message']}" + (why["hints"][0] if why["hints"] else ""))
                    self.lines.append("（失敗しました。次へ進みます）")
                    continue
                return "cancelled" if self.cancelled else "failed"
        return "cancelled" if self.cancelled else ("failed" if failed else "done")

    def _keep_or_restore(self, d: Path, finished: bool) -> None:
        """まとめて解析の 1 本の解析し直しが終わった後：前の結果の写しを消すか、前の結果に戻す（だめでも、次の動画へ進む）。"""
        try:
            if finished:
                keep.drop(d)
            else:
                keep.restore(d)
                self.lines.append("この動画は、解析し直す前の結果に戻しました。")
        except (OSError, zipfile.BadZipFile) as e:       # 写しは残るので、次に結果を見るときに片付ける
            self.lines.append(f"前の結果の写しを扱えませんでした: {e}")

    def cancel(self) -> None:
        self.cancelled = True
        if self.proc and self.proc.poll() is None:
            _kill_tree(self.proc)

    def left_s(self, now: float | None = None) -> float | None:
        """残り時間の目安 [s]。まとめて解析では、終わった動画の「実際 ÷ 目安」で残りを直す。目安がなければ None。"""
        if self.status != "running" or not self.est_s:
            return None
        now = time.monotonic() if now is None else now
        if not self.n_items:
            return max(0.0, self.est_s[0] - (now - self.started))
        t, k = list(self.item_t), len(self.item_t)
        if not k:
            return sum(self.est_s)
        done = sum(self.est_s[:k - 1])
        r = (t[-1] - t[0]) / done if done > 0 else 1.0
        return max(0.0, r * self.est_s[k - 1] - (now - t[-1])) + r * sum(self.est_s[k:])

    def info(self) -> dict[str, Any]:
        """画面に出す進み具合（ログの行は除く）。"""
        left = self.left_s()
        return {"id": self.id, "title": self.title, "status": self.status,
                "elapsed_s": round((self.ended or time.monotonic()) - self.started, 1),
                "item": self.item, "n_items": self.n_items, "item_name": self.item_name,
                "left_s": None if left is None else round(left),
                "why": self._why() if self.status == "failed" else None}

    def _why(self) -> dict[str, Any]:
        if self.problems:
            return {"message": f"うまくいかなかった所が {len(self.problems)} つあります。ほかの動画は最後まで進みました。",
                    "hints": self.problems}
        return explain.failure(self.lines)


def _stay_awake(on: bool) -> bool:
    """この処理が動いている間だけ、PC が自動でスリープに入らないよう Windows に頼む（電源の設定は変えない。動画の再生アプリと同じ頼み方）。

    頼みは、頼んだスレッドが終わる・アプリが落ちると、Windows が取り消す。画面は消えてよい。
    """
    if os.name != "nt":
        return False
    import ctypes

    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    f = ctypes.windll.kernel32.SetThreadExecutionState
    f.argtypes, f.restype = [ctypes.c_uint], ctypes.c_uint
    return bool(f(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)))


def _kill_tree(proc: subprocess.Popen) -> None:
    """コマンドを、そこから始まった計算用のプロセスごと止める。

    コマンドだけを止めると、計算用のプロセスが残って CPU を使い続け、出力の口も開いたままなので「中止」が終わらない。
    """
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=10,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
    except (OSError, subprocess.TimeoutExpired):
        pass
    if proc.poll() is None:
        proc.terminate()


TASKS: dict[str, Task] = {}
_START_LOCK = threading.Lock()


ONE_SMASH_MAX_S = 20.0    # 「スマッシュ 1 本」の区間の上限 [s]。撮影 fps を入れていないスロー動画（8 倍に伸びる）でも 1 本は入る


class TaskBusy(Exception):
    """ほかの処理が動いている（2 つの画面から同時に始めようとしたときなど）。"""


def python_exe() -> str:
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        return str(exe.parent / "python.exe")
    return str(exe)


def cli(*args: Any) -> list[str]:
    """``smash-speed`` のサブコマンドを実行するコマンド列（上書き設定があれば付ける）。"""
    cmd = [python_exe(), "-m", "smash_speed.cli"]
    if S.state.get("config"):
        cmd += ["--config", S.state["config"]]
    return cmd + [str(a) for a in args]


def _file_name(name: str) -> str:
    """画面で付けた名前を、フォルダの名前に使える形にする（使えない字は ``_``。使える字が残らなければ空）。"""
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", str(name)).strip(" .")[:100].rstrip(" .")
    if re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", name):       # Windows が使う名前
        name = f"_{name}"
    return name if name.strip("_") else ""


def _result_dir(root: Path, name: str, video: str, start: float, end: float) -> Path:
    """スマッシュ 1 本の解析の置き場所。同じ名前の別のスマッシュ・別の種類の結果があれば、``名前 (2)`` のように番号を付ける。"""
    for k in range(1, 1000):
        d = root / (name if k == 1 else f"{name} ({k})")
        if not d.exists() or (d.is_dir() and not any(d.iterdir())):
            return d
        r = _row(d / "result.csv") if (d / "result.csv").exists() else None
        if r is None:
            if (d / "video_meta.json").exists() and not (d / "shot_list.json").exists():     # 途中で止まった解析
                return d
            continue
        t = r.get("t_impact_s")
        if Path(str(r.get("video") or "")).name == Path(video).name and (t is None or start - 0.3 <= t <= end + 0.3):
            return d
    return root / f"{name} {time.strftime('%Y%m%d_%H%M%S')}"


def start_task(title: str, commands: list[list[str]], keep_going: bool = False, keep: Path | None = None,
               on_end: Callable[[str], None] | None = None, keep_each: dict[int, Path] | None = None) -> Task:
    with _START_LOCK:           # 確かめてから始めるまでの間に、別の画面から始められないようにする
        if busy():
            raise TaskBusy
        t = Task(title, commands, keep_going, keep, on_end, keep_each)
        TASKS[t.id] = t
    return t


def _redo(d: str | Path, done: str) -> dict[str, Any]:
    """``d`` に終わった結果（``done`` のファイル）があれば、止めたときに戻せるようにする ``start_task`` の引数。"""
    return {"keep": Path(d)} if (Path(d) / done).exists() else {}


def _settled(d: str | Path, last_file: str) -> None:
    """結果を読む前に、アプリごと落ちて途中になった解析し直しがあれば、前の結果に戻す。"""
    if not busy():
        keep.settle(d, last_file)


def running_task() -> Task | None:
    return next((t for t in reversed(list(TASKS.values())) if t.status == "running"), None)


def busy() -> bool:
    return running_task() is not None


# =============================================================================
# 共通
# =============================================================================
BUSY_MESSAGE = "ほかの処理が実行中です。終わるまで待つか、画面の下の「中止」を押してください。"


def ok(**kw: Any):
    return jsonify({"ok": True, **kw})


def err(msg: str, code: int = 400):
    return jsonify({"ok": False, "error": msg}), code


def body() -> dict[str, Any]:
    return request.get_json(silent=True) or {}


def _clean_path(s: Any) -> Any:
    """貼り付けた場所の前後の空白と引用符を取る（エクスプローラーの「パスのコピー」は ``"…"`` になる）。"""
    return s.strip().strip('"').strip() if isinstance(s, str) and '"' in s else s


def _number(s: Any) -> float | None:
    """画面で入れた数（全角・``240fps`` のような単位つきも読む）。空なら None、読めなければ ``ValueError``。"""
    t = unicodedata.normalize("NFKC", str("" if s is None else s)).strip()
    if not t:
        return None
    m = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*(?:fps|秒|s)?", t, re.IGNORECASE)
    if not m:
        raise ValueError(t)
    return float(m[1])


def out_problem() -> str | None:
    """結果の保存先が使えない理由（外付けのドライブを外したなど）。使えれば None。"""
    root = out_root()
    p = next((q for q in (root, *root.parents) if q.exists()), None)
    if p is None or not p.is_dir():
        return (f"結果の保存先（{root}）が見つかりません。外付けのドライブなら、つないでください。"
                "場所を変えたときは、「設定」で保存先を選び直してください。")
    return None


@app.errorhandler(Exception)
def _unexpected(e: Exception):
    """思わぬ失敗も、API では画面が読める形（JSON）で返す（HTML の 500 だと、画面は何も出さずに止まる）。"""
    from werkzeug.exceptions import HTTPException

    if isinstance(e, HTTPException):
        return e
    if isinstance(e, TaskBusy):
        return err(BUSY_MESSAGE, 409)
    app.logger.exception("%s で失敗しました", request.path)
    if request.path.startswith("/api/"):
        c = explain.cause(f"{type(e).__name__}: {e}") if isinstance(e, (OSError, MemoryError)) else None
        return err(" ".join(c) if c else f"思わぬ失敗がありました（{type(e).__name__}: {e}）", 500)
    return "Internal Server Error", 500


def _own_host(host: str) -> bool:
    """このアプリを開くときの番地か（この PC・番号の番地・Tailscale の名前）。

    別のサイトが自分の名前をこの PC に向けると、同じサイトのふりをして結果を読めてしまうので、知らない名前は断る。
    """
    name = (urlsplit(f"//{host}").hostname or "").rstrip(".")
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return "." not in name or name.endswith((".ts.net", ".localhost"))


@app.before_request
def _own_pages_only():
    """アプリ自身の画面からの操作だけを受ける（同じブラウザで開いた別のサイトから、解析や削除をさせない）。"""
    origin = request.headers.get("Origin")
    try:
        mine = _own_host(request.host) and (request.method in ("GET", "HEAD") or not origin or urlsplit(origin).netloc == request.host)
    except ValueError:           # 番地の形をしていない
        mine = False
    if mine and (request.method in ("GET", "HEAD") or request.headers.get("Sec-Fetch-Site", "same-origin") in ("same-origin", "none")):
        return None
    return jsonify({"ok": False, "error": "このアプリの画面からの操作ではないため、断りました。"}), 403


# 開いている動画と関係のない操作（画面の動画が古くても断らない）
ANY_VIDEO = ("/api/video", "/api/open", "/api/pick", "/api/upload", "/api/task", "/api/storage", "/api/shutdown", "/api/agent", "/api/history",
             "/api/run/queue")


@app.before_request
def _same_video():
    """画面が見ている動画（``X-Video``）と、アプリが開いている動画が違うときは、保存も解析も断る。

    アプリが持つ動画は 1 つだけなので、別のタブやスマホで動画を変えると、前の画面からの保存が別の動画に付いてしまう。
    """
    seen = request.headers.get("X-Video")
    if request.method != "POST" or not seen or S.meta is None or request.path.startswith(ANY_VIDEO):
        return None
    if unquote(seen) == S.meta.path:
        return None
    return jsonify({"ok": False, "video_changed": S.meta.path,
                    "error": "別の画面で動画が変わったため、保存も実行もしていません。"}), 409


def video_args() -> list[str]:
    a = ["--video", S.state["video"]]
    if S.state.get("capture_fps"):
        a += ["--capture-fps", str(S.state["capture_fps"])]
    return a


def out_root() -> Path:
    return Path(S.state.get("out_root") or PROJECT_ROOT / "outputs")


def _name() -> str:
    """開いている動画の出力に使う名前（ふつうは動画の名前。同じ名前の別の動画の出力があれば番号が付く）。"""
    return output_name(S.state["video"], out_root())


def _video_tag(m: VideoMeta) -> str:
    """開いている動画の印。コマの画像の番地に付けて、ブラウザが前の動画の同じ番号のコマを使い回さないようにする。"""
    try:
        st = Path(m.path).stat()
        return f"{zlib.crc32(f'{m.path}|{st.st_size}|{st.st_mtime_ns}'.encode()):08x}"
    except OSError:
        return f"{zlib.crc32(m.path.encode()):08x}"


def meta_dict(m: VideoMeta) -> dict[str, Any]:
    return {"tag": _video_tag(m), "path": m.path, "name": Path(m.path).name, "width": m.width, "height": m.height,
            "fps": m.fps_meta, "capture_fps": m.capture_fps, "slow": m.time_scale != 1.0,
            "n_frames": m.n_frames, "duration": float(m.timestamps[-1]), "vfr": m.is_vfr,
            "has_audio": m.has_audio, "warnings": m.warnings, "timestamps": [round(float(t), 5) for t in m.timestamps]}


def load_camera() -> dict[str, Any] | None:
    """保存済みのキャリブレーションを読み、動画のサイズに合わせる。"""
    S.camera = None
    p = S.state.get("calib")
    if not p or not Path(p).exists() or S.meta is None:
        return None
    from smash_speed.pipeline import _camera_for_video
    try:
        cam, data = load_calibration(p)
    except (OSError, ValueError, KeyError, TypeError):   # 壊れたファイル。動画は開けるようにして、合わせ直してもらう
        return {"error": "保存したコート合わせのファイルが壊れています。もう一度合わせて保存してください"}
    try:
        S.camera = _camera_for_video(cam, S.meta)
    except (ValueError, AnalysisError):
        return {"error": "この動画とキャリブレーションの画像サイズが合いません"}
    pts = data.get("points", [])
    k = S.meta.width / cam.width
    return {"rmse_px": data.get("rmse_px"), "n_points": sum(1 for q in pts if not q.get("excluded")),
            "excluded": [q["name"] for q in pts if q.get("excluded")],
            "points": {q["name"]: [v * k for v in q["image_px"]] for q in data.get("points", [])},
            "hints": calib_hints(data, k), "accepted": data.get("source") == "agent_accepted",
            "camera_center": S.camera.center.round(2).tolist(), "warnings": data.get("warnings", []),
            "view": data.get("meta", {}).get("view")}


def project_court(cam: Camera, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """コートのラインとネットを画像に投影した折れ線（画面への重ね描き用）。"""
    out = []
    for a, b, kind in court_segments(cfg):
        s = np.linspace(0, 1, 30)[:, None]
        uv = cam.project(a + s * (b - a))
        pts = [[round(float(u), 1), round(float(v), 1)] for u, v in uv if np.isfinite(u) and np.isfinite(v)]
        if len(pts) >= 2:
            out.append({"kind": kind, "pts": pts})
    return out


# =============================================================================
# ページ・ファイル
# =============================================================================
@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/static/<path:name>")
def static_file(name: str):
    resp = send_from_directory(STATIC, name)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/file")
def file():
    """出力フォルダ・プロジェクトの中のファイルだけを返す（画像・動画・CSV）。"""
    p = Path(request.args.get("path", "")).resolve()
    roots = [out_root().resolve(), PROJECT_ROOT.resolve()]
    # 文字の並びでなくフォルダの包含で比べる（隣の smash-speed-agent などは smash-speed の中ではない）
    if not any(p.is_relative_to(r) for r in roots) or not p.is_file():
        abort(404)
    if p.name.lower() == REMOTE_CONFIG_NAME or ".git" in p.parts:   # 合言葉のファイルと Git の中身は返さない
        abort(404)
    if p.name in ("movement.svg", "landing.svg"):       # 前の版が書いた図には「h の側」と残っている
        from smash_speed.side_names import rename_in

        resp = make_response(rename_in(p.read_text(encoding="utf-8"), p.parent))
        resp.mimetype = "image/svg+xml"
        return resp
    return send_file(p, conditional=True)


@app.get("/api/ping")
def ping():
    S.last_ping, S.left = time.time(), False
    t = running_task()
    return ok(app=APP_ID, run=RUN_ID, busy=busy(), task=t.id if t else None, video=S.meta.path if S.meta else None)


@app.post("/api/bye")
def bye():
    """画面（タブ）を閉じた合図。ほかの画面が開いていれば、次の ``ping`` で取り消される。"""
    S.left = True
    return ok()


@app.post("/api/shutdown")
def shutdown():
    if REMOTE.is_remote_client():
        return err("離れた端末からは終了できません（終了するとここから起動し直せないため）。デスクトップで終了してください。")
    for t in TASKS.values():
        t.cancel()
    threading.Timer(0.5, lambda: os._exit(0)).start()
    return ok()


# =============================================================================
# 状態の保存・ファイル選択
# =============================================================================
@app.get("/api/state")
def get_state():
    # remote：この PC 以外の端末から使っている（ファイル選択の画面などを、ブラウザの中に出す）
    return ok(state=S.state, run=RUN_ID, project_root=str(PROJECT_ROOT), remote=REMOTE.is_remote_client())


@app.post("/api/state")
def set_state():
    new = {k: _clean_path(v) for k, v in body().items()}
    before = _smash_range(S.state)
    S.state.update(new)
    forgot = _forget_other_smash(new, before)
    S.save()
    return ok(state=S.state, forgot=forgot)


# スマッシュ 1 本ごとに決めるもの（別のスマッシュを選んだら、決め直す）
PER_SMASH = ("hitter", "landing", "impact_time")


def _smash_range(st: dict[str, Any]) -> list[float] | None:
    a, b = st.get("start"), st.get("end")
    return [float(a), float(b)] if a is not None and b is not None and float(b) > float(a) else None


def _forget_other_smash(new: dict[str, Any], before: list[float] | None) -> dict[str, None]:
    """区間を別のスマッシュ（前の区間と重ならない所）に変えたら、前のスマッシュの打つ人・着地点・打点の時刻を消す。

    ``placed_for`` は、打つ人・着地点を決めたときの区間。開始と終了は 1 つずつ変わるので、両方がそろうまで待つ。

    Returns:
        消したもの（画面の値も消すため）
    """
    st = S.state
    if any(new.get(k) is not None for k in PER_SMASH):
        st["placed_for"] = _smash_range(st)
        return {}
    if not {"start", "end"} & set(new) or all(st.get(k) is None for k in PER_SMASH):
        return {}
    st["placed_for"] = st.get("placed_for") or before
    now = _smash_range(st)
    if not now or not st["placed_for"] or (now[0] < st["placed_for"][1] and st["placed_for"][0] < now[1]):
        return {}
    forgot = {k: None for k in PER_SMASH if st.get(k) is not None}
    st.update(forgot, placed_for=None)
    return forgot


@app.post("/api/pick")
def pick():
    """この PC のファイル選択ダイアログを開く（ブラウザからは実際のパスが分からないため）。"""
    b = body()
    kind = b.get("kind", "file")
    if REMOTE.is_remote_client():
        return err("離れた端末からは、デスクトップのファイル選択の画面は開けません")
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    init = b.get("initial") or str(out_root())
    try:
        if kind == "video":
            p = filedialog.askopenfilename(parent=root, title="動画を選ぶ", initialdir=init,
                                           filetypes=[("動画", "*.mp4 *.mov *.MOV *.MP4 *.m4v *.avi"), ("すべて", "*.*")])
        elif kind == "dir":
            p = filedialog.askdirectory(parent=root, title=b.get("title", "フォルダを選ぶ"), initialdir=init)
        elif kind == "save":
            p = filedialog.asksaveasfilename(parent=root, title=b.get("title", "保存先"), initialdir=init,
                                             initialfile=b.get("name", ""), defaultextension=b.get("ext", ""))
        else:
            p = filedialog.askopenfilename(parent=root, title=b.get("title", "ファイルを選ぶ"), initialdir=init,
                                           filetypes=[(b.get("label", "ファイル"), b.get("pattern", "*.*")), ("すべて", "*.*")])
    finally:
        root.destroy()
    return ok(path=p or "")


@app.get("/api/browse")
def browse():
    """フォルダの中身（離れた端末のファイル選択の画面用）。``dir`` を省略すると、よく使う場所の一覧。"""
    d = request.args.get("dir", "")
    exts = {e.lower() for e in request.args.get("ext", "").split(",") if e}
    if not d:
        home = Path.home()
        places = [("スマホから送った動画", UPLOAD_DIR), ("ダウンロード", home / "Downloads"), ("ビデオ", home / "Videos"),
                  ("出力フォルダ", out_root()), ("プロジェクト", PROJECT_ROOT)]
        if S.state.get("video"):
            places.insert(0, ("今の動画のフォルダ", Path(S.state["video"]).parent))
        drives = [Path(f"{c}:/") for c in "CDEFGH" if Path(f"{c}:/").exists()] if os.name == "nt" else [Path("/")]
        entries = [{"name": n, "path": str(q), "dir": True} for n, q in places if q.exists()]
        entries += [{"name": str(q), "path": str(q), "dir": True} for q in drives]
        return ok(dir="", parent=None, entries=entries)
    p = Path(d)
    if not p.is_dir():
        return err("フォルダが見つかりません")
    entries = []
    try:
        for q in sorted(p.iterdir(), key=lambda q: (not q.is_dir(), q.name.lower())):
            if q.name.startswith((".", "$")):
                continue
            try:
                isdir = q.is_dir()
                if not isdir and exts and q.suffix.lower() not in exts:
                    continue
                entries.append({"name": q.name, "path": str(q), "dir": isdir,
                                "size": None if isdir else q.stat().st_size})
            except OSError:
                continue
    except OSError as e:
        return err(f"開けませんでした：{e}")
    return ok(dir=str(p), parent=str(p.parent) if p.parent != p else "", entries=entries[:2000])


UPLOAD_ENDS = 256 * 1024          # 同じ動画かを、大きさと両端のこのバイト数で見分ける
UPLOAD_SPARE = 2_000_000_000      # 送ったあとに残しておく空き（解析の結果の分）


@app.post("/api/upload/check")
def upload_check():
    """動画を送る前に：前に送った同じ動画があれば ``path``、入りきらなければ理由を返す（送り終えてから分かると何分も無駄になる）。"""
    size = request.form.get("size", 0, int)
    ends = [request.files[k].read(UPLOAD_ENDS) if k in request.files else b"" for k in ("head", "tail")]
    for p in sorted(UPLOAD_DIR.glob("*")) if UPLOAD_DIR.is_dir() and size > 0 else []:
        if p.suffix.lower() not in VIDEO_EXT or p.stat().st_size != size:
            continue
        with p.open("rb") as f:
            head = f.read(UPLOAD_ENDS)
            f.seek(max(0, size - UPLOAD_ENDS))
            if [head, f.read(UPLOAD_ENDS)] == ends:
                return ok(path=str(p))
    # 受け取る間は、一時ファイルと保存先の両方に置く
    free = shutil.disk_usage(UPLOAD_DIR if UPLOAD_DIR.is_dir() else PROJECT_ROOT).free
    if free < 2 * size + UPLOAD_SPARE:
        return err(f"デスクトップの空きが足りないため、送っていません（空き {free / 1e9:.1f} GB、必要なのは約 {(2 * size + UPLOAD_SPARE) / 1e9:.1f} GB）。"
                   "いらないファイルを消してから、もう一度送ってください。")
    return ok(path=None)


@app.post("/api/upload")
def upload():
    """離れた端末（スマホなど）から動画を送り、デスクトップの ``data/uploads`` に保存する。"""
    f = request.files.get("file")
    if f is None or not f.filename:
        return err("動画が送られていません")
    name = Path(f.filename).name
    if Path(name).suffix.lower() not in VIDEO_EXT:
        return err("mp4 / mov などの動画を選んでください")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dst = UPLOAD_DIR / name
    stem, n = dst.stem, 1
    while dst.exists():
        dst = UPLOAD_DIR / f"{stem}_{n}{dst.suffix}"
        n += 1
    part = dst.with_name(dst.name + ".part")      # 書ききってから動画の名前にする（途中で切れたものを動画として出さない）
    try:
        f.save(part)
        part.replace(dst)
    except OSError as e:
        part.unlink(missing_ok=True)
        return err(f"デスクトップに保存できませんでした（空きが足りないかもしれません）。{e.strerror or ''}")
    return ok(path=str(dst))


@app.post("/api/open")
def open_path():
    """ファイル・フォルダを Windows の既定のアプリで開く。"""
    p = Path(body().get("path", ""))
    if REMOTE.is_remote_client():
        return err("フォルダやファイルを開くのは、デスクトップの画面でだけできます")
    if not p.exists():
        return err("見つかりません")
    os.startfile(str(p))  # noqa: S606
    return ok()


# =============================================================================
# 動画
# =============================================================================
PROBE_CACHE_FILES = 40   # とっておく動画の情報の数


def _probe_cached(path: str, fps: float | None) -> VideoMeta:
    """``probe`` の結果を ``web_cache`` に残し、同じ動画（大きさ・更新日時・撮影 fps が同じ）は次からすぐ開く。

    全コマの時刻を集めるのに、長い 4K の動画では 10 秒ほどかかるため。使えないファイルは作り直す。
    """
    f, st = Path(path), Path(path).stat()
    key = f"{zlib.crc32(str(f.resolve()).lower().encode()):08x}_{st.st_size}_{st.st_mtime_ns}_{fps or 0:g}"
    d = out_root() / "web_cache"
    c = d / f"probe_{key}.json"
    try:
        v = json.loads(c.read_text(encoding="utf-8"))
        if {x.name for x in fields(VideoMeta)} - v.keys():
            raise ValueError("前の版が残した情報で、足りない項目がある")     # 既定の値で補うと、違うコマが出ることがある
        return VideoMeta(**{**v, "path": str(f), "timestamps": np.array(v["timestamps"], dtype=float)})
    except (OSError, ValueError, KeyError, TypeError):
        pass
    meta = probe(path, fps)
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp = c.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta.to_dict(), ensure_ascii=False), encoding="utf-8")
        tmp.replace(c)
        for old in sorted(d.glob("probe_*.json"), key=lambda x: x.stat().st_mtime)[:-PROBE_CACHE_FILES]:
            old.unlink()
    except OSError:
        pass    # 書けない所（読み取り専用など）でも、動画は開ける
    return meta


# 動画ごとに覚えておくもの（別の動画を開いて戻ってきたときに、続きから始める）と、はじめて開いたときの値
PER_VIDEO: dict[str, Any] = {
    "start": None, "end": None, "shot": "", "hitter": None, "landing": None, "roi": None, "draft_points": {}, "draft_auto": {},
    "draft_skipped": [], "draft_hints": None, "calib_view": None, "last_result_ok": False, "last_result": None, "audio": None,
    "capture_fps": None, "impact_method": None, "impact_time": None, "placed_for": None, "calib": None,
    "calib_video": None}
REMEMBERED_VIDEOS = 60


def _videos_file() -> Path:
    return STATE_FILE.with_name("web_videos.json")


def _remembered() -> dict[str, dict[str, Any]]:
    try:
        d = json.loads(_videos_file().read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _video_key(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _remember_video() -> None:
    """今の動画で選んだ所を覚えておく（新しいものから ``REMEMBERED_VIDEOS`` 本）。"""
    v = S.state.get("video")
    if not v:
        return
    mine = {k: S.state[k] for k, first in PER_VIDEO.items() if S.state.get(k) not in (None, first)}
    if mine.get("calib_video") != v:       # 動画の名前で決まる場所の合わせは、覚えなくても見つかる
        mine.pop("calib", None)
        mine.pop("calib_video", None)
    d = _remembered()
    d.pop(_video_key(v), None)
    if mine:
        d[_video_key(v)] = mine
    _write_remembered(d)


def _analysis_ended(video: str, out: Path, status: str) -> None:
    """スマッシュ 1 本の解析が終わったら、**その動画の**結果として覚える（解析の間に別の動画を開いていてもよい）。"""
    ok_ = status == "done"
    now = {"last_result": str(out), "last_result_ok": ok_} if ok_ or not (out / "result.csv").exists() else {}
    if S.state.get("video") == video:
        S.state.update(now)
        S.save()
    elif now:
        d = _remembered()
        d[_video_key(video)] = {**d.get(_video_key(video), {}), **now}
        _write_remembered(d)


def _write_remembered(d: dict[str, dict[str, Any]]) -> None:
    try:
        write_text(_videos_file(), json.dumps(dict(list(d.items())[-REMEMBERED_VIDEOS:]), ensure_ascii=False, indent=1))
    except OSError:
        pass                               # 覚えられなくても、動画は開ける


def _recall_video(path: str) -> dict[str, Any]:
    """この動画で前に選んだ所（なければ、はじめての値）。前の合わせや結果のファイルが消えていたら使わない。"""
    mine = {**copy.deepcopy(PER_VIDEO), **{k: v for k, v in _remembered().get(_video_key(path), {}).items() if k in PER_VIDEO}}
    if not mine["calib"] or not Path(mine["calib"]).exists():
        mine.update(calib=str(out_root() / f"{output_name(path, out_root())}_calibration.json"), calib_video=None)
    if not mine["last_result"] or not Path(mine["last_result"]).exists():
        mine.update(last_result=None, last_result_ok=False)
    return mine


@app.post("/api/video")
def open_video():
    b = body()
    path = _clean_path(b.get("path")) or S.state.get("video")
    if not path or not Path(path).exists():
        return err(VIDEO_GONE if path else "動画が選ばれていません")
    try:
        typed = _number(b.get("capture_fps")) or None
    except ValueError:
        typed = -1.0
    if typed is not None and not 10 <= typed <= 5000:
        return err("撮影 fps は、10 から 5000 までの数で入れてください（例 240）。ふつうの動画は空欄のままにします。")
    changed = S.state.get("video") != path
    if changed:
        _remember_video()
    mine = _recall_video(path) if changed else {}
    # 実際の撮影 fps は、画面で決めたとき（``capture_fps`` があるとき）だけ変える。なければ、この動画で前に入れた値
    fps = typed if "capture_fps" in b else mine.get("capture_fps") if changed else S.state.get("capture_fps")
    fps = float(fps) if fps not in (None, "", 0) else None
    try:
        meta = _probe_cached(path, fps)
    except Exception as e:  # noqa: BLE001
        app.logger.exception("動画を開けませんでした：%s", path)
        c = explain.cause(f"{type(e).__name__}: {e}")
        return err(" ".join(c) if c else f"動画を読み込めませんでした: {e}")
    with S.lock:
        if S.cap is not None:
            S.cap.release()
        S.meta, S.cap, S.pos = meta, cv2.VideoCapture(meta.path), -1
        S.cache.clear()
    if changed:
        stem = output_name(path, out_root())
        if S.state.get("calib_video") == path:       # この動画の合わせを、開く前に選んである
            mine.update(calib=S.state.get("calib"), calib_video=path)
        S.state.update(video=path, **mine)
        bd = out_root() / f"{stem}_smashes"  # この動画で前に探したスマッシュの候補があれば続きから
        S.state["batch_dir"] = str(bd) if (bd / "candidates.json").exists() else None
        S.state["shots_dir"] = None  # ショットの一覧も、この動画の決まった場所から読む
    S.state["capture_fps"] = fps
    S.save()
    calib = load_camera()
    return ok(meta=meta_dict(meta), calib=calib, state=S.state)


FORWARD_FRAMES = 45      # これより近い先のコマへは、読む位置を決め直さずに読み飛ばす（4K で決め直し 1 回 0.3 秒、読み飛ばし 1 コマ 0.005 秒）
BACK_FRAMES = 12         # 前のコマへ戻るとき、まとめて読んでおく数（1 コマずつ読む位置を決め直すと、4K では 1 コマ 0.4 秒かかる）


def _frame_jpeg(img: np.ndarray, w: int) -> bytes:
    if w and w < img.shape[1]:
        img = cv2.resize(img, (w, int(round(img.shape[0] * w / img.shape[1]))), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


def _read_frame(i: int, w: int) -> bytes | None:
    """コマ ``i`` を読む。すぐ前のコマへ戻るときは、その手前から順に読んで、間のコマも取っておく（``S.lock`` の中で呼ぶ）。"""
    if 0 <= S.pos < i <= S.pos + FORWARD_FRAMES:
        for _ in range(S.pos + 1, i):
            S.cap.grab()
        good, img = S.cap.read()
        S.pos = i if good else -2
        return _frame_jpeg(img, w) if good else None
    first = max(0, i - BACK_FRAMES + 1) if i < S.pos <= i + BACK_FRAMES else i
    # 番号で読む位置を決めるとずれることがあるので、読んだフレームの時刻で確かめる
    img = seek_read(S.cap, S.meta, first)
    for k in range(first, i):
        if img is None:
            break
        S.cache[(k, w)] = _frame_jpeg(img, w)
        good, img = S.cap.read()
        img = img if good else None
    S.pos = i if img is not None else -2
    return _frame_jpeg(img, w) if img is not None else None


@app.get("/api/frame")
def frame():
    if S.meta is None:
        abort(404)
    if request.args.get("v") not in (None, _video_tag(S.meta)):      # 画面が見ている動画は、もう開いていない
        abort(404)
    i = int(np.clip(int(request.args.get("i", 0)), 0, S.meta.n_frames - 1))
    w = int(request.args.get("w", 1280))
    key = (i, w)
    with S.lock:
        if key in S.cache:
            data = S.cache[key]
        else:
            data = _read_frame(i, w)
            if data is None:
                abort(404)
            S.cache[key] = data
            while len(S.cache) > 240:  # ショットの場面を続けて再生しても読み直さない数
                S.cache.popitem(last=False)
    resp = app.response_class(data, mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "max-age=600"
    return resp


# =============================================================================
# キャリブレーション
# =============================================================================
@app.get("/api/landmarks")
def landmarks():
    cfg = S.cfg()
    segs = [{"a": a.tolist(), "b": b.tolist(), "kind": k} for a, b, k in court_segments(cfg)]
    return ok(landmarks=[{"name": lm["name"], "xyz": lm["xyz"]} for lm in cfg["landmarks"]], segments=segs,
              court=cfg["court"])


def _hint_args(hints: dict[str, Any] | None) -> dict[str, Any]:
    """画面から来た手がかり（``calib_hints`` の形）を ``calibrate`` の引数にする。"""
    h = hints or {}
    out: dict[str, Any] = {}
    if h.get("net_band"):
        out["net_band"] = np.array(h["net_band"], float).reshape(-1, 2)
    if h.get("principal_point"):
        out["principal_point"] = (float(h["principal_point"][0]), float(h["principal_point"][1]))
    return out


@app.post("/api/calib/solve")
def calib_solve():
    """クリックした点からカメラを推定し、重ね描き用の線と、全ランドマークの予測位置を返す（保存はしない）。"""
    if S.meta is None:
        return err("動画を開いてください")
    b = body()
    pts = {k: v for k, v in (b.get("points") or {}).items() if v}
    cfg = S.cfg()
    table = landmark_table(cfg)
    names = [n for n in table if n in pts]
    if len(names) < 4:
        return err(f"4点以上必要です（今 {len(names)} 点）")
    try:
        res = calibrate(names, np.array([table[n] for n in names]), np.array([pts[n] for n in names]),
                        S.meta.width, S.meta.height, estimate_k1=bool(b.get("k1")),
                        warn_px=cfg["calibration"]["reproj_warn_px"], **_hint_args(b.get("hints")))
    except (RuntimeError, ValueError) as e:
        return err(str(e))
    pred = {}
    for n, X in table.items():
        uv = res.camera.project(X[None])[0]
        if np.isfinite(uv).all():
            pred[n] = [round(float(uv[0]), 1), round(float(uv[1]), 1)]
    top = res.camera.project(net_top_curve())     # ネットの上の端（左右の位置を使わない点の確かめ用）
    return ok(rmse=res.rmse_px, errors={n: float(e) for n, e in zip(res.names, res.errors_px)},
              band_names=res.band_names, net_top=[[round(float(u), 1), round(float(v), 1)] for u, v in top
                                                  if np.isfinite(u) and np.isfinite(v)],
              excluded=res.excluded, warnings=res.warnings, overlay=project_court(res.camera, cfg), predicted=pred,
              camera_center=res.camera.center.round(2).tolist(), f=res.camera.f,
              warn_px=cfg["calibration"]["reproj_warn_px"])


@dataclass
class Background:
    """動く人を消した画像（コート合わせの画面に出す）。最後に作った 1 枚だけを持つ。"""

    id: str
    video: str
    frame: int
    n: int              # 重ねたコマの数
    image: np.ndarray


@app.post("/api/calib/background")
def calib_background():
    """今のコマの前後を重ねて、動く人を消した画像を作る（4K で 10〜30 秒）。

    カメラが動いていて重ねられないとき（``propose.background_frame`` が今のコマをそのまま返すとき）は、理由を返す。
    """
    from smash_speed.calibration.propose import background_frame
    from smash_speed.video_io import VideoReader

    meta = S.meta
    if meta is None:
        return err("動画を開いてください")
    i = int(np.clip(int(body().get("frame", 0)), 0, meta.n_frames - 1))
    bg = S.background
    if bg is None or bg.video != meta.path or bg.frame != i:
        try:
            # 画面のコマの表示を止めないよう、別に動画を開いて読む
            with VideoReader(meta) as reader:
                img, n = background_frame(reader, i)
        except (OSError, IndexError):
            return err("コマを読めませんでした")
        if n < 2:
            return err("この辺りではカメラが動いているか動画が短いため、人を消した画像を作れませんでした。"
                       "選手でラインが隠れていないコマを選んでください。")
        bg = S.background = Background(f"{i}-{time.time_ns()}", meta.path, i, n, img)
    return ok(id=bg.id, frame=bg.frame, time=round(float(meta.timestamps[bg.frame]), 3), n=bg.n)


def _background(bg_id: Any) -> Background | None:
    bg = S.background
    return bg if bg and S.meta is not None and bg.id == bg_id and bg.video == S.meta.path else None


@app.get("/api/calib/background_image")
def calib_background_image():
    bg = _background(request.args.get("id"))
    if bg is None:
        abort(404)
    img, w = bg.image, int(request.args.get("w", 1280))
    if w and w < img.shape[1]:
        img = cv2.resize(img, (w, int(round(img.shape[0] * w / img.shape[1]))), interpolation=cv2.INTER_AREA)
    return send_file(io.BytesIO(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()), mimetype="image/jpeg")


def _calib_image(b: dict[str, Any]) -> np.ndarray | None:
    """自動で合わせるのに使う画像。人を消した画像を見ていたらそれを、そうでなければ ``frame`` のコマを使う。"""
    bg = _background(b.get("background"))
    if bg is not None:
        return bg.image
    i = int(np.clip(int(b.get("frame", 0)), 0, S.meta.n_frames - 1))
    with S.lock:
        img = seek_read(S.cap, S.meta, i)
        S.pos = i if img is not None else -1
    return img


@app.post("/api/calib/snap")
def calib_snap():
    """クリックした床の点（4 点以上、おおよそでよい）から、コートのラインに吸い付けて全ランドマークの位置を返す。"""
    from smash_speed.calibration.snap import CourtSnapper

    if S.meta is None:
        return err("動画を開いてください")
    b = body()
    pts = {k: v for k, v in (b.get("points") or {}).items() if v}
    img = _calib_image(b)
    if img is None:
        return err("コマを読めませんでした")
    try:
        res = CourtSnapper().snap(img, pts, landmark_table(S.cfg()))
    except ValueError as e:
        return err(str(e))
    return ok(points={n: list(p) for n, p in res.points.items()}, status=res.status, lines=res.lines_found,
              line_rms=None if not np.isfinite(res.line_rms_px) else round(res.line_rms_px, 2), message=res.message)


def view_cam_xy(view: dict[str, Any]) -> tuple[float, float] | None:
    """手順 ① のカメラの位置（上から見た図）を解析の座標にする（選んでいなければ None）。"""
    if not view.get("camXY"):
        return None
    # 図は「打つ人が左」の向きで描くので、打つ人が右なら 180° 回して解析の座標にする
    x, y = view["camXY"]
    return (-x, -y) if view.get("hitter") == "right" else (x, y)


@app.get("/api/calib/proposals")
def calib_proposals():
    """「クリックなしで候補を出す」の結果を、候補ごとのずれ・重ね描き用の線つきで返す（まだなければ空）。

    手順 2 の点として使うのは、2 本のラインとも測れた点（"snapped"）だけ（自動で合わせるときと同じ）。
    """
    p = S.state.get("calib_proposals")
    if S.meta is None or not p or not Path(p).exists():
        return ok(proposals=[])
    data = json.loads(Path(p).read_text(encoding="utf-8"))
    if Path(data.get("video", "")).resolve() != Path(S.meta.path).resolve():
        return ok(proposals=[])
    cfg = S.cfg()
    table = landmark_table(cfg)
    out = []
    for i, q in enumerate(data.get("proposals", [])):
        pts = {n: q["points"][n] for n in table if q["status"].get(n) == "snapped" and n in q["points"]}
        if len(pts) < 4:
            continue
        names = list(pts)
        try:
            res = calibrate(names, np.array([table[n] for n in names]), np.array([pts[n] for n in names]),
                            S.meta.width, S.meta.height, warn_px=cfg["calibration"]["reproj_warn_px"])
        except (RuntimeError, ValueError):
            continue
        out.append({"rank": i + 1, "points": {n: [round(float(v), 1) for v in uv] for n, uv in pts.items()},
                    "n_points": len(pts), "rmse": res.rmse_px, "overlay": project_court(res.camera, cfg),
                    "camera_center": res.camera.center.round(2).tolist()})
    return ok(proposals=out, frame=data.get("frame"), time=data.get("time"))


@app.post("/api/calib/oneclick")
def calib_oneclick():
    """コートの角を 1 点クリックしただけで、コートのラインに合わせて全ランドマークの位置を返す。

    手順 ① で指定したカメラの位置（上から見た図）を手がかりに使う。
    """
    from smash_speed.calibration.oneclick import OneClickCalibrator

    if S.meta is None:
        return err("動画を開いてください")
    b = body()
    name, pt = b.get("name"), b.get("point")
    if not name or not pt:
        return err("コートの角を 1 点クリックしてください")
    img = _calib_image(b)
    if img is None:
        return err("コマを読めませんでした")
    cam = view_cam_xy(b.get("view") or S.state.get("calib_view") or {})
    try:
        res = OneClickCalibrator().calibrate(img, name, tuple(pt), landmark_table(S.cfg()), cam_xy=cam)
    except ValueError as e:
        return err(str(e))
    return ok(points={n: list(p) for n, p in res.points.items()}, status=res.status, lines=res.lines_found,
              line_rms=None if not np.isfinite(res.line_rms_px) else round(res.line_rms_px, 2), message=res.message)


@app.post("/api/calib/save")
def calib_save():
    if S.meta is None:
        return err("動画を開いてください")
    b = body()
    pts = {k: v for k, v in (b.get("points") or {}).items() if v}
    cfg = S.cfg()
    table = landmark_table(cfg)
    names = [n for n in table if n in pts]
    path = b.get("path") or S.state.get("calib")
    if not path:
        return err("保存先がありません")
    hints = _hint_args(b.get("hints"))
    try:
        res = calibrate(names, np.array([table[n] for n in names]), np.array([pts[n] for n in names]),
                        S.meta.width, S.meta.height, estimate_k1=bool(b.get("k1")),
                        warn_px=cfg["calibration"]["reproj_warn_px"], **hints)
    except (RuntimeError, ValueError) as e:
        return err(str(e))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = {"net_band": {"image_px": hints["net_band"].tolist(), "error_px": [float(e) for e in res.net_band_px]}} \
        if "net_band" in hints and res.net_band_px is not None else None
    save_calibration(res, path, video=S.meta.path, frame_time_s=b.get("time"), extra={"view": b.get("view")}, fields=fields,
                     time_scale=S.meta.time_scale)
    S.state.update(calib=path, calib_video=S.meta.path, draft_points={}, draft_auto={}, draft_hints=None)
    S.save()
    return ok(calib=load_camera(), path=path)


def _provisional_path() -> Path | None:
    """開いている動画の仮の合わせ（モデルが作ったもの。なければ None）。"""
    if S.meta is None:
        return None
    p = agent_calibration_path(out_root(), _name())
    return p if p.exists() else None


@app.get("/api/calib/provisional")
def calib_provisional():
    """開いている動画の仮の合わせを、重ね描き用の線・点・使った手がかりつきで返す（なければ ``provisional`` は None）。

    ``human_exists`` が真なら、人の合わせがもうある（使うときは上書きになる）。
    """
    from smash_speed.pipeline import _camera_for_video

    p = _provisional_path()
    if p is None:
        return ok(provisional=None)
    try:
        cam, data = load_calibration(p)
        cam2 = _camera_for_video(cam, S.meta)
    except (OSError, ValueError, KeyError, AnalysisError):   # 壊れている・動画と画像の縦横比が違う
        return ok(provisional=None)
    k = S.meta.width / cam.width
    table = landmark_table(S.cfg())
    pts = {q["name"]: q for q in data.get("points", []) if q["name"] in table}
    return ok(provisional={
        "points": {n: [round(float(v) * k, 1) for v in q["image_px"]] for n, q in pts.items()},
        "errors": {n: q.get("error_px") for n, q in pts.items()}, "n_points": len(pts), "rmse_px": data.get("rmse_px"),
        "hints": calib_hints(data, k), "overlay": project_court(cam2, S.cfg()),
        "camera_center": cam2.center.round(2).tolist(), "time": frame_time_for(data, S.meta), "note": data.get("note"),
        "human_exists": human_calibration_path(out_root(), _name()).exists()})


REUSE_TRIES = 8          # 使い回せる合わせを探すときに調べる、ほかの動画の合わせの数（1 つ 1 秒ほどかかる）


def _other_calibrations() -> list[Path]:
    """保存先にある、ほかの動画の人の合わせ。撮った日時がこの動画に近い動画のものから。"""
    def when(p: Path) -> float:
        try:
            v = json.loads(p.read_text(encoding="utf-8")).get("video")
            return Path(v if v and Path(v).exists() else p).stat().st_mtime
        except (OSError, ValueError, AttributeError):
            return 0.0

    own = human_calibration_path(out_root(), _name())
    now = Path(S.meta.path).stat().st_mtime
    found = [p for p in out_root().glob("*_calibration.json") if p != own]
    return sorted(found, key=lambda p: abs(when(p) - now))[:REUSE_TRIES]


@app.post("/api/calib/reusable")
def calib_reusable():
    """ほかの動画の合わせの中から、今のコマにラインが重なるもの（同じカメラ位置で撮ったもの）を探す。なければ ``found`` は None。"""
    from smash_speed.calibration.reuse import find_reusable

    if S.meta is None:
        return err("動画を開いてください")
    paths = _other_calibrations()
    img = _calib_image(body()) if paths else None
    got = find_reusable(img, paths, Path(S.meta.path).parent) if img is not None else None
    if got:
        got["name"] = Path(got["video"]).name if got.get("video") else Path(got["path"]).name
    return ok(found=got, tried=len(paths))


@app.post("/api/calib/accept_provisional")
def calib_accept_provisional():
    """仮の合わせを、人の合わせとして保存する（人が「この合わせを使う」を押したときだけ）。

    人の合わせがもうあるときは、``overwrite`` を付けないと保存せず、``exists`` を返す（画面で確かめてから付ける）。
    """
    p = _provisional_path()
    if p is None:
        return err("この動画の仮の合わせがありません")
    human = human_calibration_path(out_root(), _name())
    try:
        accept_provisional(p, human, video=S.meta.path, overwrite=bool(body().get("overwrite")))
    except FileExistsError:
        return jsonify({"ok": False, "exists": True, "error": "この動画には、保存したコート合わせがもうあります。"}), 409
    S.state.update(calib=str(human), calib_video=S.meta.path, draft_points={}, draft_auto={}, draft_hints=None)
    S.save()
    return ok(calib=load_camera(), path=str(human))


@app.post("/api/calib/load")
def calib_load():
    b = body()
    if b.get("path"):
        S.state.update(calib=b["path"], calib_video=S.state.get("video"))    # 選んだ合わせも、この動画と一緒に覚える
        S.save()
    info = load_camera()
    if info is None:
        return ok(calib=None)
    return ok(calib=info, overlay=project_court(S.camera, S.cfg()) if S.camera is not None else [])


@app.get("/api/calib/overlay")
def calib_overlay():
    if S.camera is None:
        return ok(overlay=[])
    return ok(overlay=project_court(S.camera, S.cfg()))


@app.post("/api/floor")
def floor():
    """画像上の点 → 床面（z = 0）上のコート座標 [m]。"""
    if S.camera is None:
        return err("先にキャリブレーションをしてください")
    b = body()
    X = floor_point(S.camera, np.array([[float(b["u"]), float(b["v"])]]))[0]
    if not np.isfinite(X).all():
        return err("床の上の点ではありません（地平線より上をクリックしました）")
    return ok(x=round(float(X[0]), 3), y=round(float(X[1]), 3))


_PERSON_DETECTOR: list = []   # 人の検出のモデル（最初に使うときに読み込み、使い回す）


@app.post("/api/hitter/auto")
def hitter_auto():
    """今のコマ（打った瞬間）の前後 1 秒で選手を検出し、打つ人（x < 0 の側）の足元のコート座標を返す。"""
    from smash_speed.hitter import hitter_from_video
    from smash_speed.players import PersonDetector, PlayerOptions, ensure_model

    if S.camera is None or S.meta is None:
        return err("先に動画を開き、キャリブレーションをしてください")
    b = body()
    t = float(b.get("t", 0.0))
    near = S.state.get("hitter")
    try:
        if not _PERSON_DETECTOR:
            po = PlayerOptions()
            _PERSON_DETECTOR.append(PersonDetector(ensure_model(po.model, progress=lambda m: None), po.min_score, po.nms_iou))
        e = hitter_from_video(S.meta, S.camera, S.cfg(), t, _PERSON_DETECTOR[0],
                              near_xy=(near["x"], near["y"]) if near else None)
    except Exception as ex:  # noqa: BLE001  （モデルの取得の失敗・onnxruntime の失敗など）
        return err(f"選手の位置を出せませんでした：{ex}")
    if e is None or e.ambiguous:
        return err("打つ人を見つけられませんでした。打った瞬間のコマに動かしてから押すか、足元をクリックしてください。")
    return ok(x=round(e.x, 3), y=round(e.y, 3), airborne=e.airborne, n_frames=e.n_frames)


@app.post("/api/project")
def project_points():
    """コート座標 [m] の点 → 画像座標（飛行平面の表示用）。"""
    if S.camera is None:
        return ok(points=[])
    pts = np.array(body().get("points", []), float).reshape(-1, 3)
    uv = S.camera.project(pts) if len(pts) else np.empty((0, 2))
    return ok(points=[[float(u), float(v)] if np.isfinite([u, v]).all() else None for u, v in uv])


# =============================================================================
# 処理の実行
# =============================================================================
VIDEO_GONE = "動画のファイルが見つかりません。動かしたり名前を変えたりしたときは、ホームで選び直してください。"
READS_VIDEO = ("onsets", "analyze", "batch_find", "batch_analyze", "shots", "overlay", "drill_highlights", "drill", "propose_calib",
               "lowfps")


@app.post("/api/run/<kind>")
def run(kind: str):
    if busy():
        return err(BUSY_MESSAGE)
    b = body()
    st = S.state
    if kind in READS_VIDEO and st.get("video") and not Path(st["video"]).exists():
        return err(VIDEO_GONE)
    if out_problem():
        return err(out_problem())
    root = out_root()
    if kind == "onsets":
        args = ["onsets", *video_args()]
        if st.get("audio"):
            args += ["--audio", st["audio"]]
        t = start_task("打球音を探す", [cli(*args)])
        t.video = st.get("video")
    elif kind == "analyze":
        if st.get("start") is None or st.get("end") is None or not 0 < float(st["end"]) - float(st["start"]) <= ONE_SMASH_MAX_S:
            return err(f"スマッシュ 1 本の区間（{ONE_SMASH_MAX_S:.0f} 秒まで）を、手順 1 で決めてください。"
                       "動画全体を調べるときは「いちばん速いスマッシュ」か「ショットの一覧」を使ってください。")
        if not st.get("video") or not st.get("calib"):
            return err("動画を開き、手順 2 でコートを合わせてから解析してください。")
        if st.get("impact_method") == "manual" and st.get("impact_time") is None:
            return err("打点時刻を入れてください（打った瞬間の求め方を「手動で指定」にしているため）。分からないときは「自動（おすすめ）」に戻してください。")
        out = _result_dir(root, _file_name(st.get("shot") or "") or f"{_name()}_{float(st['start']):.1f}s", st["video"],
                          float(st["start"]), float(st["end"]))
        name = out.name
        common = [*video_args(), "--start", f"{float(st['start']):.3f}", "--end", f"{float(st['end']):.3f}"]
        args = ["analyze", *common, "--calib", st["calib"], "--out", str(out), "--name", name]
        if st.get("hitter") and st.get("landing"):
            h, la = st["hitter"], st["landing"]
            args += [f"--hitter={h['x']},{h['y']}", f"--landing={la['x']},{la['y']}"]
        args += ["--impact-method", st.get("impact_method") or "auto"]
        if (st.get("impact_method") == "manual") and st.get("impact_time") is not None:
            args += ["--impact-time", str(st["impact_time"])]
        if st.get("audio"):
            args += ["--audio", st["audio"]]
        args += ["--ci", st.get("ci") or "jacobian"]
        if not st.get("overlay", True):
            args.append("--no-overlay")
        args.append("--force")
        cmds = []
        if st.get("detector") == "tracknet":
            out.mkdir(parents=True, exist_ok=True)
            det = out / "detections_tracknet.csv"
            cmds.append(cli("detect", *common, "--detector", "tracknet", "--out", str(det)))
            args += ["--detections", str(det)]
        elif st.get("detector") == "labels":
            lab = Path(st.get("ann_dir") or "") / "labels.csv"
            if not st.get("ann_dir") or not lab.exists():
                return err("手でつけたシャトルの位置がありません。「研究ツール」の「正解ラベルを付ける」で、"
                           "打った直後の数コマに位置をつけて保存してください。")
            args += ["--detections", str(lab)]
        elif st.get("roi"):
            args += ["--roi", ",".join(f"{v:.0f}" for v in st["roi"])]
        cmds.append(cli(*args))
        t = start_task(f"解析：{name}", cmds, on_end=lambda status, v=st["video"]: _analysis_ended(v, out, status),
                       **_redo(out, "result.csv"))
    elif kind == "batch_find":
        if not st.get("video") or not st.get("calib"):
            return err("動画を開き、手順 2 でコートを合わせてから探してください。")
        out = root / f"{_name()}_smashes"
        st["batch_dir"] = str(out)
        S.save()
        args = ["find-smashes", *video_args(), "--calib", st["calib"], "--out", out, "--select", int(b.get("select", 8))]
        if st.get("audio"):
            args += ["--audio", st["audio"]]
        if b.get("use_roi") and st.get("roi"):
            args += ["--roi", ",".join(f"{v:.0f}" for v in st["roi"])]
        if b.get("players"):
            args.append("--players")
        t = start_task("スマッシュの候補を探す", [cli(*args)])
    elif kind == "batch_analyze":
        d = st.get("batch_dir") or str(root / f"{_name()}_smashes")
        if not (Path(d) / "candidates.json").exists():
            return err("先に候補を探してください。")
        from smash_speed.batch import load_candidates

        args = ["analyze-smashes", "--batch", d]
        cands, info = load_candidates(Path(d))
        sel = [c for c in cands if c.selected and c.status == "ok"]
        if not b.get("all"):             # まだのもの・直したものだけ
            todo = [c.id for c in sel if not c.result or _batch_stale(c.result, info.get("calib"))]
            if sel and not todo:
                return err("選んだ候補はどれも解析済みです。やり直すときは「済んだものもやり直す」を押してください。")
            if len(todo) < len(sel):
                args += ["--ids", ",".join(map(str, todo))]
        if not st.get("overlay", True):
            args.append("--no-overlay")
        t = start_task("選んだ候補を詳しく解析", [cli(*args)])
    elif kind == "shots":
        if not st.get("video") or not st.get("calib") or not Path(st["calib"]).exists():
            return err("動画を開き、手順 2 でコートを合わせてから始めてください。")
        out = root / f"{_name()}_shots"
        st["shots_dir"] = str(out)
        S.save()
        args = ["shots", *video_args(), "--calib", st["calib"], "--out", out]
        if b.get("start") is not None and b.get("end") is not None:
            args += ["--start", f"{float(b['start']):.3f}", "--end", f"{float(b['end']):.3f}"]
        if st.get("audio"):
            args += ["--audio", st["audio"]]
        if b.get("use_roi") and st.get("roi"):
            args += ["--roi", ",".join(f"{v:.0f}" for v in st["roi"])]
        if b.get("players"):
            args.append("--players")
            if b.get("doubles") in ("on", "off"):   # 省略・auto は自動（側ごとに 1 人か 2 人かを決める）
                args += ["--doubles", b["doubles"]]
        if b.get("footwork"):
            args.append("--footwork")
        if not b.get("model"):   # 学習したモデル（設定の detection.shot_list_model）は画面で選んだときだけ使う
            args.append("--baseline-detector")
        t = start_task("すべてのショットを解析", [cli(*args)], **_redo(out, "shot_list.json"))
    elif kind == "overlay":
        # ショットの一覧の結果を重ねた動画（mode=video）か、見どころの動画（mode=highlights）を書き出す
        from smash_speed.overlay import HIGHLIGHTS_DIR, OVERLAY_FILE
        from smash_speed.shot_list import SHOT_LIST_FILE

        d = _shots_dir()
        if not d or not (Path(d) / SHOT_LIST_FILE).exists():
            return err("先にショットの一覧を作ってください。")
        if b.get("mode") == "highlights":
            args = ["overlay", d, "--highlights", "--out", Path(d) / HIGHLIGHTS_DIR,
                    "--top", int(b.get("top", 5)), "--rallies", int(b.get("rallies", 0)),
                    "--type", b.get("type") or "smash"]
            title = "見どころの動画を書き出す"
        else:
            args = ["overlay", d, "--out", Path(d) / OVERLAY_FILE]
            if b.get("start") is not None and b.get("end") is not None:
                if not float(b["end"]) > float(b["start"]):
                    return err("終わりの時刻を始まりより後にしてください")
                args += ["--start", f"{float(b['start']):.3f}", "--end", f"{float(b['end']):.3f}"]
            title = "速さを重ねた動画を書き出す"
        t = start_task(title, [cli(*args)])
    elif kind == "drill_highlights":
        # 基礎打ちの見どころ：長く続いた打ち合いの上位を書き出す（コート合わせなし。ROADMAP v2 の K2）
        from smash_speed import video_queue as vq

        if not st.get("video"):
            return err("先に動画を開いてください。")
        dd = vq.drill_dir(root, _name())
        if not (dd / vq.DRILL_DONE).exists():
            return err("先に「基礎打ちを解析する」を押してください。")
        t = start_task("基礎打ちの見どころを書き出す",
                       [cli("overlay", dd, "--highlights", "--streaks", int(b.get("n", 3)))])
    elif kind == "drill":
        # 開いている動画の基礎打ちの解析（コート合わせはいらない。ホームの「基礎打ちを解析する」）
        from smash_speed import video_queue as vq

        if not st.get("video") or not Path(st["video"]).exists():
            return err("先に動画を開いてください。")
        item = vq.item_for(Path(st["video"]), root)
        if b.get("sides_only") and not (item.drill_done or item.drill_partial):
            return err("先に「基礎打ちを解析する」を押してください。")
        item.todo = ["drill"]          # 済んでいても、押したら解析し直す
        args = vq.commands(item, root, cli, model=bool(b.get("model")), python=python_exe())[0]
        if st.get("capture_fps"):
            args += ["--capture-fps", str(st["capture_fps"])]
        if st.get("audio"):
            args += ["--audio", st["audio"]]
        if b.get("sides_only"):        # 前の解析の打球はそのまま、打った側だけを決める（シャトルは探し直さない）
            args.append("--sides-only")
        elif b.get("people", True):    # 打った側（画像の上の 2 人）も決める（G3）
            args.append("--people")
        from smash_speed.drill import DRILL_KINDS

        if b.get("kind") in DRILL_KINDS:
            args += ["--kind", b["kind"]]
        d = vq.drill_dir(root, _name())
        again = {} if vq.drill_unfinished(root, _name()) else _redo(d, vq.DRILL_DONE)     # 途中で止まったものには、戻す結果がない
        if not busy():
            vq.mark_started(root, _name())
        t = start_task("基礎打ちの解析", [args], **again)
        if S.meta is not None and not b.get("sides_only"):
            t.est_s = [60 * _drill_minutes(root, _uses_model(b))]
    elif kind == "queue":
        from smash_speed import video_queue as vq

        paths = [str(x) for x in (b.get("paths") or [])]
        items = [vq.item_for(Path(x), root) for x in paths if Path(x).is_file()]
        if b.get("again"):              # 済んだ基礎打ちも選べるようにしたとき
            items = [vq.again(it) for it in items]
        items = [it for it in items if not it.done]
        if not items:
            return err("解析する動画がありません（選んだ動画はどれも解析済みです）。")
        cmds, seen, kept = [], _remembered(), {}
        for it in items:
            cmds.append([python_exe(), "-c", f"print({('▶ ' + it.name)!r}, flush=True)"])
            more = vq.commands(it, root, cli, model=bool(b.get("model")), python=python_exe(), people=bool(b.get("people", True)))
            if it.drill_done and "drill" in it.todo:       # 解析し直し：止めた・失敗したときは、この動画の前の結果に戻す
                kept[len(cmds)] = vq.drill_dir(root, output_name(it.path, root))
            fps = st.get("capture_fps") if st.get("video") == it.path else seen.get(_video_key(it.path), {}).get("capture_fps")
            cmds += [c + (["--capture-fps", str(fps)] if fps else []) for c in more]   # スロー動画で前に入れた値
        if not busy():
            for it in items:
                if "drill" in it.todo:
                    vq.mark_started(root, output_name(it.path, root))
        speed, shots, counts = vq.drill_speed(root, _uses_model(b)), vq.shots_speed(_uses_model(b)), [_frame_count(it) for it in items]
        t = start_task(f"まとめて解析（{len(items)} 本）", cmds, keep_going=True, keep_each=kept)
        if all(counts):
            t.est_s = [60 * vq.minutes_for(it, n, speed, shots, w) for it, (n, w) in zip(items, counts)]
    elif kind == "propose_calib":
        if S.meta is None:
            return err("動画を開いてください")
        cam = view_cam_xy(b.get("view") or st.get("calib_view") or {})
        if cam is None:
            return err("手順 ① でカメラを置いた場所をクリックしてから押してください。")
        i = int(np.clip(int(b.get("frame", 0)), 0, S.meta.n_frames - 1))
        out = root / f"{_name()}_calib_proposals.json"
        st["calib_proposals"] = str(out)
        S.save()
        t = start_task("コートの候補を出す", [cli("propose-calib", *video_args(), "--time", f"{S.meta.timestamps[i]:.5f}",
                                                 f"--cam={cam[0]:.2f},{cam[1]:.2f}", "--out", out)])
    elif kind == "synth":
        speed, fps = float(b.get("speed", 80)), float(b.get("fps", 240))
        out = root / f"synthetic_{speed:g}mps_{fps:g}fps"
        st["synth_dir"] = str(out)
        t = start_task("合成データの作成", [cli("synth", "--out", out, "--speed", speed, "--fps", fps,
                                               "--exposure", float(b.get("exposure", 0)))])
    elif kind == "lowfps":
        out = b.get("out") or str(root / "lowfps")
        args = ["make-lowfps", *video_args(), "--out", out, "--target-fps", *[str(f) for f in b.get("fps", [30, 60, 120])]]
        if b.get("labels"):
            args += ["--labels", b["labels"]]
        if b.get("blur", True):
            args.append("--blur")
        t = start_task("疑似低 fps 動画の作成", [cli(*args)])
    elif kind == "validate_synthetic":
        t = start_task("精度検証（合成データ）", [cli("validate", "--synthetic", "--n", int(b.get("n", 100)),
                                                    "--out", root / "validation_synthetic")])
    elif kind == "validate_dataset":
        args = ["validate", "--dataset", b["index"], "--out", str(root / "validation")]
        if b.get("reference"):
            args += ["--reference", b["reference"]]
        t = start_task("精度検証（実データ）", [cli(*args)])
    elif kind == "export_tracknet":
        t = start_task("TrackNetV3 の学習データ", [cli("export-tracknet", "--index", b["index"],
                                                       "--out", root / "tracknet_dataset")])
    elif kind == "summarize":
        t = start_task("集計表", [cli("summarize", "--results", root, "--out", root / "summary.csv")])
    else:
        return err("不明な処理です")
    guess = b.get("guess_min")          # 押す前に画面に出していた目安。残り時間もここから出す
    if not t.est_s and isinstance(guess, (int, float)) and 0 < guess < 6000:
        t.est_s = [60.0 * guess]
    return ok(task=t.id)


def videos_dir() -> str:
    """まとめて解析する動画のフォルダ（画面で選んだもの。なければ ``.agent/config.json`` の ``videos_dir``、それもなければ開いている動画の所）。"""
    if S.state.get("videos_dir"):
        return str(S.state["videos_dir"])
    try:
        d = str(json.loads((PROJECT_ROOT / ".agent" / "config.json").read_text(encoding="utf-8-sig")).get("videos_dir") or "")
    except (OSError, json.JSONDecodeError):
        d = ""
    return d or (str(Path(S.state["video"]).parent) if S.state.get("video") else "")


def home_status() -> dict[str, Any]:
    """開いている動画の状態と、次にすること（ホーム。ROADMAP v2 の L2）。

    順番は「動画を選ぶ → コートを合わせる（基礎打ちの解析は合わせなしで先にできる）→ 解析する → 見る」。
    ``next`` は、その順でまだの最初のもの：video・calib・shots・view。練習の種類を選んだ基礎打ちの解析が済んでいて、
    コートを合わせていなければ drill_done（目的は済んでいるので、次を勧めない）。
    """
    from smash_speed import video_queue as vq
    from smash_speed.shot_list import SHOT_LIST_FILE

    out: dict[str, Any] = {"video": None, "calibrated": False, "provisional": False, "drill": {"done": False}, "shots": {"done": False},
                           "fastest": {"done": False}, "next": "video"}
    v = S.state.get("video")
    if S.meta is None or not v:
        return out
    stem = _name()
    out["video"] = Path(v).name
    out["other_name"] = stem if stem != Path(v).stem else None   # 同じ名前の別の動画の結果がある
    cam = load_camera()
    out["calibrated"] = bool(cam and not cam.get("error"))
    out["provisional"] = not out["calibrated"] and _provisional_path() is not None   # 確かめるだけでよい
    dd = vq.drill_dir(out_root(), stem)
    _settled(dd, "drill_stats.json")
    if (dd / vq.DRILL_DONE).exists():
        try:
            info = json.loads((dd / vq.DRILL_DONE).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            info = {}
        out["drill"] = {"done": True, "dir": str(dd), "n_hits": info.get("n_hits"),
                        "hits_per_min": info.get("hits_per_min"), "n_onsets": info.get("n_onsets"),
                        "duration_s": info.get("duration_s") or (float(S.meta.timestamps[-1]) if S.meta else None)}
        out["drill"]["highlights"] = _drill_highlights(dd)
    sd = Path(_shots_dir_for_video())
    _settled(sd, SHOT_LIST_FILE)
    if (sd / SHOT_LIST_FILE).exists():
        try:
            info = json.loads((sd / SHOT_LIST_FILE).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            info = {}
        same = Path(str(info.get("video") or "")).name.lower() == Path(v).name.lower()
        out["shots"] = {"done": same, "dir": str(sd), "n_shots": info.get("n_hits"), "n_rallies": info.get("n_rallies")}
    out["fastest"] = _fastest_status()
    out["next"] = "calib" if not out["calibrated"] else ("shots" if not out["shots"]["done"] else "view")
    if out["next"] == "calib" and out["drill"]["done"] and _practice_kind(dd):
        out["next"] = "drill_done"
    return out


def _practice_kind(dd: Path) -> bool:
    """基礎打ちの解析で、練習の種類（ドライブなど）を選んであるか。「そのほか」・決めていないときは False。"""
    from smash_speed.drill import DRILL_KINDS

    try:
        kind = json.loads((dd / "drill_stats.json").read_text(encoding="utf-8")).get("kind")
    except (OSError, json.JSONDecodeError, AttributeError):
        return False
    return kind in DRILL_KINDS and kind != "other"


def _fastest_status() -> dict[str, Any]:
    """「いちばん速いスマッシュ」の進み具合：候補の数と、詳しく解析したうちの最高（ありえない速さと、直した後まだのものは除く）。"""
    from smash_speed.batch import MAX_PLAUSIBLE_KMH

    d = Path(S.state.get("batch_dir") or str(out_root() / f"{_name()}_smashes"))
    try:
        cands = json.loads((d / "candidates.json").read_text(encoding="utf-8"))["candidates"]
        done = [c["result"] for c in cands if (c.get("result") or {}).get("kmh") and not _batch_stale(c["result"], S.state.get("calib"))]
        kmh = [float(r["kmh"]) for r in done]
    except (OSError, ValueError, KeyError, TypeError):
        return {"done": False}
    kmh = [v for v in kmh if v <= MAX_PLAUSIBLE_KMH]
    return {"done": bool(kmh), "n_candidates": sum(bool(c.get("smash_like") or c.get("too_fast")) for c in cands), "n_done": len(kmh), "best_kmh": max(kmh, default=None),
            "n_rest": sum(c.get("status") == "ok" and bool(c.get("smash_like") or c.get("too_fast")) and not c.get("result") for c in cands),
            "runs": [{k: r.get(k) for k in ("kmh", "ci_low_kmh", "ci_high_kmh", "same_low_kmh", "same_high_kmh")} for r in done]}


def _shots_dir_for_video() -> str:
    return S.state.get("shots_dir") or str(out_root() / f"{_name()}_shots")


@app.get("/api/home")
def home():
    return ok(**home_status(), out_problem=out_problem())


@app.get("/api/queue")
def queue():
    """動画のフォルダの動画と、解析の状態（まとめて解析。ROADMAP v2 の L3）。"""
    from smash_speed import video_queue as vq
    from smash_speed.shot_list import default_tracknet, tracknet_hint

    d = videos_dir()
    if not d or not Path(d).is_dir():
        return ok(videos_dir=d, items=[], error="動画のフォルダを選んでください。" if not d else "フォルダが見つかりません。")
    items = vq.list_videos(Path(d), out_root())
    model = default_tracknet(S.cfg()) is not None
    return ok(videos_dir=d, items=[it.to_dict() for it in items], out_root=str(out_root()), model=model,
              model_hint=None if model else tracknet_hint(S.cfg()), gpu=vq.on_gpu())


def _uses_model(b: dict[str, Any]) -> bool:
    """学習したモデルでシャトルを探すか（選んでいて、この PC で動かせるとき。動かせなければ、今の検出で探す）。"""
    from smash_speed.shot_list import default_tracknet

    return bool(b.get("model")) and default_tracknet(S.cfg()) is not None


_FRAME_COUNTS: dict[tuple, tuple[int, float] | None] = {}   # 動画（場所・大きさ・日時）→ コマ数と 1 コマの重さ。開いて調べるので覚えておく


def _drill_minutes(root: Path, model: bool) -> float:
    """開いている動画の、基礎打ちの解析にかかる分の目安。"""
    from smash_speed import video_queue as vq

    return len(S.meta.timestamps) * vq.frame_weight(S.meta.width, S.meta.height) / vq.drill_speed(root, model) / 60


def _frame_count(it: Any) -> tuple[int, float] | None:
    from smash_speed import video_queue as vq

    key = (it.path, it.size_mb, it.mtime)
    if key not in _FRAME_COUNTS:
        _FRAME_COUNTS[key] = vq.frame_count(Path(it.path))
    return _FRAME_COUNTS[key]


@app.get("/api/queue/times")
def queue_times():
    """まとめて解析の、動画ごとにかかる分の目安。コマ数を調べるのに動画を 1 本ずつ開くので、一覧とは別に返す。"""
    from smash_speed import video_queue as vq

    d = videos_dir()
    if not d or not Path(d).is_dir():
        return ok(minutes={})
    model = _uses_model({"model": request.args.get("model") == "1"})
    speed, shots, out = vq.drill_speed(out_root(), model), vq.shots_speed(model), {}
    for it in vq.list_videos(Path(d), out_root()):
        if request.args.get("again") == "1":
            vq.again(it)
        if it.done:
            continue
        n = _frame_count(it)
        if n:
            out[it.path] = round(vq.minutes_for(it, n[0], speed, shots, n[1]), 1)
    return ok(minutes=out)


@app.get("/api/task")
def task_running():
    """いま動いている処理（なければ ``task`` は None）。画面を開き直したとき・別の端末で開いたときに、様子を続けて見る。"""
    t = running_task()
    return ok(task=t.info() if t else None)


@app.get("/api/task/<tid>")
def task(tid: str):
    t = TASKS.get(tid)
    if t is None:
        return err("ありません", 404)
    since = int(request.args.get("since", 0))
    lines = t.lines[since:]
    return ok(**t.info(), lines=lines, n=since + len(lines))


@app.post("/api/task/<tid>/cancel")
def task_cancel(tid: str):
    t = TASKS.get(tid)
    if t:
        t.cancel()
    return ok()


@app.get("/api/onsets")
def onsets_result():
    t = TASKS.get(request.args.get("task", ""))
    rows = []
    for line in (t.lines if t else []):
        parts = line.split(",")
        if len(parts) == 2:
            try:
                rows.append([float(parts[0]), float(parts[1])])
            except ValueError:
                pass
    video = t.video if t else None
    if S.meta is not None and video == S.state.get("video"):       # 探している間に別の動画を開いたら、その動画の候補にしない
        S.state["onsets"] = {"video": S.meta.path, "rows": rows}
        S.save()
    return ok(rows=rows)


@app.get("/api/synth_info")
def synth_info():
    d = Path(S.state.get("synth_dir", ""))
    f = d / "truth.json"
    if not f.exists():
        return err("合成データがありません")
    info = json.loads(f.read_text(encoding="utf-8"))
    _remember_video()
    S.state.update(video=str(d / "synthetic.mp4"), calib=str(d / "calibration.json"), calib_video=str(d / "synthetic.mp4"),
                   audio=str(d / "synthetic.wav"), capture_fps=None, start=0.0, end=round(info["t_land_video_s"] + 0.15, 3),
                   shot=d.name + "_analysis", hitter={"x": round(info["hitter_xy"][0], 3), "y": round(info["hitter_xy"][1], 3)},
                   landing={"x": round(info["landing_xy"][0], 3), "y": round(info["landing_xy"][1], 3)},
                   roi=None, impact_method="auto")
    S.save()
    return ok(info=info)


# =============================================================================
# 保存先の大きさ
# =============================================================================
AUDIO_FILE = "audio.wav"     # 解析が動画から取り出した音。解析のたびに作り直すので、消しても結果は変わらない


def _audio_files() -> list[Path]:
    root = out_root()
    return [p for p in root.rglob(AUDIO_FILE) if p.is_file() and not p.is_symlink()] if root.is_dir() else []


@app.get("/api/storage")
def storage():
    """保存先の大きさと、消してよい音のファイル（``audio.wav`` だけ）の大きさ。"""
    root = out_root()
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) if root.is_dir() else 0
    wavs = _audio_files()
    sent = [p for p in UPLOAD_DIR.iterdir() if p.is_file()] if UPLOAD_DIR.is_dir() else []
    return ok(total=total, audio=sum(p.stat().st_size for p in wavs), n_audio=len(wavs), dir=str(root),
              uploads=sum(p.stat().st_size for p in sent), n_uploads=len(sent), uploads_dir=str(UPLOAD_DIR))


@app.post("/api/storage/clear_audio")
def clear_audio():
    """解析が取り出した音のファイルを消す（画面で確かめてから呼ぶ）。結果・コート合わせ・ラベル・動画には触らない。"""
    if busy():
        return err(BUSY_MESSAGE, 409)
    n = freed = 0
    for p in _audio_files():
        try:
            size = p.stat().st_size
            p.unlink()
        except OSError:          # 再生中など
            continue
        n, freed = n + 1, freed + size
    return ok(n=n, freed=freed)


# =============================================================================
# 結果
# =============================================================================
def _row(csv: Path) -> dict[str, Any] | None:
    try:
        r = pd.read_csv(csv).iloc[0].to_dict()
    except (OSError, pd.errors.ParserError, IndexError):
        return None
    return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()}


@app.get("/api/results")
def results():
    from smash_speed.safe_file import is_hidden

    rows = []
    for p in sorted(out_root().glob("**/result.csv"), key=lambda p: p.stat().st_mtime, reverse=True):
        r = _row(p)
        if r:
            r["dir"] = str(p.parent)
            r["mtime"] = p.stat().st_mtime
            r["hidden"] = is_hidden(p)
            rows.append(r)
    return ok(rows=rows)


@app.post("/api/results/hide")
def hide_result():
    """スマッシュ 1 本の結果を、一覧から外す・戻す。印を置くだけで、結果のファイルは消さない。"""
    from smash_speed.safe_file import HIDDEN_MARK

    q = request.get_json(force=True)
    p = _under_out_root(Path(str(q.get("dir") or "")) / "result.csv") if q.get("dir") else None
    if p is None or not p.is_file():
        return err("この結果は見つかりませんでした。「結果の一覧」を開き直してください。")
    mark = p.parent / HIDDEN_MARK
    try:
        if q.get("hide"):
            mark.touch()
        else:
            mark.unlink(missing_ok=True)
    except OSError:
        return err("保存先に書き込めませんでした。フォルダが読み取り専用でないか、つながっているかを確かめてください。")
    return ok()


@app.get("/api/sessions")
def sessions():
    """動画 1 本ずつの解析（基礎打ち・ショットの一覧）の一覧。新しい順。動画がもうなくても、レポートは見られる。"""
    from smash_speed import drill
    from smash_speed import video_queue as vq
    from smash_speed.drill_sure import rough_share
    from smash_speed.rally_report import REPORT_FILE

    def read(p: Path) -> dict[str, Any]:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    rows = []
    for kind, done in [*(("drill", p) for p in out_root().glob(f"drills/*/{vq.DRILL_DONE}")),
                       *(("shots", p) for p in out_root().glob(f"*_shots/{vq.SHOTS_DONE}"))]:
        d, info = done.parent, read(done)
        video = str(info.get("video") or "")
        row = {"kind": kind, "dir": str(d), "video": video, "name": Path(video).name if video else d.name,
               "video_exists": bool(video) and Path(video).is_file(), "mtime": done.stat().st_mtime, "report": (d / REPORT_FILE).exists()}
        if kind == "drill":
            st = read(d / drill.STATS_FILE)
            row.update(n=st.get("n_hits", info.get("n_hits")), longest=(st.get("streak_hits") or {}).get("max"),
                       rough=rough_share(d) is not None, label=drill.DRILL_KINDS.get(st.get("kind")))
        else:
            row.update(n=info.get("n_hits"), n_rallies=info.get("n_rallies"),
                       fastest=((info.get("by_type") or {}).get("smash") or {}).get("max_kmh"))    # ほかの種類の最高は、見つけまちがいが多い
        rows.append(row)
    return ok(rows=sorted(rows, key=lambda r: -r["mtime"]))


@app.get("/report/saved")
def report_saved():
    """前に解析した結果のレポート（``dir`` は ``/api/sessions`` の ``dir``。動画を開いていなくても見られる）。"""
    from smash_speed.practice_summary import DRILL_SUMMARY_FILE, SUMMARY_FILE
    from smash_speed.rally_report import REPORT_FILE
    from smash_speed.side_names import rename_in

    name = request.args.get("file") or REPORT_FILE
    if name not in (REPORT_FILE, SUMMARY_FILE, DRILL_SUMMARY_FILE):
        abort(404)
    d = request.args.get("dir") or ""
    p = _under_out_root(Path(d) / name)
    if p is None:
        abort(404)
    _renew_drill_report(p.parent)
    if name != REPORT_FILE:
        return _page(p)
    # 練習まとめへのリンクは、今開いている動画のものではなく、このレポートと同じフォルダのものにする
    html = p.read_text(encoding="utf-8")
    for f in (SUMMARY_FILE, DRILL_SUMMARY_FILE):
        html = html.replace(f'href="{f}"', f'href="/report/saved?dir={quote(d)}&amp;file={f}"')
    # 前の版が書いたレポートには「h の側」と残っている
    resp = make_response(rename_in(html, p.parent))
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/api/result")
def result():
    d = Path(request.args.get("dir") or S.state.get("last_result") or "")
    _settled(d, "result.csv")
    r = _row(d / "result.csv")
    if r is None:
        return err("結果がありません", 404)
    log = []
    fr = d / "fit_result.json"
    if fr.exists():
        log = json.loads(fr.read_text(encoding="utf-8")).get("log", [])
    files = {k: str(d / f) for k, f in (("image_fit", "image_fit.png"), ("speed_time", "speed_time.png"),
                                        ("trajectory", "trajectory.png"), ("overlay", "overlay_web.mp4"),
                                        ("overlay_raw", "overlay.mp4"), ("csv", "result.csv")) if (d / f).exists()}
    # 図と動画は result.csv の後に書く。「動画を作らない」で解析し直したときに残っている、前の回の動画は出さない
    made = (d / "result.csv").stat().st_mtime
    files = {k: p for k, p in files.items() if not k.startswith("overlay") or Path(p).stat().st_mtime >= made}
    return ok(row=r, log=log, files=files, dir=str(d), current=str(d) == S.state.get("last_result"))


# =============================================================================
# いちばん速いスマッシュを探す（一括解析）
# =============================================================================
def _batch_dir() -> Path | None:
    d = request.args.get("dir") or (body().get("dir") if request.method == "POST" else None) or S.state.get("batch_dir")
    if not d and S.state.get("video"):  # コマンドで探した結果も、決まった場所にあれば読む
        d = str(out_root() / f"{_name()}_smashes")
    return Path(d) if d else None


def _batch_stale(result: dict[str, Any] | None, calib: Any) -> bool:
    """詳しい解析の結果が、今の打つ人・着地点・コート合わせのものではないか（直した後、まだ解析していない）。"""
    if not result:
        return False
    if result.get("stale"):
        return True
    try:
        return (Path(result["dir"]) / "result.csv").stat().st_mtime < Path(calib).stat().st_mtime
    except (OSError, KeyError, TypeError):
        return False


@app.get("/api/batch")
def batch_get():
    d = _batch_dir()
    if d is None or not (d / "candidates.json").exists():
        return ok(candidates=[], info={}, dir=str(d) if d else None)
    data = json.loads((d / "candidates.json").read_text(encoding="utf-8"))
    for c in data["candidates"]:
        for k in ("thumb", "detections"):
            if c.get(k):
                c[k + "_path"] = str(d / c[k])
        c["stale"] = _batch_stale(c.get("result"), (data.get("info") or {}).get("calib"))
    return ok(candidates=data["candidates"], info=data.get("info", {}), dir=str(d))


@app.post("/api/batch/update")
def batch_update():
    """候補の打つ人・着地点（確認した値）や「詳しく解析する」の印を書き換える。"""
    from smash_speed.batch import load_candidates, save_candidates

    d = _batch_dir()
    if d is None or not (d / "candidates.json").exists():
        return err("候補がありません")
    b = body()
    cands, _ = load_candidates(d)
    by_id = {c.id: c for c in cands}
    for u in b.get("updates") or [b]:
        c = by_id.get(int(u.get("id", -1)))
        if c is None:
            continue
        for k in ("hitter", "landing"):
            if u.get(k):
                if k == "hitter" and u[k] != c.hitter:
                    c.hitter_source = ""  # 手で直した
                new = {"x": float(u[k]["x"]), "y": float(u[k]["y"])}
                if c.result and new != getattr(c, k):
                    c.result["stale"] = True      # 結果は直す前の位置のもの
                setattr(c, k, new)
        for k in ("selected", "confirmed"):
            if k in u:
                setattr(c, k, bool(u[k]))
        if c.confirmed and c.result and not c.result.get("stale") and "kmh" in c.result:
            c.result["confirmed"] = True          # 位置を変えずに確認した：今の結果がそのまま確認済みになる
    save_candidates(d, cands)
    return ok()


# =============================================================================
# ショットの一覧
# =============================================================================
def _shots_dir() -> str | None:
    d = request.args.get("dir") or (body().get("dir") if request.method == "POST" else None) or S.state.get("shots_dir")
    if not d and S.state.get("video"):  # コマンドで解析した結果も、決まった場所にあれば読む
        d = str(out_root() / f"{_name()}_shots")
    return d


def _label_stats(labels: list, video: str) -> dict[str, Any]:
    """正解ラベルの本数と、決まりの判定が合っていた割合（全部・この動画）。"""
    from smash_speed.shot_labels import label_summary, video_key

    def clean(r: dict[str, Any]) -> dict[str, Any]:
        num = lambda a: round(float(a), 4) if np.isfinite(a) else None  # noqa: E731
        return {**r, "rule_accuracy": num(r["rule_accuracy"]), "not_hit_rate": num(r["not_hit_rate"])}

    key = video_key(video)
    return {"all": clean(label_summary(labels)), "video": clean(label_summary([r for r in labels if r.video_name == key]))}


@app.get("/api/shots")
def shots_get():
    """``shots`` の結果（``shot_list.json`` と ``shots.csv``）。ショットは打った時刻の順。

    種類の正解ラベル（ROADMAP B6）は出力の場所の ``shot_labels.csv`` から付け直し、各ショットの ``truth`` に入れる。
    ``model`` は、学習したシャトルの検出（設定の ``detection.shot_list_model``。F1c）を使えるか（画面の選択肢を出すか）。
    使えないがモデルのファイルはあるときは、``model_hint`` に ONNX に書き出す手順（``shot_list.tracknet_hint``。K1）。
    """
    from dataclasses import asdict

    from smash_speed.shot_labels import LABELS_FILE, NOT_A_HIT, NOT_A_HIT_LABEL, match_labels, read_labels
    from smash_speed.shot_list import SHOT_LIST_FILE, default_tracknet, tracknet_hint
    from smash_speed.shots import SHOT_TYPE_LABELS, SHOTS_FILE, read_shots

    d = _shots_dir()
    if d:
        _settled(d, SHOT_LIST_FILE)
    from smash_speed.video_queue import on_gpu

    model = default_tracknet(S.cfg()) is not None
    hint = None if model else tracknet_hint(S.cfg())
    if not d or not (Path(d) / SHOT_LIST_FILE).exists() or not (Path(d) / SHOTS_FILE).exists():
        return ok(shots=[], info={}, dir=d, labels=SHOT_TYPE_LABELS, model=model, model_hint=hint, gpu=on_gpu())
    info = json.loads((Path(d) / SHOT_LIST_FILE).read_text(encoding="utf-8"))
    shots = read_shots(Path(d) / SHOTS_FILE)
    labels = read_labels(out_root() / LABELS_FILE)
    truth = match_labels(labels, info.get("video", ""), shots)
    fw = _footwork_rows(Path(d), info)
    rows = []
    for k, s in enumerate(shots):
        r = asdict(s)
        r["id"] = k
        r["label"] = SHOT_TYPE_LABELS.get(s.shot_type, s.shot_type)
        r["truth"] = truth.get(k)
        r["footwork"] = fw.get(k)
        rows.append(r)
    files = {k: str(Path(d) / f) for k, f in (("shots", SHOTS_FILE), ("rallies", "rallies.csv"), ("report", "report.html"),
                                              ("overlay", "overlay.mp4"), ("movement_svg", "movement.svg"), ("highlights", "highlights/highlights.mp4"),
                                              ("highlights_dir", "highlights"))
             if (Path(d) / f).exists()}
    # 正しい種類として選べるのは、labels の 8 種類（unknown のほか）と「打球ではない」（not_hit）
    return ok(shots=rows, info=info, dir=d, labels=SHOT_TYPE_LABELS, not_hit=NOT_A_HIT, not_hit_label=NOT_A_HIT_LABEL,
              files=files, model=model, model_hint=hint, gpu=on_gpu(), movement=_movement(Path(d)), camera_center=_center(info.get("calib")),
              label_stats=_label_stats(labels, info.get("video", "")))


def _center(calib: str | None) -> list[float] | None:
    """解析に使ったコート合わせのカメラの位置 [m]（画面で「手前・奥」と呼ぶのに使う）。読めなければ None。"""
    try:
        return load_calibration(calib)[0].center.round(2).tolist() if calib else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _movement(d: Path) -> dict[str, Any] | None:
    """選手ごとの移動距離・速さ・いた場所の割合（``movement.json``。この解析で選手の位置も出したときだけ）。

    画面で使わない細かい表（0.5 m のマスごとの時間）は除く。分布の図は ``files`` の ``movement_svg``。
    """
    from smash_speed.movement import load_movement, movement_stats

    try:
        m = load_movement(d)
    except (OSError, json.JSONDecodeError):
        return None
    if not m or not m.get("players"):
        return None
    st = movement_stats(m)
    for p in st["players"].values():
        p.pop("heatmap", None)
    return st


def _footwork_rows(d: Path, info: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """``footwork.csv`` の行（ショットの番号 → 値）。この解析でフットワークも出したとき（``shot_list.json`` の
    ``footwork``）だけ。前の解析の ``footwork.csv`` が残っていても使わない。"""
    from smash_speed.footwork import read_footwork

    if "footwork" not in info or "error" in info.get("footwork", {}):
        return {}
    tab = read_footwork(d)
    if tab is None:
        return {}
    out = {}
    for r in tab.to_dict("records"):
        out[int(r["shot_index"])] = {k: (None if isinstance(v, float) and not np.isfinite(v) else
                                         (v.item() if hasattr(v, "item") else v)) for k, v in r.items()}
    return out


@app.post("/api/shot_label")
def shot_label():
    """1 本のショットに種類の正解ラベルを付ける（``label`` が空なら消す）。``i`` は ``/api/shots`` の ``id``。"""
    from smash_speed.shot_labels import LABELS_FILE, set_label
    from smash_speed.shot_list import SHOT_LIST_FILE
    from smash_speed.shots import SHOTS_FILE, read_shots

    d = _shots_dir()
    if not d or not (Path(d) / SHOT_LIST_FILE).exists() or not (Path(d) / SHOTS_FILE).exists():
        return err("ショットの一覧がありません")
    b = body()
    shots = read_shots(Path(d) / SHOTS_FILE)
    k = int(b.get("i", -1))
    if not 0 <= k < len(shots):
        return err("そのショットはありません")
    label = b.get("label") or None
    if label == "unknown":
        return err("正解には種類（スマッシュ・クリアなど）を選んでください")
    video = json.loads((Path(d) / SHOT_LIST_FILE).read_text(encoding="utf-8")).get("video", "")
    try:
        labels = set_label(out_root() / LABELS_FILE, video, shots[k], label)
    except ValueError as e:
        return err(str(e))
    except OSError as e:  # Windows では、Excel などで開いているファイルは書き換えられない
        return err(f"{LABELS_FILE} に保存できませんでした。Excel などで開いていたら閉じてください（{e}）")
    return ok(id=k, truth=label, label_stats=_label_stats(labels, video))


# =============================================================================
# レポート・記録の推移のページ（rally_report・history が書いた HTML）
# =============================================================================
def _under_out_root(p: str | Path) -> Path | None:
    """出力の場所の中にあるファイルなら、その場所（``..`` やリンクで外に出るものは None）。"""
    root = out_root().resolve()
    try:
        q = Path(p).resolve()
    except (OSError, RuntimeError):
        return None
    return q if q.is_relative_to(root) and q.is_file() else None


def _renew_drill_report(d: Path) -> None:
    """前の版が書いた基礎打ちのレポートで、続いた本数が目安なのにそう書いていなければ、同じ結果から書き直す。"""
    from smash_speed import drill, drill_sure
    from smash_speed.rally_report import REPORT_FILE, write_drill_report

    if busy() or not (d / drill.STATS_FILE).exists() or drill_sure.rough_share(d) is None:
        return
    try:
        if 'id="rough"' not in (d / REPORT_FILE).read_text(encoding="utf-8"):
            write_drill_report(d, json.loads((d / drill.STATS_FILE).read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError) as e:       # 書き直せなくても、前のレポートは見られる
        app.logger.warning("レポートを書き直せませんでした: %s", e)


def _page(path: Path):
    resp = send_file(path, mimetype="text/html", conditional=False)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/report/shots")
def report_shots():
    """いま開いているショットの一覧の ``report.html``。古い解析でまだなければ、その場で書く。"""
    from smash_speed.rally_report import REPORT_FILE, write_report
    from smash_speed.shot_list import SHOT_LIST_FILE
    from smash_speed.shots import SHOTS_FILE

    d = _shots_dir()
    if not d or not (Path(d) / SHOT_LIST_FILE).exists() or not (Path(d) / SHOTS_FILE).exists():
        abort(404)
    if not (Path(d) / REPORT_FILE).exists() and _under_out_root(Path(d) / SHOTS_FILE):
        write_report(d, S.cfg().get("court"))
    p = _under_out_root(Path(d) / REPORT_FILE)
    if p is None:
        abort(404)
    return _page(p)


@app.post("/api/history")
def history_make():
    """出力の場所の下のショットの一覧と基礎打ちの解析をすべて集めて、``history.html``・``history.csv`` を書き直す
    （基礎打ちは練習の種類ごと・月ごと。ROADMAP v2 の G7）。"""
    from smash_speed.history import drill_history_rows, find_drill_sessions, find_sessions, write_history

    recounted = _recount_old_drills()
    rows, csv_path, _ = write_history(out_root())
    skipped: list[Any] = []       # 推移に入れなかった記録と理由（history.html の下にも出る）
    find_sessions(out_root(), skipped)
    drows = drill_history_rows(find_drill_sessions(out_root(), skipped))
    return ok(n_days=len(rows), n_videos=sum(r.get("n_videos") or 0 for r in rows), csv=str(csv_path),
              n_drills=len(drows), n_drill_months=len({r["month"] for r in drows}), n_recounted=len(recounted),
              skipped=[{"where": x.where, "reason": x.reason} for x in skipped])


@app.get("/report/history")
def report_history():
    """``/api/history`` で書いた ``history.html``（出力の場所の直下）。"""
    from smash_speed.history import HISTORY_HTML

    p = _under_out_root(out_root() / HISTORY_HTML)
    if p is None:
        abort(404)
    return _page(p)


# =============================================================================
# 基礎打ちの解析（ROADMAP v2 の G6。コート合わせなし）
# =============================================================================
def _drill_out() -> Path | None:
    from smash_speed import video_queue as vq

    v = S.state.get("video")
    return vq.drill_dir(out_root(), _name()) if v else None


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """表の行を JSON にできる形に（空の値は None）。"""
    return df.astype(object).where(df.notna(), None).to_dict("records")


def _drill_highlights(dd: Path) -> str | None:
    """基礎打ちの見どころの動画（K2。つないだ 1 本）。まだなければ None。"""
    hd = dd / "highlights"
    try:
        joined = json.loads((hd / "highlights.json").read_text(encoding="utf-8")).get("joined")
    except (OSError, ValueError, AttributeError):
        return None
    return str(hd / joined) if joined and (hd / joined).is_file() else None


@app.get("/api/drill")
def drill_result():
    """開いている動画の基礎打ちの解析の結果。前の解析が残っていれば、それをそのまま返す（解析し直さない）。

    返すもの：選べる練習の種類（``kinds``）、まとめ（``stats``：G5 の ``drill_stats.json``）、続いた打ち合いの表
    （``segments``：G4）、打った側の分け方（``sides``：G3）と人が直した所（``swap_all``・``streaks``：``drill_user``）。古い解析で ``drill_stats.json`` がなければ、その場で書く。
    """
    from smash_speed import drill, drill_sure, drill_user
    from smash_speed import video_queue as vq
    from smash_speed.shot_list import default_tracknet, tracknet_hint

    kinds = [{"id": k, "label": v} for k, v in drill.DRILL_KINDS.items()]
    minutes, minutes_model = [round(_drill_minutes(out_root(), m), 1) if S.meta is not None else None
                              for m in (False, True)]
    model = default_tracknet(S.cfg()) is not None
    start = dict(kinds=kinds, minutes=minutes, minutes_model=minutes_model, model=model, model_hint=None if model else tracknet_hint(S.cfg()),
                 gpu=vq.on_gpu())
    d = _drill_out()
    v = S.state.get("video")
    default_kind = drill.load_drill_kind(Path(v).stem) if v else None
    if d is not None:
        _settled(d, drill.STATS_FILE)
    recounted = _recount_old_drills()          # 比べる相手の前の練習も、いっしょにそろえる
    if d is None or not (d / drill.DETECT_INFO_FILE).exists() or not (d / drill.HITS_FILE).exists():
        return ok(done=False, kind=default_kind, **start)
    if not (d / drill.STATS_FILE).exists() and _under_out_root(d / drill.HITS_FILE):
        unfinished = (d / vq.DRILL_STARTED).exists()
        drill.summarize_dir(d, progress=lambda m: None)
        if unfinished:                     # 見るために書いただけ。「まとめて解析」では、まだ途中のものとして続きを進める
            (d / vq.DRILL_STARTED).touch()
    try:
        stats = json.loads((d / drill.STATS_FILE).read_text(encoding="utf-8"))
        info = json.loads((d / drill.DETECT_INFO_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return err("前の解析の結果が読めませんでした。「解析し直す」を押してください。")
    seg = pd.read_csv(d / drill.SEGMENTS_FILE) if (d / drill.SEGMENTS_FILE).exists() else pd.DataFrame()
    sides = {}
    if (d / drill.SIDES_INFO_FILE).exists():
        try:
            sides = json.loads((d / drill.SIDES_INFO_FILE).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            sides = {}
    return ok(done=True, dir=str(d), **start, kind=stats.get("kind") or default_kind, stats=drill_sure.mark(stats, d),
              segments=_records(seg), sides={"split": sides.get("split"), "n_sided": sides.get("n_sided"), **drill_user.load(d)},
              analysed_at=(d / drill.DETECT_INFO_FILE).stat().st_mtime, elapsed_s=info.get("elapsed_s"),
              warnings=info.get("video_warnings") or [], highlights=_drill_highlights(d), recounted=d in recounted)


@app.get("/api/drill/previous")
def drill_previous():
    """開いている動画の基礎打ちの数字と、同じ種類の前の練習（撮った日がいちばん近い前の回）の数字。なければ ``previous`` は None。

    数え方は「日ごとの記録」と同じ（``history``）：テンポの代表値を同じ種類の中でそろえ、同じ動画の古い解析は数えない。
    打球の数え方の版やシャトルの見つけ方が違う回は、数え方の違いが練習の違いに見えるので、相手にしない。
    """
    from smash_speed.history import drill_history_rows, find_drill_sessions

    d = _drill_out()
    if d is None:
        return ok(previous=None)
    sessions = find_drill_sessions(out_root())
    at = next((i for i, s in enumerate(sessions) if s.path.resolve() == d.resolve()), None)
    if at is None or not sessions[at].kind:                 # 種類を決めていない練習どうしは、比べても意味がない
        return ok(previous=None, apart=[])
    rows = drill_history_rows(sessions)
    before = [r for r in rows[:at] if all(r[k] == rows[at][k] for k in ("kind", "hits_version", "detector"))]
    # 同じ種類なのに、見つけ方が違って比べられない前の練習（解析し直せば比べられる）
    apart = [{k: r[k] for k in ("date", "video", "hits_version", "detector")} for r in rows[:at] if r["kind"] == rows[at]["kind"] and r not in before]
    return ok(previous=before[-1] if before else None, now=rows[at], n_before=len(before), apart=apart)


@app.post("/api/drill/kind")
def drill_kind():
    """練習の種類だけを変えて、まとめとレポートを書き直す（シャトルの検出はし直さない。すぐ終わる）。"""
    from smash_speed import drill

    k = body().get("kind")
    if k not in drill.DRILL_KINDS:
        return err("練習の種類を選んでください")
    d = _drill_out()
    if d is None or not (d / drill.HITS_FILE).exists() or _under_out_root(d / drill.HITS_FILE) is None:
        return err("先に「基礎打ちを解析する」を押してください。")
    stats = drill.summarize_dir(d, kind=k, progress=lambda m: None)
    return ok(kind=stats.get("kind"))


@app.post("/api/drill/swap_sides")
def drill_swap_sides():
    """打った側（手前・奥、または左・右）を入れかえて、まとめとレポートを書き直す。もう一度押すと元に戻る。

    ``i``（``drill_segments.csv`` の行）があればその打ち合いだけ、なければ動画全体。解析し直しても残る（``drill_user``）。
    """
    from smash_speed import drill, drill_user

    d = _drill_out()
    if d is None or not (d / drill.HITS_FILE).exists() or _under_out_root(d / drill.HITS_FILE) is None:
        return err("先に「基礎打ちを解析する」を押してください。")
    if busy():           # 解析が書いている途中の表を書きかえない
        return err(BUSY_MESSAGE, 409)
    i = body().get("i")
    try:
        user = drill_user.swap(d, None if i is None else int(i))
    except ValueError as e:
        return err(str(e))
    _drill_summary_again(d)
    return ok(**user)


def _drill_summary_again(d: Path) -> None:
    """人が直した後に、練習の種類は変えずに、まとめとレポートを書き直す。"""
    from smash_speed import drill

    try:
        kind = json.loads((d / drill.STATS_FILE).read_text(encoding="utf-8")).get("kind")
    except (OSError, json.JSONDecodeError):
        kind = None
    drill.summarize_dir(d, kind=kind, progress=lambda m: None)


_RECOUNT_LOCK = threading.Lock()


def _recount_old_drills() -> list[Path]:
    """打球は今と同じ見つけ方で、続いた打ち合いの数え方だけが古い結果を、今の数え方でまとめ直す（1 本 1 秒かからない）。直した場所を返す。

    アプリを新しくした後、前の練習とそのまま比べられるようにする。人が直した所は打球の表にあるので残る。
    解析が動いている間と、途中で止まった解析の結果には触らない。
    """
    from smash_speed import drill
    from smash_speed import video_queue as vq

    done: list[Path] = []
    if busy():
        return done
    with _RECOUNT_LOCK:
        for p in sorted((out_root() / vq.DRILL_DIR).glob(f"*/{drill.DETECT_INFO_FILE}")):
            d = p.parent
            try:
                version = int(json.loads(p.read_text(encoding="utf-8")).get("hits_version") or 1)
                if not drill.SEGMENTS_ONLY_SINCE <= version < drill.HITS_VERSION or _under_out_root(d / drill.HITS_FILE) is None:
                    continue
                # シャトルの表がないと区切りを作り直せず、版も古いまま残る（開くたびにくり返さない）
                if vq.drill_unfinished(out_root(), d.name) or not (d / drill.DETECTIONS_FILE).exists():
                    continue
                st = (d / drill.STATS_FILE).stat()
                _drill_summary_again(d)
                os.utime(d / drill.STATS_FILE, ns=(st.st_atime_ns, st.st_mtime_ns))
                done.append(d)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):     # 壊れた記録・足りない表は、前のまま見せる
                continue
    return done


@app.post("/api/drill/edit_hit")
def drill_edit_hit():
    """数えまちがえた打球を直す：時刻 ``t`` に打っている（``hit`` が真）・打っていない。区切り・まとめ・レポートも直す。

    返す ``i`` は、直した後にその時刻が入る打ち合い（``drill_segments.csv`` の行。なければいちばん近いもの、1 つもなければ None）。
    """
    from smash_speed import drill, drill_user

    d = _drill_out()
    if d is None or not (d / drill.HITS_FILE).exists() or _under_out_root(d / drill.HITS_FILE) is None:
        return err("先に「基礎打ちを解析する」を押してください。")
    if busy():
        return err(BUSY_MESSAGE, 409)
    b = body()
    try:
        t = float(b["t"])
        drill_user.edit_hit(d, t, bool(b.get("hit")))
    except (KeyError, TypeError):
        return err("時刻がありません")
    except ValueError as e:
        return err(str(e))
    _drill_summary_again(d)
    seg = pd.read_csv(d / drill.SEGMENTS_FILE)
    away = np.maximum(0, np.maximum(seg.t_start - t, t - seg.t_end))
    return ok(i=int(away.idxmin()) if len(seg) else None)


@app.get("/api/drill_scene")
def drill_scene():
    """続いた打ち合い 1 回の場面（``i`` は ``drill_segments.csv`` の行）。

    ショットの一覧の場面と同じ形の ``frames``（``[コマ, 時刻, x, y]``。見えないコマは x・y が None）を、
    打ち合いの 1.2 秒前から 2 秒後まで（となりの打ち合いの手前まで）返す。端の打球の見落としにも気付けるように。
    長い打ち合いは 1 秒に 30 コマほどに間引く。``hits`` は打った時刻と側。
    """
    from smash_speed import drill
    from smash_speed.shot_list import DETECTIONS_FILE

    d = _drill_out()
    if d is None or not (d / drill.SEGMENTS_FILE).exists() or not (d / DETECTIONS_FILE).exists():
        return err("続いた打ち合いの表がありません")
    seg = pd.read_csv(d / drill.SEGMENTS_FILE)
    k = int(request.args.get("i", -1))
    if not 0 <= k < len(seg):
        return err("その打ち合いはありません")
    r = seg.iloc[k]
    t0, t1 = float(r.t_start) - 1.2, float(r.t_end) + 2.0
    if k > 0:
        t0 = max(t0, min(float(seg.t_end[k - 1]) + 0.1, float(r.t_start) - 0.3))
    if k + 1 < len(seg):
        t1 = min(t1, max(float(seg.t_start[k + 1]) - 0.1, float(r.t_end) + 0.3))
    df = pd.read_csv(d / DETECTIONS_FILE)
    a = df[(df.timestamp >= t0) & (df.timestamp <= t1)]
    if len(a) > 1:
        fps = (len(a) - 1) / max(1e-6, float(a.timestamp.iloc[-1] - a.timestamp.iloc[0]))
        a = a.iloc[::max(1, int(round(fps / 30)))]
    frames = [[int(q.frame), round(float(q.timestamp), 4)]
              + ([round(float(q.x_px), 1), round(float(q.y_px), 1)] if q.visible > 0 else [None, None])
              for q in a.itertuples()]
    hits = pd.read_csv(d / drill.HITS_FILE)
    hits = hits[(hits.t >= float(r.t_start) - 0.05) & (hits.t <= float(r.t_end) + 0.05)]
    side = hits["side"] if "side" in hits else pd.Series([""] * len(hits), index=hits.index)
    return ok(i=k, t_start=float(r.t_start), t_end=float(r.t_end), n_hits=int(r.n_hits), frames=frames,
              hits=[[round(float(t), 3), "" if pd.isna(sd) else str(sd)] for t, sd in zip(hits.t, side)],
              image_size=[S.meta.width, S.meta.height] if S.meta is not None else None)


@app.get("/report/drill")
def report_drill():
    """開いている動画の基礎打ちのレポート（G5 の ``report.html``）。"""
    from smash_speed.rally_report import REPORT_FILE

    d = _drill_out()
    p = _under_out_root(d / REPORT_FILE) if d is not None else None
    if p is None or not p.exists():
        abort(404)
    _renew_drill_report(d)
    return _page(p)


@app.get("/report/summary.html")
@app.get("/report/drill_summary.html")
def report_summary():
    """レポートの上のリンクから開く、1 枚の練習まとめ（印刷・スマホ用。``practice_summary``）。"""
    drill = request.path.endswith("drill_summary.html")
    d = _drill_out() if drill else _shots_dir()
    p = _under_out_root(Path(d) / Path(request.path).name) if d else None
    if p is None:
        abort(404)
    return _page(p)


@app.get("/api/shot_view")
def shot_view():
    """1 本のショットの場面と軌道（ROADMAP B5c）。

    ``i`` は ``/api/shots`` の ``id``。返すもの：場面に使うコマの番号、当てはめた軌道（コートの座標と画像の上の点）、
    打点・着地点、打ってから次の打球までのシャトルの検出（画像の上の点）、場面を前後に送れるコマの並び
    （``frames``：打つ 0.8 秒前から次の打球までの ``[コマ, 時刻, x, y]``。見えないコマは x・y が None）。
    """
    from smash_speed.physics import PhysicsParams
    from smash_speed.pipeline import _camera_for_video
    from smash_speed.shot_list import DETECTIONS_FILE, SHOT_LIST_FILE
    from smash_speed.shots import SHOTS_FILE, read_shots

    d = _shots_dir()
    if not d or not (Path(d) / SHOTS_FILE).exists():
        return err("ショットの一覧がありません")
    shots = read_shots(Path(d) / SHOTS_FILE)
    k = int(request.args.get("i", -1))
    if not 0 <= k < len(shots):
        return err("そのショットはありません")
    s = shots[k]
    t_next = shots[k + 1].t_hit_s if k + 1 < len(shots) else None
    traj = s.trajectory(PhysicsParams.from_config(S.cfg()))
    pts: list[list[float]] = []
    pts_t: list[float] = []
    if traj is not None:
        t, p = traj["t"], traj["pos"]
        if t_next is not None:  # 次の打球より後は描かない（打ち返されている）
            n = max(int(np.searchsorted(t, t_next)), 2)
            t, p = t[:n], p[:n]
        step = max(1, len(p) // 80)
        pts = p[::step].tolist() + [p[-1].tolist()]
        pts_t = t[::step].tolist() + [float(t[-1])]
        t_end = float(t[-1])
    else:
        t_end = t_next if t_next is not None else s.t_hit_s + 1.0
    if S.camera is None and S.state.get("calib"):
        load_camera()
    cam = S.camera
    if cam is None and S.meta is not None:      # 仮の合わせで作った一覧など。解析に使った合わせで描く
        try:
            cam = _camera_for_video(load_calibration(json.loads((Path(d) / SHOT_LIST_FILE).read_text(encoding="utf-8"))["calib"])[0], S.meta)
        except (OSError, ValueError, KeyError, TypeError, AnalysisError):
            pass
    uv = []
    if cam is not None and pts:
        uv = [[float(u), float(v)] if np.isfinite([u, v]).all() else None
              for u, v in cam.project(np.array(pts, float))]
    det, frame, frames = [], None, []
    if (Path(d) / DETECTIONS_FILE).exists():
        df = pd.read_csv(Path(d) / DETECTIONS_FILE)
        if len(df):
            # 場面は打ってから少し後（0.1 秒）のコマ。打った瞬間はシャトルが人と重なりやすい
            t_show = min(s.t_hit_s + 0.1, t_end)
            frame = int(df.frame.iloc[int(np.argmin(np.abs(df.timestamp.to_numpy() - t_show)))])
            w = df[(df.timestamp >= s.t_hit_s - 0.05) & (df.timestamp <= t_end + 0.05) & (df.visible > 0)]
            det = [[round(float(r.timestamp), 4), round(float(r.x_px), 1), round(float(r.y_px), 1)] for r in w.itertuples()]
            # 前後に送れる・再生するコマ：打つ 0.8 秒前（構えと振り）から、次の打球（または軌道の終わり）まで
            a = df[(df.timestamp >= s.t_hit_s - 0.8) & (df.timestamp <= t_end + 0.05)]
            frames = [[int(r.frame), round(float(r.timestamp), 4)]
                      + ([round(float(r.x_px), 1), round(float(r.y_px), 1)] if r.visible > 0 else [None, None])
                      for r in a.itertuples()]
    if frame is None and S.meta is not None:
        frame = int(round(s.t_hit_s * S.meta.fps_meta))
    r3 = lambda v: None if v is None else round(float(v), 3)  # noqa: E731
    # ダブルス：打った瞬間の 4 人の立ち位置（上から見た図に出す）
    people = []
    if s.hitter_id and (Path(d) / "players.csv").exists():
        from smash_speed.player_ids import player_label

        pl = pd.read_csv(Path(d) / "players.csv")
        near = pl[(pl.t - s.t_hit_s).abs() <= 0.2]
        if len(near):
            near = near.loc[(near.t - s.t_hit_s).abs().groupby([near.side, near.player]).idxmin()]
            people = [{"id": player_label(r.side, r.player), "x": r3(r.x), "y": r3(r.y)} for r in near.itertuples()
                      if np.isfinite([r.x, r.y]).all()]
    return ok(id=k, frame=frame, t_hit_s=s.t_hit_s, t_end_s=t_end, people=people,
              hit=[r3(s.hit_x_m), r3(s.hit_y_m), r3(s.hit_z_m)] if s.hit_point is not None else None,
              land=[r3(s.land_x_m), r3(s.land_y_m)] if s.land_x_m is not None and s.land_y_m is not None else None,
              hitter=[r3(s.hitter_x_m), r3(s.hitter_y_m)] if s.hitter_x_m is not None and s.hitter_y_m is not None else None,
              path=[[round(float(c), 3) for c in p] for p in pts], path_t=[round(float(v), 4) for v in pts_t],
              path_px=uv, detections=det, frames=frames,
              court=[[a[:2].tolist(), b[:2].tolist()] for a, b, kind in court_segments(S.cfg()) if kind == "line"],
              image_size=[S.meta.width, S.meta.height] if S.meta is not None else None)


# =============================================================================
# アノテーション
# =============================================================================
@app.get("/api/labels")
def labels_get():
    d = Path(request.args.get("dir", ""))
    f = d / "labels.csv"
    init = request.args.get("init")
    src = f if f.exists() else (Path(init) if init and Path(init).exists() else None)
    if src is None:
        return ok(rows=[], source=None)
    from smash_speed.annotate import normalize_labels
    df = normalize_labels(pd.read_csv(src))
    rows = []
    for r in df.itertuples():
        vis = int(r.visible) if r.visible == r.visible else -1
        rows.append({"frame": int(r.frame), "x": None if r.x_px != r.x_px else float(r.x_px),
                     "y": None if r.y_px != r.y_px else float(r.y_px), "visible": vis,
                     "event": r.event if isinstance(r.event, str) else "",
                     "source": getattr(r, "source", "") if isinstance(getattr(r, "source", ""), str) else ("init" if src != f else "")})
    if src != f:
        for r in rows:
            if r["visible"] == 0:
                r["visible"] = -1  # 検出できなかったフレームは「未ラベル」として扱う
            r["source"] = "init" if r["visible"] == 1 else ""
    return ok(rows=rows, source=str(src))


@app.post("/api/labels")
def labels_save():
    if S.meta is None:
        return err("動画を開いてください")
    from smash_speed.annotate import AnnotationState, save_labels
    b = body()
    rows = sorted(b.get("rows", []), key=lambda r: r["frame"])
    if not rows:
        return err("ラベルがありません")
    frames = np.array([r["frame"] for r in rows])
    st = AnnotationState(frames, S.meta.timestamps[frames])
    for k, r in enumerate(rows):
        st.visible[k] = int(r.get("visible", -1))
        st.x[k] = r["x"] if r.get("x") is not None else np.nan
        st.y[k] = r["y"] if r.get("y") is not None else np.nan
        st.source[k] = r.get("source", "")
        st.event[k] = r.get("event", "")
    d = Path(b["dir"])
    save_labels(st, d, Path(S.meta.path).stem, S.meta, b.get("start"), b.get("end"))
    return ok(path=str(d / "labels.csv"))


# フォームを比べる画面（ROADMAP E4）
form_api.install(app, out_root, lambda: S.state, start_task, python_exe, busy)
label_api.install(app, out_root, lambda: S.state)


# =============================================================================
# 起動
# =============================================================================
def _port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


QUIT_CLOSED_S = 120.0       # 画面を閉じてから終了するまで
QUIT_SILENT_S = 3600.0      # 閉じた合図がないまま返事がなくなってから（ブラウザがタブを休ませると、開いたままでも返事が止まる）
WATCH_EVERY_S = 15.0


def _should_quit(now: float, last_look: float) -> bool:
    """画面がもう開いていなさそうなら True。``last_look`` は前に見た時刻。

    前に見てから長く空いたときは、PC がスリープしていた。画面は開いたままのはずなので、数え直す。
    """
    if not S.last_ping:
        return False
    if now - last_look > WATCH_EVERY_S * 4:
        S.last_ping = now
    return now - S.last_ping > (QUIT_CLOSED_S if S.left else QUIT_SILENT_S)


def _watchdog() -> None:
    """ブラウザを閉じて 2 分たち、実行中の処理もなければ終了する（裏にサーバーが残り続けないように）。"""
    last = time.time()
    while True:
        time.sleep(WATCH_EVERY_S)
        now = time.time()
        if _should_quit(now, last) and not busy():
            os._exit(0)
        last = now


def _is_this_app(port: int) -> bool:
    """そのポートで動いているのがこのアプリか。返事が遅いだけのときは、このアプリとみなす（2 つ起動しないように）。"""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        c.request("GET", "/api/ping")
        return json.loads(c.getresponse().read(10000)).get("app") == APP_ID
    except TimeoutError:
        return True
    except (OSError, http.client.HTTPException, ValueError, AttributeError):
        return False
    finally:
        c.close()


def _choose_port(port: int | None, remote: bool = False) -> tuple[int, bool]:
    """使うポートと、そこでもうこのアプリが動いているか。決まりのポートをほかのソフトが使っていれば、次の番号を使う。"""
    first = port or DEFAULT_PORT
    for p in [first] if port or remote else range(first, first + 10):
        if not _port_in_use(p):
            return p, False
        if _is_this_app(p):
            return p, True
    raise SystemExit(f"ほかのソフトが、このアプリの使う番号（ポート {first}）を使っているため、起動できません。"
                     "そのソフトを終了するか、PC を再起動してから、もう一度起動してください。")


def main(open_browser: bool = True, port: int | None = None, remote: bool = False) -> None:
    """アプリを起動する。

    Args:
        remote: 離れた端末（Tailscale でつないだスマホ・PC）からも使えるようにする。合言葉が必要で、
            ブラウザを閉じても自動では終了しない（いつでも離れた端末から使えるように）
    """
    port, running = _choose_port(port, remote)
    url = f"http://127.0.0.1:{port}/"
    if running:
        # すでに起動している場合は、ブラウザで開くだけ
        if open_browser:
            webbrowser.open(url)
        return
    if remote:
        from smash_speed.webapp.remote import load

        if load() is None:
            raise SystemExit("合言葉が決まっていません。先に python -m smash_speed.webapp --set-passphrase を実行してください")
        REMOTE.enabled = True
    else:
        threading.Thread(target=_watchdog, daemon=True).start()
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    # remote のときは全部のネットワークで待ち受け、入口（REMOTE）で Tailscale の端末以外を断る
    app.run(host="0.0.0.0" if remote else "127.0.0.1", port=port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    from smash_speed.webapp import parse_args

    _a = parse_args()
    main(open_browser=not _a.no_browser, port=_a.port, remote=_a.remote)
