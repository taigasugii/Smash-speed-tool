"""新しい動画をまとめて解析する（ROADMAP v2 の L3）。

動画のフォルダの中の、まだ解析していない動画を一覧にし、選んだものを順に解析する：

- 基礎打ちの解析（``smash_speed.drill``。コート合わせなしで、打球の数・時刻）。出力は ``<保存先>/drills/<動画の名前>``
- その動画のコート合わせ（``<保存先>/<動画の名前>_calibration.json``。GUI の手順 2 で保存する所）があれば、
  なければ仮の合わせ（``<保存先>/drills/<動画の名前>/calibration_agent.json``。モデルが作ったもの）があれば、
  ショットの一覧（``smash-speed shots``）。出力は ``<保存先>/<動画の名前>_shots``（GUI と同じ）

「解析した」は、それぞれの最後に書くファイル（``drill_detect.json``・``shot_list.json``）があるかで決める。途中で止めた動画は
そのファイルがないので「まだ」のままで、もう一度始めると、その動画の最初から解析し直す（終わった動画はとばす）。
GUI の「まとめて解析」から、人が押したときだけ動く（夜のエージェントとは関係しない）。
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".avi", ".mkv")
DRILL_DIR = "drills"
DRILL_DONE = "drill_detect.json"       # ``drill.DETECT_INFO_FILE``
SHOTS_DONE = "shot_list.json"          # ``shot_list.SHOT_LIST_FILE``


def drill_dir(out_root: Path, stem: str) -> Path:
    return Path(out_root) / DRILL_DIR / stem


def shots_dir(out_root: Path, stem: str) -> Path:
    return Path(out_root) / f"{stem}_shots"


# --- 出力の名前（同じ名前の別の動画を分ける）-------------------------------------------

_FRAMES: dict[tuple[str, int, int], int | None] = {}


def _n_frames(video: str | Path) -> int | None:
    """動画のコマ数（ファイルの見出しから。すぐ終わる）。読めなければ None。"""
    try:
        st = os.stat(video)
    except OSError:
        return None
    key = (os.path.normcase(str(video)), st.st_size, st.st_mtime_ns)
    if key not in _FRAMES:
        import cv2

        cap = cv2.VideoCapture(str(video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        cap.release()
        _FRAMES[key] = n if n > 0 else None
    return _FRAMES[key]


def _owners(out_root: Path, name: str) -> list[dict[str, Any]]:
    """その名前の出力（解析の結果・コート合わせ）に書いてある、もとの動画。"""
    out = []
    for p in (drill_dir(out_root, name) / DRILL_DONE, shots_dir(out_root, name) / SHOTS_DONE,
              Path(out_root) / f"{name}_smashes" / "candidates.json", Path(out_root) / f"{name}_calibration.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            d = d.get("info", d)
            if d.get("video"):
                out.append(d)
        except (OSError, ValueError, AttributeError):
            continue
    return out


def _same_video(video: Path, owner: dict[str, Any]) -> bool | None:
    """同じ場所か、コマ数が同じなら同じ動画（動かした・写したもの）。調べられなければ None。"""
    if os.path.normcase(os.path.abspath(owner["video"])) == os.path.normcase(os.path.abspath(video)):
        return True
    whole = owner.get("start_s") is None and owner.get("end_s") is None
    n0 = owner.get("n_frames") if whole else None
    n0 = n0 or _n_frames(owner["video"])
    n = _n_frames(video) if n0 else None
    return None if not n0 or not n else abs(n - n0) <= max(5, 0.02 * n0)


def output_name(video: str | Path, out_root: str | Path) -> str:
    """この動画の出力に使う名前。ふつうは動画の名前（``IMG_1234``）。

    その名前の出力が、中身の違う別の動画のものだと分かるときだけ ``IMG_1234~2`` のように番号を付ける（別のフォルダ・別のスマホの
    同じ名前の動画で、結果とコート合わせを取り違えないように）。分からないときは今までどおり動画の名前を使う。
    """
    video, stem = Path(video), Path(video).stem
    for k in range(1, 100):
        name = stem if k == 1 else f"{stem}~{k}"
        same = [_same_video(video, o) for o in _owners(Path(out_root), name)]
        if True in same or False not in same:
            return name
    return stem


def calib_path(out_root: Path, stem: str) -> Path:
    """使うコート合わせ：人の合わせ、なければ仮の合わせ（どちらもなければ人の合わせの場所）。"""
    from smash_speed.calibration.io import find_calibration, human_calibration_path

    found, _ = find_calibration(out_root, stem)
    return found or human_calibration_path(out_root, stem)


@dataclass
class QueueItem:
    """フォルダの中の動画 1 本と、その解析の状態。"""

    path: str
    name: str
    size_mb: float
    mtime: float
    drill_done: bool
    has_calib: bool
    shots_done: bool
    todo: list[str] = field(default_factory=list)   # まだの解析（"drill"・"shots"）
    calib_provisional: bool = False                 # コート合わせが仮の合わせ（モデルが作ったもの）

    @property
    def done(self) -> bool:
        return not self.todo

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "done": self.done}


def item_for(video: Path, out_root: Path) -> QueueItem:
    """動画 1 本の状態。"""
    video = Path(video)
    stem = output_name(video, out_root)
    drill = (drill_dir(out_root, stem) / DRILL_DONE).exists()
    from smash_speed.calibration.io import find_calibration

    found, provisional = find_calibration(out_root, stem)
    cal = found is not None
    shots = (shots_dir(out_root, stem) / SHOTS_DONE).exists()
    todo = ([] if drill else ["drill"]) + (["shots"] if cal and not shots else [])
    st = video.stat()
    return QueueItem(str(video), video.name, round(st.st_size / 2 ** 20, 1), st.st_mtime, drill, cal, shots, todo,
                     provisional)


def list_videos(videos_dir: Path, out_root: Path) -> list[QueueItem]:
    """フォルダの中の動画（直下だけ）を、撮った・保存した順（ファイルの時刻の古い順）に。"""
    d = Path(videos_dir)
    if not d.is_dir():
        return []
    vids = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    return [item_for(p, out_root) for p in sorted(vids, key=lambda p: (p.stat().st_mtime, p.name))]


def commands(item: QueueItem, out_root: Path, cli: Callable[..., list[str]], model: bool = False,
             python: str | None = None) -> list[list[str]]:
    """動画 1 本のまだの解析のコマンド（基礎打ちの解析 → ショットの一覧の順）。

    Args:
        cli: ``smash-speed`` のサブコマンドのコマンド列を作る関数（GUI の ``server.cli``）
        model: 学習したモデル（設定の ``detection.shot_list_model``）でシャトルを探す（なければ今の検出）
        python: 基礎打ちの解析を動かす Python（省略時はこの Python）
    """
    stem = output_name(item.path, out_root)
    out: list[list[str]] = []
    if "drill" in item.todo:
        cmd = [python or sys.executable, "-m", "smash_speed.drill", item.path, "--out", str(drill_dir(out_root, stem))]
        out.append(cmd + ([] if model else ["--baseline-detector"]))
    if "shots" in item.todo:
        cmd = cli("shots", "--video", item.path, "--calib", calib_path(out_root, stem), "--out", shots_dir(out_root, stem))
        out.append(cmd + ([] if model else ["--baseline-detector"]))
    return out
