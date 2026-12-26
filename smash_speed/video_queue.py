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
DRILL_STATS = "drill_stats.json"      # ``drill.STATS_FILE``（基礎打ちの解析が最後に書く）
DRILL_STARTED = "_started"            # 画面から始めた印。これより新しい ``DRILL_STATS`` がなければ、途中で止まっている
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


def mark_started(out_root: Path, name: str) -> None:
    """基礎打ちの解析を始める印を付ける（まだ結果のない動画だけ。解析し直しは、止めれば前の結果に戻る）。"""
    d = drill_dir(out_root, name)
    if not (d / DRILL_DONE).exists() or drill_unfinished(out_root, name):
        d.mkdir(parents=True, exist_ok=True)
        (d / DRILL_STARTED).write_text("", encoding="utf-8")


def drill_unfinished(out_root: Path, name: str) -> bool:
    """基礎打ちの解析が途中で止まっているか（シャトルは探し終えたかもしれない）。印のない前からの結果は、止まっていないとみなす。"""
    d = drill_dir(out_root, name)
    try:
        t = (d / DRILL_STARTED).stat().st_mtime_ns
    except OSError:
        return False
    try:
        return (d / DRILL_STATS).stat().st_mtime_ns < t
    except OSError:
        return True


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
    drill_partial: bool = False                     # 基礎打ちの解析が、シャトルを探し終えた後で止まっている
    calib_provisional: bool = False                 # コート合わせが仮の合わせ（モデルが作ったもの）
    drill_old: bool = False                         # 打球の見つけ方が今と違う版の結果（解析し直さないと、新しい結果と比べられない）
    drill_model: bool = False                       # 練習させた見つけ方（学習したモデル）でシャトルを探した結果

    @property
    def done(self) -> bool:
        return not self.todo

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "done": self.done}


def item_for(video: Path, out_root: Path) -> QueueItem:
    """動画 1 本の状態。"""
    video = Path(video)
    stem = output_name(video, out_root)
    found_shuttle = (drill_dir(out_root, stem) / DRILL_DONE).exists()
    drill = found_shuttle and not drill_unfinished(out_root, stem)
    from smash_speed.calibration.io import find_calibration

    found, provisional = find_calibration(out_root, stem)
    cal = found is not None
    shots = (shots_dir(out_root, stem) / SHOTS_DONE).exists()
    todo = ([] if drill else ["drill"]) + (["shots"] if cal and not shots else [])
    st = video.stat()
    old, by_model = _drill_made_by(out_root, stem) if drill else (False, False)
    return QueueItem(str(video), video.name, round(st.st_size / 2 ** 20, 1), st.st_mtime, drill, cal, shots, todo,
                     found_shuttle and not drill, provisional, old, by_model)


def _drill_made_by(out_root: Path, stem: str) -> tuple[bool, bool]:
    """基礎打ちの結果が、打球の見つけ方の違う前の版のものか、学習したモデルで探したものか。"""
    from smash_speed.drill import SEGMENTS_ONLY_SINCE

    try:
        d = json.loads((drill_dir(out_root, stem) / DRILL_DONE).read_text(encoding="utf-8"))
        return int(d.get("hits_version") or 1) < SEGMENTS_ONLY_SINCE, d.get("detector") == "tracknet"
    except (OSError, ValueError, TypeError, AttributeError):
        return False, False


def again(item: QueueItem) -> QueueItem:
    """基礎打ちの解析が済んだ動画を、もう一度解析する分に入れる。"""
    if item.drill_done and "drill" not in item.todo:
        item.todo = ["drill", *item.todo]
    return item


def _chosen_kind(out_root: Path, stem: str) -> str | None:
    """前の解析で、画面で選んだ練習の種類（解析し直しても同じ種類にする）。"""
    from smash_speed.drill import DRILL_KINDS

    try:
        kind = json.loads((drill_dir(out_root, stem) / DRILL_STATS).read_text(encoding="utf-8")).get("kind")
    except (OSError, ValueError, AttributeError):
        return None
    return kind if kind in DRILL_KINDS else None


def list_videos(videos_dir: Path, out_root: Path) -> list[QueueItem]:
    """フォルダの中の動画（直下だけ）を、撮った・保存した順（ファイルの時刻の古い順）に。"""
    d = Path(videos_dir)
    if not d.is_dir():
        return []
    vids = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    return [item_for(p, out_root) for p in sorted(vids, key=lambda p: (p.stat().st_mtime, p.name))]


# 基礎打ちの解析が 1 秒に進むコマ数の目安（人を探す時間も入れて、4K 30fps の IMG_5287 で、今の検出 24・学習したモデル 20）
DRILL_FRAMES_PER_S = 24.0
DRILL_MODEL_FRAMES_PER_S = 20.0
DRILL_PEOPLE_FRAMES_PER_S = 56.0    # そのうち人を探す分（``drill_detect.json`` の時間には入っていない）
# GPU のない PC（``SMASH_SPEED_DEVICE=cpu`` で測った。人 8〜10・モデル 6 コマ/秒）
CPU_DRILL_FRAMES_PER_S = 8.0
CPU_DRILL_MODEL_FRAMES_PER_S = 4.0
CPU_DRILL_PEOPLE_FRAMES_PER_S = 10.0
DRILL_SIDES = "drill_sides.json"    # 人を探した解析にある（``drill.SIDES_INFO_FILE``）
SHOTS_FRAMES_PER_S = 12.0    # ショットの一覧（動画の長さの約 2.5 倍。docs/speed.md）
CPU_SHOTS_MODEL_FRAMES_PER_S = 4.0    # GPU のない PC で、学習したモデルで探すとき
PIXELS_4K = 3840 * 2160
MIN_FRAME_WEIGHT = 0.4
MIN_FRAMES_TO_LEARN = 3000   # これより短い動画の速さは、準備の時間が混ざるので使わない


def frame_weight(width: float, height: float) -> float:
    """1 コマにかかる時間の目安（4K を 1 とする。読み込みがほとんどなので、画素の数にほぼ比例する）。"""
    return max(MIN_FRAME_WEIGHT, width * height / PIXELS_4K) if width > 0 and height > 0 else 1.0


def on_gpu() -> bool:
    """人の検出・学習したモデルを GPU で動かせる PC か。"""
    from smash_speed.accel import CPU_PROVIDER, choose_providers

    return choose_providers()[0] != CPU_PROVIDER


def shots_speed(model: bool = False) -> float:
    """ショットの一覧が 1 秒に進むコマ数の目安。"""
    return CPU_SHOTS_MODEL_FRAMES_PER_S if model and not on_gpu() else SHOTS_FRAMES_PER_S


def drill_speed(out_root: Path, model: bool = False) -> float:
    """基礎打ちの解析が 1 秒に進む 4K のコマ数：この PC での、同じ見つけ方の前の解析の中央値。まだなければ目安の値。

    ``model`` は学習したモデルでシャトルを探すとき（今の検出より時間がかかる）。
    """
    first, first_model, people = ((DRILL_FRAMES_PER_S, DRILL_MODEL_FRAMES_PER_S, DRILL_PEOPLE_FRAMES_PER_S) if on_gpu() else
                                  (CPU_DRILL_FRAMES_PER_S, CPU_DRILL_MODEL_FRAMES_PER_S, CPU_DRILL_PEOPLE_FRAMES_PER_S))
    v = []
    for p in (Path(out_root) / "drills").glob(f"*/{DRILL_DONE}"):
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
            n, s = float(j["n_frames"]), float(j["elapsed_s"])
            work = n * frame_weight(*(j.get("frame_size") or (0, 0)))
            if (j.get("detector") == "tracknet") != model:
                continue
            if p.with_name(DRILL_SIDES).exists():
                s += work / people
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        if n >= MIN_FRAMES_TO_LEARN and s > 0:
            v.append(work / s)
    return sorted(v)[len(v) // 2] if v else (first_model if model else first)


def frame_count(video: Path) -> tuple[int, float] | None:
    """動画のコマ数と、1 コマの重さ（``frame_weight``）。ファイルの先頭の記録だけを見る。読めなければ None。"""
    import cv2

    c = cv2.VideoCapture(str(video))
    try:
        n = int(c.get(cv2.CAP_PROP_FRAME_COUNT)) if c.isOpened() else 0
        weight = frame_weight(c.get(cv2.CAP_PROP_FRAME_WIDTH), c.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        c.release()
    return (n, weight) if n > 0 else None


def minutes_for(item: QueueItem, n_frames: int, speed: float, shots: float = SHOTS_FRAMES_PER_S, weight: float = 1.0) -> float:
    """動画 1 本のまだの解析にかかる分の目安（``speed``：``drill_speed``、``shots``：``shots_speed``、``weight``：``frame_weight``）。"""
    m = 0.0
    if "drill" in item.todo:
        m += n_frames * weight / speed / 60
    if "shots" in item.todo:
        m += n_frames / shots / 60
    return m


def commands(item: QueueItem, out_root: Path, cli: Callable[..., list[str]], model: bool = False,
             python: str | None = None, people: bool = False) -> list[list[str]]:
    """動画 1 本のまだの解析のコマンド（基礎打ちの解析 → ショットの一覧の順）。

    Args:
        cli: ``smash-speed`` のサブコマンドのコマンド列を作る関数（GUI の ``server.cli``）
        model: 学習したモデル（設定の ``detection.shot_list_model``）でシャトルを探す（なければ今の検出）
        people: 基礎打ちの解析で、どちらが打ったかも分ける。シャトルを探し終えて止まった動画は、残りだけを進める
        python: 基礎打ちの解析を動かす Python（省略時はこの Python）
    """
    stem = output_name(item.path, out_root)
    out: list[list[str]] = []
    if "drill" in item.todo:
        cmd = [python or sys.executable, "-m", "smash_speed.drill", item.path, "--out", str(drill_dir(out_root, stem))]
        if people:
            cmd.append("--sides-only" if item.drill_partial else "--people")
        kind = _chosen_kind(out_root, stem)
        if kind:
            cmd += ["--kind", kind]
        out.append(cmd + ([] if model else ["--baseline-detector"]))
    if "shots" in item.todo:
        cmd = cli("shots", "--video", item.path, "--calib", calib_path(out_root, stem), "--out", shots_dir(out_root, stem))
        out.append(cmd + ([] if model else ["--baseline-detector"]))
    return out
