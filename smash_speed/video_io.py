"""動画読み込み：ffprobe によるメタデータ取得、VFR 対応のタイムスタンプ、撮影 fps の上書き、区間の切り出し。

時間はすべて **秒** で扱い、フレーム番号ではなくタイムスタンプを基準にする（可変フレームレート対策）。
スマホのスロー動画は、240fps で撮影しても再生用に 30fps として記録されることがある。
その場合は ``capture_fps`` を指定すると、タイムスタンプを実時間に換算する。
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from smash_speed.errors import AnalysisError


def find_tool(name: str, cfg: dict[str, Any] | None = None) -> str:
    """ffmpeg / ffprobe の実行ファイルのパスを返す（設定ファイル → PATH の順に探す）。"""
    if cfg is not None and cfg.get("video", {}).get(name):
        return str(cfg["video"][name])
    path = shutil.which(name)
    if path is None:
        # winget でインストールした直後は PATH が反映されていないことがあるので、既定の場所も探す
        import os
        base = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
        found = sorted(base.glob(f"Gyan.FFmpeg*/*/bin/{name}.exe"))
        if found:
            path = str(found[-1])
    if path is None:
        raise FileNotFoundError(
            f"{name} が見つかりません。ffmpeg をインストールして PATH に通すか、"
            f"設定ファイルの video.{name} にパスを書いてください。"
        )
    return path


_JSON_CACHE: dict[tuple, str] = {}    # ffprobe の出力（コマンドと、最後の引数のファイルの大きさ・更新時刻ごと）
_JSON_KEEP = 6


def _run_json(cmd: list[str]) -> dict[str, Any]:
    """ffprobe を動かして JSON を読む。同じファイルに同じことを聞くのが 2 回目からなら、前の答えを使う。

    長い 4K の動画（6 GB）では、全コマの時刻を調べるのに 2〜5 秒かかり、1 回の解析で 3〜4 回調べていた。
    ファイルが変われば（大きさか更新時刻が違えば）調べ直す。
    """
    try:
        st = Path(cmd[-1]).stat()
        key = (*cmd, st.st_size, st.st_mtime_ns)
    except OSError:
        key = None
    text = _JSON_CACHE.get(key) if key else None
    if text is None:
        text = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout
        if key:
            _JSON_CACHE[key] = text
            while len(_JSON_CACHE) > _JSON_KEEP:
                _JSON_CACHE.pop(next(iter(_JSON_CACHE)), None)
    return json.loads(text)


class VideoFileError(AnalysisError, ValueError):
    """動画ファイルそのものが解析できないときの例外（壊れている・映像がないなど）。"""

    def __str__(self) -> str:
        """例外を文字にするだけの所（画面の「動画を読み込めませんでした: …」）でも、することが分かるようにする。"""
        return " ".join([self.message, *self.hints])


_REMAKE_HINT = "撮ったスマホから、もう一度コピーし直してください。"
_CONVERT_HINT = "スマホやパソコンの動画アプリで開けるときは、MP4 で書き出し直した動画を使ってください。"


def _unreadable(path: Path, detail: str) -> VideoFileError:
    """ffprobe が読めなかった動画の、理由と対処（``detail`` は ffprobe の出力）。"""
    if path.stat().st_size == 0:
        return VideoFileError(f"動画 {path.name} の中身が空です（0 バイト）。", [_REMAKE_HINT])
    if "moov atom not found" in detail:
        return VideoFileError(f"動画 {path.name} が途中で切れているか、動画のファイルではないため、読めませんでした。",
                              ["コピーや録画が最後まで終わっていないときに起こります。" + _REMAKE_HINT])
    return VideoFileError(f"{path.name} を動画として読めませんでした。", ["動画のファイルかを確かめてください。" + _REMAKE_HINT, _CONVERT_HINT])


@dataclass
class VideoMeta:
    """動画のメタデータ。

    Attributes:
        path: 動画ファイル
        width, height: 表示時の画像サイズ [px]（回転を反映）
        fps_meta: メタデータ上の平均フレームレート [Hz]
        capture_fps: 実際の撮影フレームレート [Hz]（上書き指定がなければ fps_meta）
        time_scale: メタデータの時刻 → 実時間の倍率（= fps_meta / capture_fps）
        n_frames: フレーム数
        duration_s: 動画の長さ（メタデータ上）[s]
        rotation_deg: 表示時の回転 [deg]
        is_vfr: 可変フレームレートと判定したか
        has_audio: 音声トラックの有無
        timestamps: 各フレームの実時間のタイムスタンプ [s]（先頭フレームが 0）
        tags: 撮影機種などのタグ（位置情報は除く）
        container, pts_offset_s, warnings: 下のコメントを参照
    """

    path: str
    width: int
    height: int
    fps_meta: float
    capture_fps: float
    time_scale: float
    n_frames: int
    duration_s: float
    rotation_deg: int
    is_vfr: bool
    has_audio: bool
    timestamps: np.ndarray = field(repr=False)
    tags: dict[str, str] = field(default_factory=dict)
    container: str = ""        # 入れ物の種類（ffprobe の format_name。例：mov,mp4,...）
    pts_offset_s: float = 0.0  # ファイルの中の時刻（pts）− メタデータ上の時刻 [s]
    warnings: list[str] = field(default_factory=list)  # 解析の前に使う人に知らせること

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["timestamps"] = self.timestamps.tolist()
        return d

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    def frame_at(self, t: float) -> int:
        """実時間 t [s] に最も近いフレーム番号。"""
        return int(np.argmin(np.abs(self.timestamps - t)))


_PRIVATE_TAG_WORDS = ("location", "iso6709", "gps")


def probe(path: str | Path, capture_fps: float | None = None, cfg: dict[str, Any] | None = None
          ) -> VideoMeta:
    """ffprobe で動画のメタデータと各フレームのタイムスタンプを取得する。

    Args:
        path: 動画ファイル
        capture_fps: 実際の撮影 fps [Hz]（スロー動画で記録 fps と異なる場合に指定）
        cfg: 設定（ffprobe のパス）
    """
    ffprobe = find_tool("ffprobe", cfg)
    path = Path(path)
    if not path.is_file():
        raise VideoFileError(f"動画が見つかりません：{path}", ["動画の場所と名前を確かめてください。"])
    try:
        info = _run_json([ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)])
    except subprocess.CalledProcessError as e:
        raise _unreadable(path, e.stderr or "") from e
    vstreams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    if not vstreams:
        raise VideoFileError(f"{path.name} に映像トラックがありません（音声だけのファイルです）。", ["動画のファイルを選んでください。"])
    vs = vstreams[0]
    has_audio = any(s.get("codec_type") == "audio" for s in info["streams"])

    rotation = 0
    for sd in vs.get("side_data_list", []):
        if "rotation" in sd:
            rotation = int(round(float(sd["rotation"])))
    if "rotate" in vs.get("tags", {}):
        rotation = int(vs["tags"]["rotate"])
    w, h = int(vs.get("width", 0)), int(vs.get("height", 0))
    if w <= 0 or h <= 0:
        raise VideoFileError(f"動画 {path.name} の画面の大きさが分かりません。", ["動画の先頭が欠けていることがあります。" + _REMAKE_HINT, _CONVERT_HINT])
    if abs(rotation) % 180 == 90:
        w, h = h, w

    # 各フレームの表示時刻（パケットの pts をデコードせずに取得し、表示順に並べる）。
    # iPhone などの動画は、表示しない（デコードの準備用の）パケットが先頭にあり、flags に "D"（discard）が付いて
    # pts が負になっている。これを含めて先頭の pts を 0 に合わせると、全フレームの時刻がずれて音声と合わなくなる
    # （例：IMG_4521 では 0.1 s 遅れていた）。表示されるパケットだけを使い、ストリームの開始時刻を 0 とする
    pk = _run_json([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                    "packet=pts_time,flags", "-of", "json", str(path)])
    packets = [p for p in pk.get("packets", []) if "pts_time" in p]
    shown = [p for p in packets if "D" not in p.get("flags", "")]
    pts = np.array(sorted(float(p["pts_time"]) for p in shown))
    if len(pts) and pts.min() < 0:  # flags が無い形式：負の時刻は表示されない
        pts = pts[pts >= 0]
    if len(pts) == 0:
        raise VideoFileError(f"動画 {path.name} のコマの時刻が分かりません。", [_CONVERT_HINT])
    start = float(vs.get("start_time", 0.0) or 0.0)
    offset = max(start, 0.0) if pts[0] >= max(start, 0.0) else float(pts[0])
    pts -= offset

    avg = vs.get("avg_frame_rate", "0/1")
    dts = np.diff(pts)
    fps_meta = _mean_fps(float(Fraction(avg)) if avg not in ("0/0", "0/1") else 0.0, dts)
    is_vfr = bool(len(dts) > 1 and np.std(dts) > 0.05 * np.median(dts))
    cap = float(capture_fps) if capture_fps else fps_meta
    scale = fps_meta / cap
    tags = {k: v for k, v in info.get("format", {}).get("tags", {}).items()
            if not any(word in k.lower() for word in _PRIVATE_TAG_WORDS)}
    warnings = _video_warnings(vs, info["format"], pts, dts, fps_meta, None if capture_fps else tags)
    return VideoMeta(
        path=str(path), width=w, height=h, fps_meta=fps_meta, capture_fps=cap, time_scale=scale,
        n_frames=len(pts), duration_s=float(info["format"].get("duration", pts[-1])),
        rotation_deg=rotation, is_vfr=is_vfr, has_audio=has_audio, timestamps=pts * scale, tags=tags,
        container=str(info["format"].get("format_name", "")), pts_offset_s=offset, warnings=warnings,
    )


def _mean_fps(avg: float, dts: np.ndarray) -> float:
    """平均のフレームレート [Hz]。メタデータの値 ``avg`` を使い、コマの時刻と合わないときだけ時刻から求める。

    書き出し直した動画（MKV・AVI・TS など）では、メタデータに元の動画の fps（240 など）が残っていることがある。そのまま使うと、
    1 コマの長さや、スロー動画の時刻の換算（``time_scale``）が何倍も違ってしまう。
    """
    total = float(dts.sum()) if len(dts) else 0.0
    if total <= 0:
        return avg or 30.0  # 1 コマだけの動画
    real = len(dts) / total
    return avg if avg > 0 and abs(avg - real) <= 0.1 * real or len(dts) < 5 and avg > 0 else real


def _video_warnings(vs: dict[str, Any], fmt: dict[str, Any], pts: np.ndarray, dts: np.ndarray, fps: float,
                    tags: dict[str, str] | None) -> list[str]:
    """解析はできるが、結果が欠ける・ずれるおそれがある動画の注意（使う人に出す文）。``tags`` は撮影 fps の指定がないときだけ渡す。"""
    out = []
    dur = float(vs.get("duration") or 0.0)
    end = float(pts[-1]) + (float(np.median(dts)) if len(dts) else 0.0)
    if dur - end > max(0.5, 0.02 * dur):
        out.append(f"動画のファイルが途中で切れています（{dur:.1f} 秒のうち {end:.1f} 秒まで）。読める所だけを解析します。{_REMAKE_HINT}")
    if len(dts):
        k = int(np.argmax(dts))
        if dts[k] > max(0.5, 8 * float(np.median(dts))):
            out.append(f"{pts[k]:.1f} 秒から {dts[k]:.1f} 秒間、映像が止まっています。その間の打球は見つかりません。")
    cap = next((v for k, v in (tags or {}).items() if k.lower() == "com.android.capture.fps"), None)
    try:
        cap_fps = float(cap) if cap else 0.0
    except ValueError:
        cap_fps = 0.0
    if cap_fps > 1.5 * fps:
        out.append(f"スロー動画のようです（撮影は 1 秒 {cap_fps:.0f} コマ、再生は {fps:.0f} コマ）。撮影 fps に {cap_fps:.0f} を"
                   "指定しないと、時間が長く・速さが遅く出ます。")
    return out


def _position(cap: cv2.VideoCapture, meta: "VideoMeta") -> float:
    """OpenCV が最後に読んだフレームの本当の時刻（``VideoMeta.timestamps`` と同じ実時間 [s]）。"""
    return (cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 - _position_origin(meta)) * meta.time_scale


def _position_origin(meta: "VideoMeta") -> float:
    """OpenCV の時刻での先頭のフレーム [s]。MP4・MOV では 0。

    MKV などでは、音声が映像より先に始まる分だけ 0 からずれる（合成で 21 ms。240 fps では 5 コマ分）ので、1 回だけ測る。
    """
    if not meta.container or "mp4" in meta.container:
        return 0.0
    origin = getattr(meta, "_origin", None)
    if origin is None:
        cap = cv2.VideoCapture(meta.path)
        origin = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 - float(meta.timestamps[0]) / meta.time_scale if cap.grab() else 0.0
        cap.release()
        meta._origin = origin
    return origin


MIN_FRAMES = 5   # これより短い動画は解析しない（軌道を当てはめるのに最低限のコマの数）


def check_video(meta: VideoMeta, notify: Callable[[str], None] = print) -> None:
    """解析の前に、動画の注意（``VideoMeta.warnings``）を ``[注意]`` として知らせる。短すぎて解析できなければ例外にする。"""
    if meta.n_frames < MIN_FRAMES:
        raise VideoFileError(f"動画が短すぎます（{meta.n_frames} コマ）。",
                             ["打つ前からシャトルが落ちるまで、1 秒以上写っている動画を使ってください。"])
    for w in meta.warnings:
        notify(f"[注意] {w}")


def seek_read(cap: cv2.VideoCapture, meta: "VideoMeta", index: int, tries: int = 3) -> np.ndarray | None:
    """フレーム番号 index（本当の表示順）の画像を OpenCV で読む。読めなければ None。

    OpenCV はフレーム番号を「番号 / 公称 fps」の時刻に直して読む位置を決めるので、実際の fps が公称と少し違う
    （iPhone の 30 fps は 29.97 fps 前後）動画では、動画の後ろの方で数コマずれたフレームが返ることがある
    （IMG_4521 の 125 秒付近では 2 コマ）。読んだフレームの本当の時刻（CAP_PROP_POS_MSEC）から番号を確かめ、
    違えばその分だけ読む位置を直して読み直す。続けて ``cap.read()`` すれば次の番号のフレームになる。

    fps が途中で大きく変わる動画・位置を指定して読めない形式（TS など）では、これでは合わないことがある。
    そのときは手前に戻って 1 コマずつ進め、時刻の合うフレームを探す（``_scan_read``）。
    """
    target = index
    for _ in range(tries):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, target))
        ok, frame = cap.read()
        if not ok:
            break
        got = meta.frame_at(_position(cap, meta))
        if got == index:
            return frame
        target += index - got
    return _scan_read(cap, meta, index)


def _scan_read(cap: cv2.VideoCapture, meta: "VideoMeta", index: int) -> np.ndarray | None:
    """目当てのフレームの手前（2 秒・10 秒・60 秒前、だめなら先頭）から 1 コマずつ進めて読む。"""
    t = float(meta.timestamps[index]) / meta.time_scale
    fps = cap.get(cv2.CAP_PROP_FPS) or meta.fps_meta
    for back in (2.0, 10.0, 60.0, None):
        if back is None or t - back <= 0:
            cap.open(meta.path)
            back = None
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int((t - back) * fps))
        ok = cap.grab()
        got = meta.frame_at(_position(cap, meta)) if ok else -1
        if ok and got <= index:
            while ok and got < index:
                ok = cap.grab()
                got = meta.frame_at(_position(cap, meta)) if ok else -1
            if ok and got == index:
                ok, frame = cap.retrieve()
                return frame if ok else None
        if back is None:
            return None
    return None


class VideoReader:
    """OpenCV でフレームを読む。時刻は ``VideoMeta.timestamps``（実時間）を使う。"""

    def __init__(self, meta: VideoMeta, scale: float = 1.0):
        """
        Args:
            meta: ``probe`` の結果
            scale: 読み込んだフレームの拡大縮小率（4K 動画を縮小して処理する場合など）
        """
        self.meta = meta
        self.scale = scale
        self.cap = cv2.VideoCapture(meta.path)
        if not self.cap.isOpened():
            raise OSError(f"動画を開けません: {meta.path}")

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        if self.scale == 1.0:
            return frame
        return cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

    def read_frame(self, index: int) -> np.ndarray:
        """フレーム番号 ``index`` の画像（BGR）を返す。"""
        frame = seek_read(self.cap, self.meta, index)
        if frame is None:
            raise IndexError(f"フレーム {index} を読めません")
        return self._resize(frame)

    def read_at(self, t: float) -> tuple[int, np.ndarray]:
        """実時間 t [s] に最も近いフレームを返す。"""
        i = self.meta.frame_at(t)
        return i, self.read_frame(i)

    def iter_range(self, start_s: float | None = None, end_s: float | None = None
                   ) -> Iterator[tuple[int, float, np.ndarray]]:
        """区間 [start_s, end_s] [s] のフレームを (番号, 実時間 [s], 画像) で順に返す。"""
        ts = self.meta.timestamps
        i0 = 0 if start_s is None else int(np.searchsorted(ts, start_s))
        i1 = len(ts) - 1 if end_s is None else int(np.searchsorted(ts, end_s, side="right")) - 1
        i = i0
        while i <= i1:
            frame = seek_read(self.cap, self.meta, i)  # 最初だけ番号を確かめ、あとは順に読む
            while frame is not None and i <= i1:
                yield i, float(ts[i]), self._resize(frame)
                i, frame = self._next(i)
            # 読めないフレーム（壊れた所）があれば、少し先から続ける。ファイルの最後ならそこで終わる
            i += max(1, int(0.25 * self.meta.capture_fps))

    def _next(self, i: int) -> tuple[int, np.ndarray | None]:
        """フレーム i の次のフレームの (番号, 画像)。壊れていて抜けたフレームがあれば、時刻から番号を合わせ直す。"""
        ts = self.meta.timestamps
        while i + 1 < len(ts):
            ok, frame = self.cap.read()
            if not ok:
                return i + 1, None
            t = _position(self.cap, self.meta)
            if abs(t - ts[i + 1]) <= 0.5 * (ts[i + 1] - ts[i]):
                return i + 1, frame
            j = self.meta.frame_at(t)
            if j > i:
                return j, frame
        return len(ts), None

    def close(self) -> None:
        self.cap.release()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def extract_audio(video: str | Path, out_wav: str | Path, rate: int = 48000,
                  start_s: float | None = None, end_s: float | None = None,
                  cfg: dict[str, Any] | None = None) -> Path:
    """動画の最初の音声トラックをモノラル WAV（16 bit）として書き出す。

    ``start_s`` / ``end_s`` はメタデータ上の時刻 [s]。WAV の 0 秒は、映像の最初のコマ（``start_s`` があればその時刻）に合わせる。
    """
    ffmpeg = find_tool("ffmpeg", cfg)
    cmd = [ffmpeg, "-v", "error", "-y"]
    lead = _audio_lead(video, cfg)
    ss = (start_s or 0.0) + (lead or 0.0)
    if ss > 0:  # MKV では「-ss 0」と書くだけで、圧縮の準備用の音（21 ms）が先頭に入ってずれる
        cmd += ["-ss", f"{ss:.6f}"]
    cmd += ["-i", str(video)]
    if end_s is not None:
        cmd += ["-t", f"{end_s - (start_s or 0.0):.6f}"]
    if lead is not None:
        cmd += ["-af", "aresample=async=1:first_pts=0"]  # 音声が後から始まる分は無音で埋める
    cmd += ["-map", "0:a:0", "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le", str(out_wav)]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        raise AnalysisError(f"動画 {Path(video).name} の音声を取り出せませんでした。",
                            ["音を使わずに解析する（--no-audio）か、別の音声ファイル（--audio）を指定してください。"]) from e
    return Path(out_wav)


def _audio_lead(video: str | Path, cfg: dict[str, Any] | None = None) -> float | None:
    """音声と映像の始まりが違う動画で、ファイルの始まりから映像の始まりまでの時間 [s]。ほぼ同じ（2 ms 以内）なら None。

    ffmpeg は音声だけを取り出すと最初の音を 0 秒として書くので、始まりが違うとその分だけ打球音の時刻がずれる。
    """
    info = _run_json([find_tool("ffprobe", cfg), "-v", "error", "-show_entries",
                      "stream=codec_type,start_time:format=start_time", "-of", "json", str(video)])
    first: dict[str, float] = {}
    for st in info.get("streams", []):
        try:
            first.setdefault(st.get("codec_type", ""), float(st["start_time"]))
        except (KeyError, ValueError):
            pass
    if "audio" not in first or "video" not in first or abs(first["audio"] - first["video"]) <= 0.002:
        return None
    try:
        start = float(info.get("format", {}).get("start_time", 0.0))
    except ValueError:
        start = min(first.values())
    return max(0.0, first["video"] - start)


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """WAV を読み込み、(波形 [-1, 1], サンプリング周波数 [Hz]) を返す。"""
    from scipy.io import wavfile
    rate, raw = wavfile.read(str(path))
    data = raw.astype(np.float64)
    if np.issubdtype(raw.dtype, np.integer):
        data /= float(np.iinfo(raw.dtype).max) + 1.0
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data, int(rate)


def cut_clip(video: str | Path, out: str | Path, start_s: float, end_s: float,
             scale_width: int | None = None, cfg: dict[str, Any] | None = None) -> Path:
    """区間 [start_s, end_s]（メタデータ上の時刻）[s] を再エンコードして切り出す。

    フレーム単位で正確に切るため再エンコードする。``scale_width`` で横幅を縮小できる。
    """
    ffmpeg = find_tool("ffmpeg", cfg)
    cmd = [ffmpeg, "-v", "error", "-y", "-ss", f"{start_s:.6f}", "-i", str(video),
           "-t", f"{end_s - start_s:.6f}"]
    if scale_width:
        cmd += ["-vf", f"scale={scale_width}:-2"]
    cmd += ["-c:v", "libx264", "-crf", "16", "-preset", "fast", "-c:a", "aac", str(out)]
    subprocess.run(cmd, check=True)
    return Path(out)
