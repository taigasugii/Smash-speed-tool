"""速くするための読み込み・先回りが、順に進めたときと同じ結果になることのテスト（detection/fast_read.py・run_ahead.py）。"""

import json
import threading
import time

import cv2
import numpy as np
import pytest

from smash_speed import video_io
from smash_speed.detection import fast_read
from smash_speed.run_ahead import run_ahead
from smash_speed.video_io import VideoReader, probe


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("v") / "a.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 96))
    rng = np.random.default_rng(0)
    for k in range(200):
        img = np.full((96, 160, 3), k, np.uint8)
        cv2.circle(img, (int(rng.integers(160)), int(rng.integers(96))), 6, (0, 200, 255), -1)
        w.write(img)
    w.release()
    return probe(path)


def _small(img):
    return cv2.resize(img, (80, 48), interpolation=cv2.INTER_AREA)


@pytest.mark.parametrize("span", [(0, 199), (37, 150)])
def test_parallel_read_is_the_same_as_reading_in_order(video, span):
    a, b = span
    with VideoReader(video) as r:
        want = np.stack([_small(img) for i, _, img in r.iter_range() if a <= i <= b])
    out = np.zeros_like(want)
    seen = []
    assert fast_read.read_into(video, a, b, _small, out, readers=4) == b - a + 1
    assert np.array_equal(out, want)
    assert fast_read.read_into(video, a, b, _small, out, readers=1, progress=seen.append) == b - a + 1
    assert np.array_equal(out, want)


def test_short_part_falls_back_to_reading_in_order(video, monkeypatch):
    """1 つの区間が途中で終わっても、順に読み直して同じ結果になる。"""
    real, main = VideoReader.iter_range, threading.current_thread()

    def broken(self, start_s=None, end_s=None):
        for k, item in enumerate(real(self, start_s, end_s)):
            if threading.current_thread() is not main and start_s > 1 and k == 5:
                return
            yield item

    with VideoReader(video) as r:
        want = np.stack([_small(img) for _, _, img in r.iter_range()])
    monkeypatch.setattr(VideoReader, "iter_range", broken)
    out = np.zeros_like(want)
    assert fast_read.read_into(video, 0, 199, _small, out, readers=3) == 200
    assert np.array_equal(out, want)


def test_skipped_frames_are_filled_with_the_previous_one(video, monkeypatch):
    real = VideoReader.iter_range
    monkeypatch.setattr(VideoReader, "iter_range",
                        lambda self, a=None, b=None: (x for x in real(self, a, b) if not 50 <= x[0] < 60))
    out = np.zeros((200, 48, 80, 3), np.uint8)
    assert fast_read.read_into(video, 0, 199, _small, out, readers=3) == 200
    assert np.array_equal(out[59], out[49]) and not np.array_equal(out[60], out[49])


def test_number_of_readers():
    assert fast_read.n_readers(100, 28, 30.0) == 1 and fast_read.n_readers(10000, 28, 30.0) == fast_read.MAX_READERS
    assert fast_read.n_readers(10000, 2, 30.0) == 1
    assert fast_read.n_readers(10000, 28, 3.5) == 2 and fast_read.n_readers(10000, 28, 0.5) == 1   # 空きメモリが少ない
    free = fast_read.free_memory_gb()
    assert free is None or 0 < free < 4096


def test_run_ahead_keeps_order_and_runs_the_model_in_one_thread():
    threads = set()

    def run(x):
        threads.add(threading.get_ident())
        return x * 2

    def prepare(i):
        time.sleep(0.002 * (i % 3))
        return i + 1

    assert list(run_ahead(range(50), prepare, run, lambda i, y: (i, y))) == [(i, 2 * (i + 1)) for i in range(50)]
    assert threads == {threading.get_ident()}
    assert list(run_ahead([], prepare, run, lambda i, y: y)) == []


@pytest.mark.parametrize("where", ["items", "prepare", "run", "finish"])
def test_run_ahead_passes_errors_on(where):
    def bad(name, v):
        if name == where and v == 7:
            raise RuntimeError("だめ")
        return v

    items = (bad("items", i) for i in range(20))
    with pytest.raises(RuntimeError, match="だめ"):
        list(run_ahead(items, lambda i: bad("prepare", i), lambda x: bad("run", x), lambda i, y: bad("finish", y)))


def test_run_ahead_does_not_read_far_ahead():
    read = []

    def items():
        for i in range(100):
            read.append(i)
            yield i

    it = run_ahead(items(), lambda i: i, lambda x: x, lambda i, y: y, ahead=4)
    next(it)
    time.sleep(0.05)
    assert len(read) <= 20
    it.close()


def test_model_input_is_the_same_without_targets(tmp_path):
    from smash_speed.train.tracknet_train import HEIGHT, WIDTH, ClipData, _fill_heat

    rng = np.random.default_rng(1)
    np.save(tmp_path / "frames.npy", rng.integers(0, 256, (24, HEIGHT, WIDTH, 3), np.uint8))
    np.save(tmp_path / "bgs.npy", rng.integers(0, 256, (1, HEIGHT, WIDTH, 3), np.uint8))
    np.save(tmp_path / "clips.npy", np.array([[0, 0], [0, 8], [0, 16]]))
    np.save(tmp_path / "targets.npy", np.full((3, 8, 3), -1, np.float32))
    (tmp_path / "meta.json").write_text(json.dumps({"seq_len": 8}), encoding="utf-8")
    data = ClipData(tmp_path)
    assert np.array_equal(data.inputs([0, 2]), data.batch([0, 2])[0])
    heat = np.zeros((3, 8, HEIGHT, WIDTH), np.uint8)
    said: list[str] = []
    _fill_heat(heat, data, 2, lambda x: x[:, 3:11], said.append)
    assert said and said[-1].endswith("100%") and len(said) <= 11
    want = np.stack([(data.batch([k])[0][0, 3:11] * 255).round().astype(np.uint8) for k in range(3)])
    assert np.array_equal(heat, want)


def test_probe_asks_ffprobe_again_only_when_the_file_changes(tmp_path, video, monkeypatch):
    p = tmp_path / "b.mp4"
    p.write_bytes(open(video.path, "rb").read())
    calls = []
    real = video_io.subprocess.run
    monkeypatch.setattr(video_io.subprocess, "run", lambda cmd, **k: calls.append(cmd) or real(cmd, **k))
    a = probe(p)
    n = len(calls)
    b = probe(p)
    assert len(calls) == n and np.array_equal(a.timestamps, b.timestamps) and b.timestamps is not a.timestamps
    a.timestamps[:] = 0                                  # 書き換えても、次の答えは変わらない
    assert np.array_equal(probe(p).timestamps, b.timestamps)
    p.write_bytes(p.read_bytes() + b"\0" * 16)
    probe(p)
    assert len(calls) > n


# ---- 縮小しながらの読み込み（batch.stream_gray）：途中から読む・途中で止まったら読み直す ----
@pytest.fixture(scope="module")
def long_video(tmp_path_factory):
    path = tmp_path_factory.mktemp("lv") / "長い 動画.mp4"
    rng = np.random.default_rng(3)
    proc = video_io.subprocess.Popen(
        [video_io.find_tool("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "64x48", "-r", "30000/1001",
         "-i", "-", "-c:v", "libx264", "-g", "120", "-bf", "3", "-pix_fmt", "yuv420p", str(path)], stdin=video_io.subprocess.PIPE)
    for k in range(1300):
        img = np.full((48, 64), 40 + k % 150, np.uint8)
        img[int(rng.integers(40)):][:6, int(rng.integers(56)):][:, :6] = 255
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    return probe(path)


def _collect(meta, a, b, **kw):
    from smash_speed.batch import _stream

    items = list(_stream(meta, 64, None, a, b, "gray", 1, **kw))
    return [i for i, _, _ in items], np.array([t for _, t, _ in items]), np.stack([g for _, _, g in items])


@pytest.mark.parametrize("span", [(21.0, 23.0), (30.03, 31.0), (40.0, None)])
def test_stream_from_the_middle_is_the_same(long_video, span):
    a, b = _collect(long_video, *span), _collect(long_video, *span, seek=False)
    assert a[0] == b[0] and len(a[0]) > 20 and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])


class _Dies:
    """``die_after`` コマまで出して、エラーで止まる ffmpeg のふり（``times`` 回だけ）。"""

    def __init__(self, die_after, times, say=b"", code=1):
        self.real, self.n, self.left, self.say, self.code, self.cmds = video_io.subprocess.Popen, die_after, times, say, code, []

    def __call__(self, cmd, **kw):
        self.cmds.append(cmd)
        proc = self.real(cmd, **kw)
        if self.left > 0:
            self.left -= 1
            read, left, wait = proc.stdout.read, [self.n], proc.wait

            class Out:
                closed = False

                def read(_, n):
                    left[0] -= 1
                    return read(n) if left[0] >= 0 else b""

                def close(_):
                    proc_out.close()

            proc_out, proc.stdout = proc.stdout, Out()
            code = self.code
            proc.wait = lambda timeout=None: code if timeout else wait()
        return proc


def test_stream_goes_on_after_ffmpeg_stops(long_video, monkeypatch):
    from smash_speed import batch

    want = _collect(long_video, 0.0, 8.0)
    monkeypatch.setattr(batch.time, "sleep", lambda s: None)
    fake = _Dies(100, 2)
    monkeypatch.setattr(batch.subprocess, "Popen", fake)
    got = _collect(long_video, 0.0, 8.0)
    assert got[0] == want[0] and np.array_equal(got[2], want[2])
    assert len(fake.cmds) > 1 and "-threads" in fake.cmds[-1] and "-threads" not in fake.cmds[0]


def test_stream_says_so_when_the_video_cannot_be_read_on(long_video, monkeypatch):
    from smash_speed import batch
    from smash_speed.errors import AnalysisError

    monkeypatch.setattr(batch.time, "sleep", lambda s: None)
    monkeypatch.setattr(batch.subprocess, "Popen", _Dies(30, 99))
    with pytest.raises(AnalysisError, match="1.0 秒から先を読めません"):
        _collect(long_video, 0.0, 8.0)
    monkeypatch.setattr(batch.subprocess, "Popen", _Dies(30, 99, code=batch.DAMAGED_EXIT))      # 壊れた動画は、読めた所まで
    assert _collect(long_video, 0.0, 8.0)[0] == list(range(30))
