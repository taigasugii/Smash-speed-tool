"""変わった入力の動画（可変フレームレート・スロー・回転・音声なし・音声の始まりのずれ・壊れた動画など）のテスト。

コマの番号を画像に焼き込んだ合成動画で、読んだ画像と時刻が合っていることを確かめる。
"""

import shutil
import subprocess

import numpy as np
import pytest

from smash_speed import video_io
from smash_speed.batch import stream_gray
from smash_speed.errors import AnalysisError
from smash_speed.events import audio_onsets
from smash_speed.video_io import VideoFileError, VideoReader, check_video, extract_audio, load_wav, probe

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg がありません")

W, H, BASE_FPS, BITS = 320, 180, 240, 10
CLICKS = (0.5, 1.2, 2.1, 2.8)
X264 = ("-c:v", "libx264", "-crf", "14", "-preset", "ultrafast", "-c:a", "aac")


def ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def read_code(img: np.ndarray) -> float:
    """焼き込んだ番号から、そのコマの本当の時刻 [s]。"""
    g = img[..., 0] if img.ndim == 3 else img
    return sum(int(g[90, 25 + 30 * b] > 128) << b for b in range(BITS)) / BASE_FPS


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("odd")
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r",
                             str(BASE_FPS), "-i", "-", "-c:v", "libx264", "-crf", "10", "-preset", "ultrafast", "-pix_fmt",
                             "yuv420p", str(d / "base.mp4")], stdin=subprocess.PIPE)
    for k in range(3 * BASE_FPS):
        img = np.full((H, W), 128, np.uint8)
        for b in range(BITS):
            img[75:105, 12 + 30 * b:38 + 30 * b] = 235 if k >> b & 1 else 20
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0

    from scipy.io import wavfile
    x = np.random.default_rng(0).normal(0, 30, 3 * 48000)
    n = np.arange(400)
    for t in CLICKS:
        x[int(t * 48000):int(t * 48000) + 400] += 20000 * np.exp(-n / 60) * np.sin(n * 2 * np.pi * 5000 / 48000)
    wavfile.write(d / "a.wav", 48000, x.astype(np.int16))

    def select(expr, name, codec=X264):
        ff("-i", d / "base.mp4", "-i", d / "a.wav", "-vf", f"select='{expr}'", "-fps_mode", "vfr", *codec, d / name)

    select("not(mod(n,8))", "cfr30.mp4", (*X264, "-g", "15"))
    select("not(mod(n,8))", "ts.ts")
    select("not(mod(n,8))", "mkv.mkv")
    select("not(mod(n,8))", "hevc.mov", ("-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-x265-params", "log-level=none",
                                         "-tag:v", "hvc1", "-c:a", "aac"))
    select("1", "cfr240.mp4")
    select("if(lt(n,360),not(mod(n,2)),not(mod(n,16)))", "vfr120to15.mp4")
    select("not(mod(n+3*mod(floor(n/8)*7,3),8))", "jitter.mp4")
    select("not(mod(n,8))*not(between(n,240,440))", "stopped.mp4")
    copy = ("-c", "copy")
    ff("-display_rotation", "180", "-i", d / "cfr30.mp4", *copy, d / "rot180.mp4")
    ff("-display_rotation", "90", "-i", d / "cfr30.mp4", *copy, d / "rot90.mp4")
    ff("-i", d / "cfr30.mp4", *copy, "-an", d / "日本語 の 名前（練習）.mp4")
    ff("-i", d / "cfr30.mp4", "-itsoffset", "0.4", "-ss", "0.4", "-i", d / "a.wav", "-map", "0:v", "-map", "1:a",
       "-c:v", "copy", "-c:a", "aac", d / "audio_late.mp4")
    ff("-itsoffset", "0.3", "-i", d / "cfr30.mp4", "-i", d / "a.wav", "-map", "0:v", "-map", "1:a", "-c:v", "copy",
       "-c:a", "aac", d / "video_late.mp4")
    ff("-itsscale", "8", "-i", d / "cfr240.mp4", "-an", *copy, d / "slow.mp4")
    ff("-i", d / "cfr30.mp4", "-frames:v", "3", "-an", *X264[:6], d / "three.mp4")
    ff("-i", d / "cfr30.mp4", *copy, "-movflags", "+faststart", d / "fast.mp4")
    data = (d / "fast.mp4").read_bytes()
    (d / "cut_end.mp4").write_bytes(data[:len(data) * 6 // 10])
    data = (d / "cfr30.mp4").read_bytes()
    (d / "cut_moov.mp4").write_bytes(data[:len(data) // 2])
    return d


ALL = ["cfr30.mp4", "ts.ts", "mkv.mkv", "hevc.mov", "cfr240.mp4", "vfr120to15.mp4", "jitter.mp4", "stopped.mp4",
       "日本語 の 名前（練習）.mp4", "cut_end.mp4", "audio_late.mp4", "video_late.mp4"]


@pytest.mark.parametrize("name", ALL)
def test_frames_match_their_timestamps(clips, name):
    meta = probe(clips / name)
    with VideoReader(meta) as r:
        seq = [(t, read_code(img)) for _, t, img in r.iter_range()]
        assert len(seq) == meta.n_frames
        for i in (meta.n_frames - 1, meta.n_frames // 3, meta.n_frames * 2 // 3, 0):  # とびとびに読む
            assert read_code(r.read_frame(i)) == pytest.approx(meta.timestamps[i], abs=1.5e-3)
    pipe = [(t, read_code(img)) for _, t, img in stream_gray(meta, W)]
    assert len(pipe) == meta.n_frames
    for pairs in (seq, pipe):
        t, code = np.array(pairs).T
        np.testing.assert_allclose(t, code, atol=1.5e-3)


def test_rotated_video(clips):
    meta = probe(clips / "rot90.mp4")
    assert (meta.width, meta.height) == (H, W)
    with VideoReader(meta) as r:
        assert r.read_frame(5).shape == (W, H, 3)
    meta = probe(clips / "rot180.mp4")
    for _, t, img in stream_gray(meta, W, None, 0.5, 0.7):
        assert read_code(img[::-1, ::-1]) == pytest.approx(t, abs=1.5e-3)


def test_slow_motion_with_capture_fps(clips):
    meta = probe(clips / "slow.mp4", capture_fps=240)
    assert meta.time_scale == pytest.approx(1 / 8, rel=3e-3)
    for _, t, img in stream_gray(meta, W, None, 0.3, 0.5):
        assert read_code(img) == pytest.approx(t, abs=1.5e-3)


@pytest.mark.parametrize("name", ["cfr30.mp4", "mkv.mkv", "ts.ts", "audio_late.mp4"])
@pytest.mark.parametrize("start", [None, 0.0, 1.0])
def test_sound_is_on_the_video_clock(clips, tmp_path, name, start):
    """音声が映像より後から始まる動画でも、打球音の時刻が映像の時刻になる（直す前は、始まりの差だけずれた）。"""
    # AAC に圧縮した音は、鋭い音の少し前（最大 6 ms ほど）から雑音が出て、打球音が早く見つかる
    x, rate = load_wav(extract_audio(clips / name, tmp_path / "a.wav", start_s=start, end_s=None if start is None else 3.0))
    got = np.array([t for t, s in audio_onsets(x, rate, 2000.0) if s > 50]) + (start or 0.0)
    want = [t for t in CLICKS if t > (start or 0.0) and not (name == "audio_late.mp4" and t < 0.4)]
    for t in want:
        assert np.abs(got - t).min() < 0.009


def test_sound_when_the_picture_starts_late(clips, tmp_path):
    x, rate = load_wav(extract_audio(clips / "video_late.mp4", tmp_path / "a.wav"))
    got = np.array([t for t, s in audio_onsets(x, rate, 2000.0) if s > 50])
    for t in CLICKS:  # 映像は 0.3 秒後に始まるので、映像の時刻では 0.3 秒早い
        assert np.abs(got - (t - 0.3)).min() < 0.009


def test_broken_part_does_not_shift_later_frames(clips, tmp_path):
    """途中が壊れてコマが抜けても、その後のコマの時刻はずれない（直す前は、抜けた分だけ早くなった）。"""
    src = clips / "cfr30.mp4"
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "packet=pos,size", "-of",
                          "csv=p=0", str(src)], capture_output=True, text=True, check=True).stdout.split()
    data = bytearray(src.read_bytes())
    for line in out[35:43]:
        size, pos = (int(v) for v in line.split(",")[:2])
        data[pos:pos + size] = bytes((i * 37 + 11) & 255 for i in range(size))
    path = tmp_path / "broken.mp4"
    path.write_bytes(data)
    meta = probe(path)
    with VideoReader(meta) as r:
        runs = {"読み込み": [(t, read_code(im)) for _, t, im in r.iter_range()]}
    runs["ffmpeg"] = [(t, read_code(im)) for _, t, im in stream_gray(meta, W)]
    for name, pairs in runs.items():
        late = [(t, c) for t, c in pairs if t >= 1.99]  # 壊れた所の次の次のキーフレームから後
        assert len(late) >= 25, name
        np.testing.assert_allclose(*np.array(late).T, atol=1.5e-3)


def test_unreadable_files_say_why_in_japanese(clips, tmp_path):
    (tmp_path / "empty.mp4").write_bytes(b"")
    (tmp_path / "text.mp4").write_text("hello", encoding="utf-8")
    ff("-i", clips / "a.wav", "-c:a", "aac", tmp_path / "sound.m4a")
    for path, words in ((clips / "cut_moov.mp4", "途中で切れて"), (tmp_path / "empty.mp4", "空"),
                        (tmp_path / "text.mp4", "読めませんでした"), (tmp_path / "sound.m4a", "映像トラックがありません"),
                        (tmp_path / "ない.mp4", "見つかりません")):
        with pytest.raises(VideoFileError, match=words) as e:
            probe(path)
        assert isinstance(e.value, AnalysisError) and e.value.hints and e.value.hints[0] in str(e.value)


def test_warnings(clips):
    said = []
    check_video(probe(clips / "cut_end.mp4"), said.append)
    assert len(said) == 1 and said[0].startswith("[注意]") and "途中で切れています" in said[0]
    assert any("映像が止まって" in w for w in probe(clips / "stopped.mp4").warnings)
    for name in ("cfr30.mp4", "jitter.mp4", "vfr120to15.mp4", "ts.ts", "mkv.mkv", "hevc.mov"):
        assert probe(clips / name).warnings == []
    with pytest.raises(VideoFileError, match="短すぎます"):
        check_video(probe(clips / "three.mp4"))


def test_slow_motion_tag_is_noticed():
    pts = np.arange(100) / 30
    args = ({}, {}, pts, np.diff(pts), 30.0)
    assert "撮影 fps に 240" in video_io._video_warnings(*args, {"com.android.capture.fps": "240.000000"})[0]
    assert video_io._video_warnings(*args, {"com.android.capture.fps": "30.0"}) == []
    assert video_io._video_warnings(*args, None) == []


def test_mean_fps_ignores_stale_metadata():
    dts = np.full(100, 1 / 30)
    assert video_io._mean_fps(240.0, dts) == pytest.approx(30.0)
    assert video_io._mean_fps(29.97, dts) == 29.97  # 合っていれば、メタデータの値のまま
    assert video_io._mean_fps(30.0, np.array([])) == 30.0
