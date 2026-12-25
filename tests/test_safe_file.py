"""書きかけで壊れない保存（N3）。"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from smash_speed import safe_file
from smash_speed.safe_file import write_text


def test_previous_file_stays_when_writing_fails(tmp_path, monkeypatch):
    f = tmp_path / "動画_calibration.json"
    write_text(f, "前の中身")

    def full(fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(safe_file.os, "fsync", full)
    with pytest.raises(OSError):
        write_text(f, "新しい中身" * 1000)
    assert f.read_text(encoding="utf-8") == "前の中身"
    assert [p.name for p in tmp_path.iterdir()] == [f.name]      # 書きかけのファイルも残さない


def test_waits_while_another_program_holds_the_file(tmp_path, monkeypatch):
    f = tmp_path / "a.json"
    real, n = os.replace, []

    def busy_twice(a, b):
        n.append(1)
        if len(n) < 3:
            raise PermissionError(13, "used by another process")
        real(a, b)

    monkeypatch.setattr(safe_file.os, "replace", busy_twice)
    write_text(f, "x")
    assert f.read_text() == "x" and len(n) == 3


def test_human_made_files_are_written_safely(tmp_path, monkeypatch):
    """コート合わせ・シャトルのラベル・画面の設定は、書いている途中で落ちても前のものが残る。"""
    from smash_speed.annotate import AnnotationState, save_labels
    from smash_speed.calibration.io import save_calibration
    from smash_speed.calibration.solve import CalibrationResult
    from smash_speed.camera import Camera
    from smash_speed.video_io import VideoMeta
    from smash_speed.webapp import server

    cam = Camera(900.0, 480.0, 270.0, 960, 540)
    res = CalibrationResult(camera=cam, names=["a"], world=np.zeros((1, 3)), image=np.zeros((1, 2)), errors_px=np.zeros(1),
                            method="x")
    meta = VideoMeta(path="v.mp4", width=64, height=36, fps_meta=30.0, capture_fps=30.0, time_scale=1.0, n_frames=2, duration_s=0.1,
                     rotation_deg=0, is_vfr=False, has_audio=False, timestamps=np.array([0.0, 1 / 30]), tags={})
    st = AnnotationState(np.array([0, 1]), meta.timestamps)
    monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
    s = server.Session()
    s.state = {"out_root": "x"}
    saves = {tmp_path / "c.json": lambda: save_calibration(res, tmp_path / "c.json"),
             tmp_path / "labels.csv": lambda: save_labels(st, tmp_path, "v", meta, None, None),
             tmp_path / "state.json": s.save}
    for f, save in saves.items():
        save()
        before = f.read_bytes()
        assert before
        monkeypatch.setattr(safe_file.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("落ちた")))
        with pytest.raises(OSError):
            save()
        monkeypatch.undo()
        monkeypatch.setattr(server, "STATE_FILE", tmp_path / "state.json")
        assert f.read_bytes() == before, f.name
    assert json.loads(Path(tmp_path / "c.json").read_text(encoding="utf-8"))["rmse_px"] == 0.0
