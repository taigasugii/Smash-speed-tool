"""コマンドの入力のまちがいを、英語の長い表示でなく、原因と対処で知らせる（errors.py）。"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from smash_speed.calibration.io import load_calibration
from smash_speed.errors import AnalysisError, plain_error

ROOT = Path(__file__).resolve().parents[1]


def _error(path, how="r"):
    try:
        open(path, how).close()
    except OSError as e:
        return e
    raise AssertionError("開けてしまった")


def test_only_files_given_by_the_user_are_explained(tmp_path):
    f = tmp_path / "ない.csv"
    e = _error(f)
    assert "見つかりません" in plain_error(e, [str(f)]).message
    assert "見つかりません" in plain_error(e, [f"--detections={f}"]).message
    assert "ない.csv がありません" in plain_error(e, [str(tmp_path)]).message                    # 渡したフォルダの中身が足りない
    assert plain_error(e, ["ほか.csv"]) is None                                                # 不具合かもしれないので隠さない
    assert plain_error(KeyError("x"), ["x"]) is None
    known = AnalysisError("理由", ["対処"])
    assert plain_error(known, []) is known
    nodir = tmp_path / "ないフォルダ" / "shots.csv"
    assert "フォルダが見つかりません" in plain_error(_error(nodir), [str(nodir.parent)]).message


def test_output_name_taken_by_a_file(tmp_path):
    f = tmp_path / "結果"
    f.write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError) as e:
        os.mkdir(f)
    assert "--out" in plain_error(e.value, ["--out", str(f)]).hints[0]


@pytest.mark.parametrize("text", ["{こわれた", "[]", "{}", json.dumps({"camera": {"width": 1}})])
def test_broken_calibration_file(tmp_path, text):
    f = tmp_path / "calib.json"
    f.write_text(text, encoding="utf-8")
    with pytest.raises(AnalysisError, match="calib.json を読めません"):
        load_calibration(f)


def test_module_commands_show_the_reason_without_a_traceback(tmp_path):
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": str(ROOT)}
    for args in (["shot_list", "ない.mp4", "--calib", "ない.json", "--out", str(tmp_path / "o")], ["rally_stats", str(tmp_path)]):
        r = subprocess.run([sys.executable, "-m", f"smash_speed.{args[0]}", *args[1:]], capture_output=True, text=True,
                           encoding="utf-8", env=env, cwd=tmp_path)
        assert r.returncode != 0 and "[エラー]" in r.stderr and "[対処]" in r.stderr and "Traceback" not in r.stderr
