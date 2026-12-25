"""解析し直しを途中で止めたときに、前の結果へ戻す。

解析は、同じフォルダのファイルを 1 つずつ書きかえていく。途中で止めると、新しい打球の表と前のまとめのように、合わない組み合わせが残る。
そこで、始める前に前の結果を 1 つの ZIP（``BEFORE_FILE``）に写しておき、終わりまで進んだら消し、止まった・失敗したら戻す。
アプリごと落ちたときは、次にその結果を見るとき（``settle``）に戻す。

- 写すのは、表・まとめ・図（音や動画は作り直しても同じなので写さない）
- 人が作ったもの（``HUMAN_FILES``）には触らない。新しくできたファイルも消さない
"""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

BEFORE_FILE = "_before.zip"
SUFFIXES = (".csv", ".json", ".svg", ".html", ".jpg", ".png", ".yaml")
HUMAN_FILES = ("calibration_agent.json", "drill_user.json")


def keep(d: str | Path) -> None:
    """今の結果を写しておく。前に止まったままなら、先に戻す。"""
    d = Path(d)
    if (d / BEFORE_FILE).exists():
        try:
            restore(d)
        except zipfile.BadZipFile:       # 写しの途中で落ちた。元の結果はまだ書きかわっていない
            drop(d)
    files = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES and p.name not in HUMAN_FILES]
    tmp = d / (BEFORE_FILE + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for p in files:
            z.write(p, p.name)
        z.comment = json.dumps({p.name: p.stat().st_mtime_ns for p in files}).encode("utf-8")[:65000]
    os.replace(tmp, d / BEFORE_FILE)


def drop(d: str | Path) -> None:
    """終わりまで進んだので、前の結果の写しを消す。"""
    (Path(d) / BEFORE_FILE).unlink(missing_ok=True)


def restore(d: str | Path) -> None:
    """前の結果に戻す（ファイルの日時も戻すので、記録の推移の新しい・古いも変わらない）。"""
    d = Path(d)
    # ほかのアプリがファイルを開いていて途中で止まることがある。写しを最新にしておくと、次の settle が
    # 「解析は終わっていた」と取り違えて写しを消さず、もう一度戻す
    os.utime(d / BEFORE_FILE)
    with zipfile.ZipFile(d / BEFORE_FILE) as z:
        try:
            times = json.loads(z.comment.decode("utf-8"))
        except ValueError:
            times = {}
        for name in z.namelist():
            tmp = d / (name + ".before")
            tmp.write_bytes(z.read(name))
            if name in times:
                os.utime(tmp, ns=(times[name], times[name]))
            os.replace(tmp, d / name)
    drop(d)


def settle(d: str | Path, last_file: str) -> bool:
    """処理が動いていないのに写しが残っていたら（アプリごと落ちた）、片付ける。戻したら真。

    ``last_file`` は解析が最後に書くファイル。写しより新しければ、解析は終わっていたので写しを消すだけ。
    """
    d = Path(d)
    b = d / BEFORE_FILE
    if not b.exists():
        return False
    try:
        if (d / last_file).exists() and (d / last_file).stat().st_mtime_ns > b.stat().st_mtime_ns:
            drop(d)
            return False
        restore(d)
        return True
    except (OSError, zipfile.BadZipFile):    # 写しが読めなければ、今あるものをそのまま見せる
        return False
