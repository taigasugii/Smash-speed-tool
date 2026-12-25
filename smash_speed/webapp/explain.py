"""うまくいかなかった理由を、画面を使う人の言葉にする（ログにはもとの文を残す）。"""

from __future__ import annotations

import re
from typing import Any

# (もとの文の形, 何が起きたか, すること)。上から順に当てはめる
_CAUSES: list[tuple[str, str, str]] = [
    (r"No space left on device|WinError 112|Errno 28|ディスクに十分な空き",
     "保存先のディスクに空きがありません。", "いらないファイルを消すか、「設定」で保存先を別のディスクに変えてから、もう一度始めてください。"),
    (r"WinError 32|WinError 33|別のプロセスが使用中",
     "書きかえるファイルを、ほかのアプリが開いています。", "Excel などで開いている結果のファイルを閉じてから、もう一度始めてください。"),
    (r"PermissionError|WinError 5\b|Errno 13",
     "保存先に書き込めません。", "保存先のファイルをほかのアプリ（Excel など）で開いていれば閉じてください。直らなければ、「設定」で保存先を変えてください。"),
    (r"(ffmpeg|ffprobe) が見つかりません",
     "動画を読むための ffmpeg が入っていません。", "ffmpeg を入れてから、アプリを開き直してください。"),
    (r"ffprobe.*(non-zero|exit status)|moov atom not found|Invalid data found|映像トラックがありません|タイムスタンプを取得できません",
     "動画のファイルを読めませんでした。壊れているか、途中までしか写せていないか、動画ではないファイルです。",
     "ふつうの再生アプリで開けるかを確かめてください。開けなければ、撮ったスマホからもう一度写してください。"),
    (r"MemoryError|Unable to allocate|Insufficient memory|out of memory",
     "メモリが足りなくなりました。", "ほかのアプリを閉じるか、解析する範囲を短くして、もう一度始めてください。"),
    (r"JSONDecodeError|ParserError|EmptyDataError",
     "前に保存したファイル（コート合わせか解析の結果）が壊れていて読めません。",
     "ショットの一覧なら「コートを合わせる」で保存し直してください。そのほかは、もとの解析からやり直してください。"),
    (r"FileNotFoundError|No such file or directory|WinError [23]\b",
     "使うファイルが見つかりません。", "動画や保存先のフォルダを動かしたり、名前を変えたりしていないかを確かめてください。"),
    (r"FileExistsError|NotADirectoryError|WinError 183",
     "保存先のフォルダを作れません。", "「設定」の保存先に、同じ名前のファイルがないかを確かめてください。"),
]
UNEXPECTED = "思わぬ所で止まりました。"
UNEXPECTED_HINT = "もう一度始めても同じなら、下の「ログを表示」の中身を開発者に伝えてください。"


def cause(text: str) -> tuple[str, str] | None:
    """よくある原因なら（何が起きたか, すること）。分からなければ None。"""
    for pat, what, todo in _CAUSES:
        if re.search(pat, text, re.IGNORECASE):
            return what, todo
    return None


def failure(lines: list[str]) -> dict[str, Any]:
    """失敗した処理のログから、画面に出す理由 ``message`` と、すること ``hints`` を作る。

    解析が理由を言っていれば（``[エラー]``・``[対処]``、または ``AnalysisError``）それを使い、なければよくある原因を探す。
    """
    msg = [x[len("[エラー]"):].strip() for x in lines if x.startswith("[エラー]")]
    if msg and not msg[-1].startswith("予期しないエラー"):
        return {"message": " ".join(msg), "hints": [x[len("[対処]"):].strip() for x in lines if x.startswith("[対処]")]}
    tail = lines[-60:]
    for x in reversed(tail):
        m = re.match(r"(?:smash_speed\.errors\.)?AnalysisError: (.+)", x)
        if m:
            return {"message": m.group(1).strip(), "hints": []}
    # 例外の行は後ろにある。前の方の関係のない注意書きを拾わないよう、後ろの行から見る
    for x in reversed(tail):
        c = cause(x)
        if c:
            return {"message": c[0], "hints": [c[1]]}
    return {"message": UNEXPECTED, "hints": [UNEXPECTED_HINT]}
