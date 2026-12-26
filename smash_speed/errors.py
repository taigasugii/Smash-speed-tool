"""利用者に原因と対処を伝えるための例外。"""

from __future__ import annotations

import os
import sys
from typing import Any


class AnalysisError(RuntimeError):
    """解析を続けられないときの例外。``hints`` は利用者がすること（画面にそのまま出す）。"""

    def __init__(self, message: str, hints: list[str] | None = None):
        super().__init__(message)
        self.message = message
        self.hints = list(hints or [])

    def report_lines(self) -> list[str]:
        """CLI・GUI に出す行（``[エラー]`` と ``[対処]``）。"""
        return [f"[エラー] {self.message}"] + [f"[対処] {h}" for h in self.hints]


def download(url: str, path: str | os.PathLike[str], what: str) -> None:
    """最初に使うときだけ取り込むファイル（``what``）を ``path`` に落とす。落とせなければ、することが分かる ``AnalysisError``。"""
    import http.client
    import urllib.request

    try:
        urllib.request.urlretrieve(url, path)
    except (OSError, http.client.HTTPException) as e:      # つながらない・途中で切れた（どれもインターネット側の失敗）
        if os.path.exists(path):
            os.remove(path)
        if isinstance(e, PermissionError) or getattr(e, "errno", None) == 28:      # 書けない・空きがない（つながりのせいではない）
            raise
        raise AnalysisError(f"{what}を取り込めませんでした（最初の 1 回だけ、インターネットから取り込みます）。",
                            ["インターネットにつながっているか確かめて、もう一度始めてください。一度取り込めば、次からはつながなくても使えます。"]) from e


def plain_error(e: BaseException, argv: list[str] | None = None) -> AnalysisError | None:
    """利用者の入力が原因の失敗なら、原因と対処の分かる例外にする。プログラムの不具合かもしれないものは None。

    ``AnalysisError`` はそのまま。ファイルが見つからない・開けないときは、それがコマンドで渡された名前か、渡されたフォルダの中の
    ファイルのときだけ（ほかのファイルなら不具合かもしれないので、詳細を隠さない）。
    """
    if isinstance(e, AnalysisError):
        return e
    if not isinstance(e, OSError) or not isinstance(e.filename, str):
        return None
    given = {os.path.abspath(a.partition("=")[2] if a.startswith("--") else a) for a in (sys.argv[1:] if argv is None else argv) if a}
    path = os.path.abspath(e.filename)
    if isinstance(e, FileNotFoundError) and path not in given and os.path.dirname(path) in given:      # 渡されたフォルダの中身が足りない
        folder, name = os.path.split(e.filename)
        if not os.path.isdir(folder):
            return AnalysisError(f"フォルダが見つかりません：{folder}", ["場所と名前を確かめてください。"])
        return AnalysisError(f"フォルダ {folder} に {name} がありません。",
                             ["解析の出力先のフォルダを選んでください。解析が途中で止まったときは、もう一度解析してください。"])
    if path not in given:
        return None
    if isinstance(e, FileNotFoundError):
        return AnalysisError(f"ファイルが見つかりません：{e.filename}", ["場所と名前を確かめてください。"])
    if isinstance(e, FileExistsError):
        return AnalysisError(f"出力先のフォルダの名前と同じファイルが、もうあります：{e.filename}", ["出力先（--out）に別の名前を付けてください。"])
    if isinstance(e, PermissionError):
        if os.path.isdir(e.filename):
            return AnalysisError(f"ファイルの名前がいる所に、フォルダが渡されました：{e.filename}", ["フォルダの中のファイルの名前まで書いてください。"])
        return AnalysisError(f"ファイルを開けません：{e.filename}", ["表計算ソフトなどで開いていれば、閉じてからもう一度動かしてください。"])
    return None


def _excepthook(kind: type[BaseException], e: BaseException, tb: Any) -> None:
    plain = plain_error(e)
    if plain is None:
        sys.__excepthook__(kind, e, tb)
        return
    for line in plain.report_lines():
        print(line, file=sys.stderr, flush=True)


# ``python -m smash_speed.○○`` で動かしたとき、想定している失敗を英語の長い表示でなく、原因と対処で出す（終了コードは 1 のまま）
if sys.excepthook is sys.__excepthook__:
    sys.excepthook = _excepthook
