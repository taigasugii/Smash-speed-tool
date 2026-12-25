"""README と docs/ が、今のプログラムと合っているか（コマンド・オプション・ファイル・画面の言葉の名前だけを見る）。

文書に書いてあるものが「ある」ことだけを確かめる。新しい機能が文書に書いてあるかは見ない（別々のブランチの変更が、
合わせたときに互いに落とし合わないように）。
"""

import argparse
import contextlib
import importlib
import io
import re
from functools import lru_cache
from pathlib import Path

import pytest

from smash_speed import cli

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", ROOT / "agent" / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
OPT = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")
# 文書の中で、このリポジトリの外のものを指す名前
OUTSIDE = {"train.py"}                     # TrackNetV3 の train.py


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def _commands(text: str) -> str:
    """行の続き（PowerShell の `、bash の \\）をつないだ文。"""
    return re.sub(r"[`\\]\n\s*", " ", text)


def _choices(p: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    return next((a.choices for a in p._actions if isinstance(a, argparse._SubParsersAction)), {})


def _options(p: argparse.ArgumentParser) -> set[str]:
    return {o for a in p._actions for o in a.option_strings}.union(*(_options(c) for c in _choices(p).values()))


@lru_cache
def _module_options(name: str) -> frozenset[str]:
    """``python -m <name>`` のオプション。``main`` の中で作られる ArgumentParser を、読む直前でつかまえる。"""
    found: list[argparse.ArgumentParser] = []

    def stop(self, *a, **k):
        found.append(self)
        raise SystemExit(0)

    package = (ROOT / name.replace(".", "/")).is_dir()       # __main__ は、読み込んだだけで引数を読む（ここで止まる）
    real = argparse.ArgumentParser.parse_args
    argparse.ArgumentParser.parse_args = stop
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(SystemExit):
            importlib.import_module(name + ".__main__") if package else importlib.import_module(name).main([])
    finally:
        argparse.ArgumentParser.parse_args = real
    assert found, f"{name} のオプションを調べられない"
    return frozenset(_options(found[0]))


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_commands_in_docs_exist(doc):
    text, sub = _commands(_read(doc)), _choices(cli.build_parser())
    wrong = []
    for line in text.split("\n"):
        # 行の頭か ` の直後の smash-speed だけを、コマンドとみなす
        for m in re.finditer(r"(?:^|`)\s*(?:\S*[\\/])?smash-speed(?:\.exe)? ([a-z][a-z0-9-]*)([^|`#]*)", line):
            name, rest = m.groups()
            if name not in sub:
                wrong.append(f"smash-speed {name}")
            else:
                wrong += [f"smash-speed {name} {o}" for o in OPT.findall(rest) if o not in _options(sub[name])]
        for m in re.finditer(r"-m (smash_speed[\w.]*\w)([^|`#]*)", line):
            known = _module_options(m.group(1))
            wrong += [f"{m.group(1)} {o}" for o in OPT.findall(m.group(2)) if o not in known]
    assert not wrong


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_files_and_links_in_docs_exist(doc):
    text = _read(doc)
    assert "\t" not in text, "タブが混じっている（\\t が展開された書き損じなど）"
    modules = {p.name for d in ("smash_speed", "agent", "tests") for p in (ROOT / d).rglob("*.py")} | OUTSIDE
    missing = []
    for m in re.finditer(r"(?<![\w/.\\-])((?:smash_speed|agent|docs|configs|tests|notebooks)[/\\][\w/\\.-]+\.(?:py|md|yaml|json|ps1|ipynb|csv))\b", text):
        p = m.group(1).replace("\\", "/")
        if not (ROOT / p).exists():
            missing.append(p)
    missing += [u for u in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text)
                if not u.startswith("http") and not (doc.parent / u).exists()]
    if doc.name == "README.md" and doc.parent == ROOT:           # 記録（docs/speed.md など）は、消した道具の名前も書いてよい
        missing += [n for n in re.findall(r"`([a-z_0-9]+\.py)\b", text) if n not in modules]
        tree = text[text.index("## ディレクトリ構成"):]
        missing += [n for n in re.findall(r"^  ([a-z_0-9]+\.py)\b", tree, re.M) if not (ROOT / "smash_speed" / n).exists()]
    assert not missing


def _on_screen(word: str, flat: str) -> bool:
    """``word`` が画面の言葉にあるか。画面で組み立てる言葉（「左の人」と「右の人」を…）は、3 文字以上の切れ端と助詞でつながればよい。"""
    if len(word) <= 1 or word in flat:
        return True
    ok = [True] + [False] * len(word)
    for j in range(1, len(word) + 1):
        ok[j] = any(ok[i] and (word[i:j] in flat if j - i >= 3 else word[i:j] in tuple("とをのがは・")) for i in range(j))
    return ok[-1]


def test_on_screen_joins_only_real_pieces():
    flat = 'h:"左の人",o:"右の人"}と$を入れかえる'
    assert _on_screen("左の人と右の人を入れかえる", flat) and _on_screen("左の人・右の人", flat)
    assert not _on_screen("上の人と右の人を入れかえる", flat) and not _on_screen("左の人を消す", flat)


def test_words_of_the_screen_in_the_manual_exist():
    """手引きの「」の中の言葉（ボタンや見出し）が、画面のどこかにある。"""
    src = "".join(_read(p) for d, ext in (("smash_speed/webapp", "*.*"), ("smash_speed", "*.py"))
                  for p in sorted((ROOT / d).rglob(ext)) if p.suffix in (".html", ".js", ".py"))
    flat = re.sub(r"</?[a-zA-Z][^<>]*>|\s", "", src)      # タグだけを消す（「a < b」の不等号から後ろを消さない）
    missing = []
    for m in re.finditer(r"「([^「」\n]{2,60})」", _read(ROOT / "docs" / "manual.md")):
        words = re.split(r"[（(].*?[）)]|〇|…", re.sub(r"\s|\*", "", m.group(1)))
        if not all(_on_screen(w, flat) for w in words):
            missing.append(m.group(1))
    assert not missing
