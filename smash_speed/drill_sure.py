"""基礎打ちの「続いた本数」を、どのくらい当てにしてよいか：打つ所が画面に写っていない動画を見分ける。

打つ所が画面の外にあると、打球は音だけで数えるので、隣の音や拾う音が混ざり、打ち合いの区切りが合わない
（IMG_5289 は手前の人の打点が写らず、AI が付けた仮の正解の打ち合い 27 回と 1 回も合わなかった）。
本数の数え方は変えず、そういう動画の本数・最長・比べに「目安」と付けるために使う。

見分け方は、続いた打ち合いの中の打球のうち、シャトルの向きの変化が見えず打球音だけで数えたもの（``hits.csv`` の ``method`` が
``audio``）の割合（``hidden_share``）。解析し直さなくても、前の結果から出せる。しきい値の決め方は ``ROUGH_SHARE`` の所。

音のない動画では、写らない打球は数にも入らないので、これでは見分けられない（目安とは付かない）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

HITS_FILE = "hits.csv"                  # ``drill.HITS_FILE``
SEGMENTS_FILE = "drill_segments.csv"    # ``drill.SEGMENTS_FILE``

# 実動画をまるごと解析した結果では、2 人とも打つ所が写る 3 本（IMG_5286〜5288）が、見つけ方・版によらず 0.08〜0.24、
# 手前の人が写らない IMG_5289 が 0.63〜0.81。合成では、2 人とも打つ所が写る場面が 0〜0.37、
# 手前の人の打球の 2 割ほどしか写らない場面が 0.46・0.53（agent/JOURNAL.md の 2026-12-26）
ROUGH_SHARE = 0.4
MIN_HITS = 10                           # これより打球が少なければ決めない

ROUGH_LABEL = "目安"
SHOOT_TIP = "次に撮るときは、2 人の打つ所（ラケットを振る所）が両方とも画面に入るように、カメラを離すか向きを変えてください。"
NOT_COMPARED = "続いた本数は、打つ所が写っていない打球が多い回があるので、比べていない"


def hidden_share(hits: pd.DataFrame, seg: pd.DataFrame) -> float | None:
    """続いた打ち合い（2 本以上）の中で、音だけで数えた打球の割合。打球が少ない・見つけ方の列がなければ None。"""
    if "method" not in hits or not len(seg):
        return None
    inside = pd.Series(False, index=hits.index)
    for s in seg[seg.n_hits >= 2].itertuples():
        inside |= hits.t.between(s.t_start - 0.01, s.t_end + 0.01)
    if inside.sum() < MIN_HITS:
        return None
    return round(float((hits.method[inside] == "audio").mean()), 3)


def rough_share(out_dir: str | Path) -> float | None:
    """基礎打ちの出力先が、続いた本数を目安とみる動画なら、音だけで数えた打球の割合。そうでない・読めないなら None。"""
    d = Path(out_dir)
    try:
        share = hidden_share(pd.read_csv(d / HITS_FILE), pd.read_csv(d / SEGMENTS_FILE))
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return None
    return share if share is not None and share >= ROUGH_SHARE else None


def mark(stats: dict[str, Any], out_dir: str | Path) -> dict[str, Any]:
    """``drill_stats.json`` の中身に、目安とみる印（``rough_share``）と理由の文（``rough_words``）を足したもの。

    打つ所が写っていないと、始めと終わりの続いた本数の違いも練習の違いとは言えないので、比べの言葉から外す。
    """
    share = rough_share(out_dir)
    if share is None:
        return stats
    change = {**stats["change"], "streak_hits": None} if isinstance(stats.get("change"), dict) else stats.get("change")
    return {**stats, "rough_share": share, "rough_words": rough_words(share), "change": change,
            "trend_words": [w for w in stats.get("trend_words") or [] if not w.startswith("続いた本数")]}


def rough_words(share: float) -> str:
    return (f"打つ所が画面に写っていない打球が多い動画です（打ち合いの中の {100 * share:.0f}% は、音だけで数えました）。"
            f"続いた回数と本数は、ほかの動画より外れやすいので、目安として見てください。{SHOOT_TIP}")
