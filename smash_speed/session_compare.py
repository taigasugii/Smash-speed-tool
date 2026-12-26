"""前回の同じ種類の基礎打ちと、今回をくらべる（テンポ・続いた本数）。

続いた打ち合いごとの値（平均の打つ間隔・本数）を 2 回の練習の間で比べ、打ち合いごとの揺れと、撮り方の違いから出るずれの
どちらより大きい差だけを「変わった」と言う。そうでなければ、どれだけの差なら見分けられたかを書く。

比べるのは、出力の場所が同じで、練習の種類・シャトルの探し方・打球の数え方の版が同じ、撮った時刻が動画に書かれているものだけ。
言えるのは「この 2 回の差」で、その日の調子や相手による差も入っている。上達かどうかは、何回分かの推移（``history``）で見る。
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from smash_speed.drill_sure import NOT_COMPARED, rough_share
from smash_speed.session_change import FAMILY_ALPHA, TRIM

MIN_STREAKS = 8            # 片方の回に要る、続いた打ち合いの数
# 同じ合成の練習（4 種類）を 5 通りの撮り方（場所 4 つ・30 と 60 fps）で撮ると、打つ間隔は最大 22%、続いた本数は最大 1.36 倍ずれた。
# 下の値より大きい差だけを言うと、撮り方の違う 2 回で、まちがって「変わった」と言うのは 80 組のうちテンポ 1 組・本数 0 組
CAMERA_TEMPO = 0.10        # 打つ間隔（割合）
CAMERA_STREAK = 1.25       # 続いた本数（倍）
STATS_FILE, INFO_FILE = "drill_stats.json", "drill_detect.json"      # drill と同じ（読み込みの循環を避けて、ここにも書く）


def compare_groups(a: list[float], b: list[float], margin: float = 0.0, n_compare: int = 2) -> dict[str, Any] | None:
    """2 つの集まりのトリム平均の差（b − a）と幅。幅がまるごと ±``margin`` の外にあるときだけ ``changed``。"""
    from scipy import stats

    x, y = np.asarray(a, float), np.asarray(b, float)
    if min(len(x), len(y)) < MIN_STREAKS:
        return None
    k = int(TRIM * min(len(x), len(y)))
    flat = min(float(np.ptp(np.sort(v)[k:len(v) - k])) for v in (x, y)) < 1e-9      # 除いた残りが全部同じ値なら、除かずに比べる
    trim = 0.0 if flat else TRIM
    fa, fb = float(stats.trim_mean(x, trim)), float(stats.trim_mean(y, trim))
    if max(np.ptp(x), np.ptp(y)) < 1e-9:
        lo = hi = fb - fa
    else:
        ci = stats.ttest_ind(y, x, equal_var=False, trim=trim).confidence_interval(1 - FAMILY_ALPHA / n_compare)
        lo, hi = float(ci.low), float(ci.high)
    return {"before": fa, "now": fb, "diff": fb - fa, "lo": lo, "hi": hi, "n_before": len(x), "n_now": len(y),
            "detectable": (hi - lo) / 2 + margin, "changed": bool(lo > margin or hi < -margin)}


def compare_streaks(before: list[dict[str, Any]], now: list[dict[str, Any]]) -> dict[str, Any]:
    """``session_change.streak_rows`` の表 2 つの比べ。どちらも対数で比べ、比にして返す（``before``・``now`` は元の単位）。"""
    def logs(rows: list[dict[str, Any]], key: str) -> list[float]:
        return [math.log(r[key]) for r in rows if r.get(key)]

    out = {}
    for key, margin in (("tempo", math.log(1 + CAMERA_TEMPO)), ("n", math.log(CAMERA_STREAK))):
        c = compare_groups(logs(before, key), logs(now, key), margin)
        if c is not None:
            c = {**c, "before": math.exp(c["before"]), "now": math.exp(c["now"]),
                 "ratio": math.exp(c["diff"]), "detectable_ratio": math.exp(c["detectable"])}
        out[key] = c
    return out


def compare_words(c: dict[str, Any]) -> list[str]:
    """``compare_streaks`` の言葉。"""
    words = []
    t, n = c.get("tempo"), c.get("n")
    if t and t["changed"]:
        words.append(f"打つ間隔が {t['before']:.2f} 秒から {t['now']:.2f} 秒へ"
                     f"{'長くなった（テンポが遅くなった）' if t['diff'] > 0 else '短くなった（テンポが速くなった）'}")
    elif t:
        words.append(f"打つ間隔は、違うとは言えない（{t['before']:.2f} 秒と {t['now']:.2f} 秒。"
                     f"およそ {100 * (t['detectable_ratio'] - 1):.0f}% より大きい差だけが分かる）")
    if n and n["changed"]:
        words.append(f"続いた本数が、およそ {n['before']:.0f} 本から {n['now']:.0f} 本へ{'増えた' if n['diff'] > 0 else '減った'}")
    elif n:
        words.append(f"続いた本数は、違うとは言えない（およそ {n['before']:.0f} 本と {n['now']:.0f} 本。"
                     f"およそ {n['detectable_ratio']:.1f} 倍より大きい差だけが分かる）")
    return words


def _load(d: Path) -> dict[str, Any] | None:
    """出力先 1 つの、比べに要ること。足りなければ None。"""
    try:
        stats = json.loads((d / STATS_FILE).read_text(encoding="utf-8"))
        info = json.loads((d / INFO_FILE).read_text(encoding="utf-8"))
        at = datetime.fromisoformat(str(info["recorded_at"]).replace("Z", "+00:00")).astimezone()
    except (OSError, ValueError, KeyError):
        return None
    if not stats.get("kind") or not info.get("video"):
        return None
    return {"path": d, "at": at, "kind": stats["kind"], "video": Path(info["video"]).name,
            "detector": info.get("detector"), "hits_version": info.get("hits_version", 1), "streaks": stats.get("streaks"),
            "rough": rough_share(d) is not None}


def _streaks(s: dict[str, Any]) -> list[dict[str, Any]]:
    """打ち合いごとの表。前の版で作った結果には入っていないので、打球の表から出し直す。"""
    if s["streaks"] is not None:
        return s["streaks"]
    import pandas as pd

    from smash_speed.drill import HITS_FILE, SEGMENTS_FILE, summarize

    try:
        return summarize(pd.read_csv(s["path"] / HITS_FILE), pd.read_csv(s["path"] / SEGMENTS_FILE), kind=s["kind"])["streaks"]
    except (OSError, ValueError, KeyError):
        return []


def compare_with_previous(out_dir: str | Path) -> dict[str, Any] | None:
    """基礎打ちの出力先を、同じ場所にある、その前の同じ種類の練習とくらべる。比べる相手がなければ None。

    Returns:
        ``date``・``video``（前回）、``words``、``tempo``・``n``（``compare_streaks``）
    """
    d = Path(out_dir).resolve()
    now = _load(d)
    if now is None:
        return None
    found = [s for p in d.parent.glob(f"*/{STATS_FILE}") if p.parent != d and (s := _load(p.parent)) is not None]
    found = [s for s in found if s["at"] < now["at"] and s["video"] != now["video"]
             and all(s[k] == now[k] for k in ("kind", "detector", "hits_version"))]
    for s in sorted(found, key=lambda s: s["at"], reverse=True):
        c = compare_streaks(_streaks(s), _streaks(now))
        rough = (s["rough"] or now["rough"]) and c.get("n") is not None
        if rough:                          # 打つ所が写っていない回の続いた本数の違いは、練習の違いとは言えない
            c["n"] = None
        words = compare_words(c) + ([NOT_COMPARED] if rough else [])
        if words:                          # 短すぎて比べられない回は飛ばし、その前を見る
            return {"date": f"{s['at']:%Y-%m-%d}", "video": s["video"], "words": words, **c}
    return None
