"""基礎打ちの解析の「打った側」を、人が直した記録（GUI の「基礎打ちの解析」の「入れかえる」）。

プログラムが決めた打った側（``drill.assign_drill_sides``）が逆だったとき、画面のボタンで入れかえる。直したことは解析の出力とは別の
``drill_user.json`` に残し、解析し直した後にも同じように使う（``apply``）。書くもの：

- ``swap_all``：動画全体で、手前（左）の人と奥（右）の人を入れかえるか
- ``streaks``：1 回の打ち合いだけを直した所の一覧。``t0``・``t1`` は始まりと終わり、``side`` は始まりの 1 本を打った側（直した後）。
  入れかえた回数ではなく正しい側を書くので、解析し直してプログラムが正しく決めた打ち合いを、また逆にすることはない。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from smash_speed.drill import HITS_FILE, SEGMENTS_FILE
from smash_speed.safe_file import write_text

USER_FILE = "drill_user.json"
MATCH_S = 0.3               # 直した打ち合いの始まりと、解析し直した後の打球を組にする時刻の差 [s]（正解との比べ方と同じ）
_OTHER = {"h": "o", "o": "h"}


def load(out_dir: str | Path) -> dict[str, Any]:
    """人が直した記録を読む（なければ、何も直していない記録）。"""
    p = Path(out_dir) / USER_FILE
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return {"swap_all": bool(d.get("swap_all")), "streaks": list(d.get("streaks") or [])}
    except (OSError, ValueError, AttributeError):
        return {"swap_all": False, "streaks": []}


def _flip(hits: pd.DataFrame, mask: Any = None) -> None:
    side = hits["side"].map(lambda s: _OTHER.get(s, s))
    hits["side"] = side if mask is None else hits["side"].where(~mask, side)


def _near(hits: pd.DataFrame, t0: float, t1: float) -> pd.Series:
    return (hits.t >= t0 - 0.05) & (hits.t <= t1 + 0.05)


def _read(out: Path) -> pd.DataFrame | None:
    """打球の表。打った側を決めていない（人を探していない）解析なら None。"""
    if not (out / HITS_FILE).exists():
        return None
    hits = pd.read_csv(out / HITS_FILE)
    return hits if "side" in hits and hits["side"].isin(["h", "o"]).any() else None


def _write(out: Path, hits: pd.DataFrame) -> None:
    """打球の表と、打ち合いの表の側ごとの本数を書き直す（打ち合いの区切りは変えない）。"""
    hits.to_csv(out / HITS_FILE, index=False)
    p = out / SEGMENTS_FILE
    if p.exists():
        seg = pd.read_csv(p)
        for col, side in (("n_h", "h"), ("n_o", "o")):
            seg[col] = [int((hits["side"][_near(hits, r.t_start, r.t_end)] == side).sum()) for r in seg.itertuples()]
        seg.to_csv(p, index=False)


def apply(out_dir: str | Path) -> bool:
    """プログラムが打った側を決め直した後（``drill.main``）に、人が直したことを当てはめる。変えたら真。"""
    out = Path(out_dir)
    user, hits = load(out), _read(out)
    if hits is None or not (user["swap_all"] or user["streaks"]):
        return False
    before = hits["side"].copy()
    if user["swap_all"]:
        _flip(hits)
    for s in user["streaks"]:
        dt = (hits.t - float(s["t0"])).abs()
        k = dt.idxmin()
        if dt[k] <= MATCH_S and hits.loc[k, "side"] == _OTHER.get(s["side"]):
            _flip(hits, _near(hits, min(float(s["t0"]), hits.t[k]), float(s["t1"])))
    if hits["side"].equals(before):
        return False
    _write(out, hits)
    return True


def swap(out_dir: str | Path, segment: int | None = None) -> dict[str, Any]:
    """打った側を入れかえる（``segment``：``drill_segments.csv`` の行。None なら動画全体）。もう一度呼ぶと元に戻る。

    Raises:
        ValueError: 打った側を決めていない・その打ち合いがない
    """
    out = Path(out_dir)
    user, hits = load(out), _read(out)
    if hits is None:
        raise ValueError("どちらが打ったかをまだ分けていません。「どちらが打ったかも分ける」に印を付けて解析してください。")
    if segment is None:
        _flip(hits)
        user["swap_all"] = not user["swap_all"]
        user["streaks"] = [{**s, "side": _OTHER[s["side"]]} for s in user["streaks"]]
    else:
        seg = pd.read_csv(out / SEGMENTS_FILE) if (out / SEGMENTS_FILE).exists() else pd.DataFrame()
        if not 0 <= segment < len(seg):
            raise ValueError("その打ち合いはありません")
        t0, t1 = float(seg.t_start[segment]), float(seg.t_end[segment])
        m = _near(hits, t0, t1)
        sided = hits[m & hits["side"].isin(["h", "o"])]
        if sided.empty:
            raise ValueError("この打ち合いは、どちらが打ったかが分かっていません")
        _flip(hits, m)
        first = sided.index[0]
        # 同じ打ち合いを直した記録は、新しいもので置きかえる
        user["streaks"] = [s for s in user["streaks"] if s["t1"] < t0 or s["t0"] > t1]
        user["streaks"].append({"t0": round(float(hits.t[first]), 3), "t1": round(t1, 3), "side": str(hits.loc[first, "side"])})
        user["streaks"].sort(key=lambda s: s["t0"])
    _write(out, hits)
    write_text(out / USER_FILE, json.dumps(user, ensure_ascii=False, indent=1))
    return user
