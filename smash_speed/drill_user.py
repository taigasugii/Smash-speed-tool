"""基礎打ちの解析の「打った側」と「打った球」を、人が直した記録（GUI の「基礎打ちの解析」）。

プログラムが決めた打った側（``drill.assign_drill_sides``）が逆だったとき、画面のボタンで入れかえる。直したことは解析の出力とは別の
``drill_user.json`` に残し、解析し直した後にも同じように使う（``apply``）。書くもの：

- ``swap_all``：動画全体で、手前（左）の人と奥（右）の人を入れかえるか
- ``streaks``：1 回の打ち合いだけを直した所の一覧。``t0``・``t1`` は始まりと終わり、``side`` は始まりの 1 本を打った側（直した後）。
  入れかえた回数ではなく正しい側を書くので、解析し直してプログラムが正しく決めた打ち合いを、また逆にすることはない。
- ``added``：見落としていた打球（``t`` と打った側 ``side``）
- ``removed``：打っていないのに数えていた打球。``t`` と、元に戻すためのその行（``row``）
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from smash_speed.drill import HITS_FILE, SEGMENTS_FILE, segments_for_dir
from smash_speed.hits import Hit
from smash_speed.safe_file import write_text

USER_FILE = "drill_user.json"
MATCH_S = 0.3               # 直した打ち合いの始まりと、解析し直した後の打球を組にする時刻の差 [s]（正解との比べ方と同じ）
SAME_HIT_S = 0.15           # これより近い時刻は同じ打球とみなす [s]
MANUAL = "manual"           # 人が足した打球の ``method``
_OTHER = {"h": "o", "o": "h"}


def load(out_dir: str | Path) -> dict[str, Any]:
    """人が直した記録を読む（なければ、何も直していない記録）。"""
    p = Path(out_dir) / USER_FILE
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return {"swap_all": bool(d.get("swap_all")), **{k: list(d.get(k) or []) for k in ("streaks", "added", "removed")}}
    except (OSError, ValueError, AttributeError):
        return {"swap_all": False, "streaks": [], "added": [], "removed": []}


def _save(out: Path, user: dict[str, Any]) -> None:
    write_text(out / USER_FILE, json.dumps(user, ensure_ascii=False, indent=1))


def _nearest(hits: pd.DataFrame, t: float) -> Any:
    """時刻 ``t`` の打球の行（``SAME_HIT_S`` より近いもの。なければ None）。"""
    if hits.empty:
        return None
    dt = (hits.t - t).abs()
    return dt.idxmin() if dt.min() <= SAME_HIT_S else None


def _insert(hits: pd.DataFrame, row: dict[str, Any]) -> pd.DataFrame:
    new = pd.DataFrame([{c: row.get(c) for c in hits.columns}])
    # 1 本もないときは型が決まっていないので、足す行だけにする
    return new if hits.empty else pd.concat([hits, new.astype(object)], ignore_index=True).sort_values("t", ignore_index=True).infer_objects()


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
    """解析し直した後（``drill.main``）に、人が直したことを当てはめる。変えたら真。"""
    out = Path(out_dir)
    sides_changed = _apply_sides(out, load(out))      # 足した球には直した後の側が書いてあるので、側を先に直す
    return _apply_hits(out, load(out)) or sides_changed


def _apply_hits(out: Path, user: dict[str, Any]) -> bool:
    if not (user["added"] or user["removed"]) or not (out / HITS_FILE).exists():
        return False
    hits = pd.read_csv(out / HITS_FILE)
    changed = False
    for r in user["removed"]:
        k = _nearest(hits, float(r["t"]))
        if k is not None:
            hits, changed = hits.drop(index=k).reset_index(drop=True), True
    for a in user["added"]:
        k = _nearest(hits, float(a["t"]))
        if k is not None and _only_sound(hits, k):
            hits.loc[k, "method"], changed = MANUAL, True
            if a.get("side"):       # 確かめた後に、打った人を入れかえていることがある
                hits.loc[k, "side"] = a["side"]
        elif k is None:
            hits, changed = _insert(hits, _manual_row(float(a["t"]), a.get("side") or "")), True
    if changed:
        _write_hits(out, hits)
    return changed


def _only_sound(hits: pd.DataFrame, k: Any) -> bool:
    """打球音だけで見つけた球か。打ち合いの端では「打っていない」とみなされ、本数に入らないことがある（``drill._silent_sound``）。"""
    return "method" in hits and hits.loc[k, "method"] == "audio"


def _manual_row(t: float, side: str) -> dict[str, Any]:
    return Hit(t, side=side, method=MANUAL, confidence=1.0).to_dict()


def _write_hits(out: Path, hits: pd.DataFrame) -> None:
    """打球を足した・消した後：打球の表を書き、打ち合いの区切りからやり直す。"""
    hits.to_csv(out / HITS_FILE, index=False)
    segments_for_dir(out, progress=lambda m: None)


def edit_hit(out_dir: str | Path, t: float, hit: bool) -> dict[str, Any]:
    """時刻 ``t`` [s] に打っている（``hit``）・打っていない、と直す。逆にもう一度呼ぶと元に戻る。

    足した球の打った側は、すぐ前（なければ後）の球の逆の人にする。

    Raises:
        ValueError: もう打球がある・打球がない
    """
    out = Path(out_dir)
    user, hits = load(out), pd.read_csv(out / HITS_FILE)
    k = _nearest(hits, t)
    if hit:
        if k is not None and not _only_sound(hits, k):
            raise ValueError("この瞬間の球は、もう数えてあります")
        old = next((r for r in user["removed"] if abs(float(r["t"]) - t) <= SAME_HIT_S), None)
        if old is not None:                       # 前に消した球を戻す
            user["removed"].remove(old)
            hits = _insert(hits, old["row"])
        elif k is not None:                       # 音だけで見つけた球を、人が確かめた
            side = hits.loc[k, "side"]
            user["added"].append({"t": round(float(hits.t[k]), 3), "side": side if side in _OTHER else "", "row": json.loads(hits.loc[k].to_json())})
            hits.loc[k, "method"] = MANUAL
        else:
            t, side = round(float(t), 3), _side_at(hits, t)
            user["added"].append({"t": t, "side": side})
            hits = _insert(hits, _manual_row(t, side))
        user["added"].sort(key=lambda a: a["t"])
    else:
        if k is None:
            raise ValueError("この瞬間に数えた球はありません")
        t = float(hits.t[k])
        mine = next((a for a in user["added"] if abs(float(a["t"]) - t) < 0.002), None)
        if mine is not None:                      # 自分で足した球を取り消す
            user["added"].remove(mine)
        else:
            user["removed"].append({"t": round(t, 3), "row": json.loads(hits.loc[k].to_json())})
            user["removed"].sort(key=lambda r: r["t"])
        hits = hits.drop(index=k).reset_index(drop=True)
        if mine is not None and mine.get("row"):
            hits = _insert(hits, mine["row"])
    _write_hits(out, hits)
    _save(out, user)
    return user


def _side_at(hits: pd.DataFrame, t: float, near_s: float = 3.0) -> str:
    if "side" not in hits:
        return ""
    sided = hits[hits["side"].isin(["h", "o"]) & ((hits.t - t).abs() <= near_s)]
    before, after = sided[sided.t < t], sided[sided.t > t]
    near = before["side"].iloc[-1] if len(before) else after["side"].iloc[0] if len(after) else ""
    return _OTHER.get(near, "")


def _apply_sides(out: Path, user: dict[str, Any]) -> bool:
    hits = _read(out)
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


def _streaks_after_swap(hits: pd.DataFrame, mask: Any, old: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``mask`` の打球を入れかえた後の ``streaks``。今の打った側をそのまま書く。

    前に直した後で打球を足した・消したために、打ち合いの範囲が変わっていることがある。1 つの記録では「前にも直した所」と
    「初めて直した所」を書き分けられないので、前の記録の境目で分けて書く（範囲の外に残った前の記録も、消さずに残す）。
    """
    before = pd.Series(-1, index=hits.index)
    for i, s in enumerate(old):
        before[_near(hits, s["t0"], s["t1"]) & (before < 0)] = i
    touched = set(before[mask]) - {-1}
    out = [s for i, s in enumerate(old) if i not in touched]
    part = hits[mask | before.isin(touched)]
    keys = [(before[k], bool(mask[k])) for k in part.index]
    run = np.cumsum([j > 0 and keys[j] != keys[j - 1] for j in range(len(keys))])
    for _, g in part.groupby(run):
        sided = g[g["side"].isin(["h", "o"])]
        if sided.empty:
            continue
        # 目印にするのは、解析し直しても見つかる球（人が足した球ではないもの）
        found = sided[sided["method"] != MANUAL] if "method" in sided else sided
        first = (found if len(found) else sided).iloc[0]
        out.append({"t0": round(float(first.t), 3), "t1": round(float(g.t.max()), 3), "side": str(first.side)})
    return sorted(out, key=lambda s: s["t0"])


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
        for r in user["removed"]:
            r["row"]["side"] = _OTHER.get(r["row"].get("side"), r["row"].get("side"))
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
        user["streaks"] = _streaks_after_swap(hits, m, user["streaks"])
    for a in user["added"]:
        k = _nearest(hits, float(a["t"]))
        if k is not None and hits.loc[k, "side"] in _OTHER:
            a["side"] = str(hits.loc[k, "side"])
    _write(out, hits)
    _save(out, user)
    return user
