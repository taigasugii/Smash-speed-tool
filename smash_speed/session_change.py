"""1 回の練習の中の変化とばらつき：始めと終わりで、速さ・打ち出しの角度・テンポ・続いた本数がどう変わったか。

数字は 1 本ごとに揺れ、測り方の誤差もある。始めと終わりの差がその揺れで説明できるときは「変わった」と言わず、
どれだけの差なら見分けられたかを書く。

- 比べ方（``compare_ends``）：値を時刻の順に並べ、始めの 3 分の 1 と終わりの 3 分の 1 の平均（両端の 2 割ずつを除いた平均。
  外れた値に強い）を比べ、差の幅を出す（トリム平均の t 検定、Yuen）。幅が 0 をまたがなければ「変わった」。
  1 本ごとに変わる測り方の誤差は、値の揺れに入っているので、この幅にも入る。
- 一度にいくつも比べると、変わっていなくてもどれかは変わったように見える。そこで幅は、全部の比べを合わせて
  まちがって「変わった」と言うのが 5% までになるように広げる（比べる数で割る。Bonferroni）。
- 基礎打ちのテンポは、1 つの続いた打ち合いの中では似た値が続く（1 本ずつは独立でない）ので、打ち合いごとの平均を 1 つの値とする。
- 初速の 95% 信頼区間（``speed_ci_*``）は当てはめの幅だけで、本当の誤差よりずっと狭いことがある。
  だから、ばらつきを「測り方の分」と「打つ人の分」に分けることはしない。

同じ場所・同じカメラで撮った 1 本の動画の中の比べなので、全部が同じだけずれる誤差（コート合わせなど）は差には出にくい。
打つ位置が途中で変わったときは、誤差の出方も変わりうる。
"""

from __future__ import annotations

import math
from html import escape
from typing import Any, Iterable

import numpy as np

from smash_speed.shots import SHOT_TYPE_LABELS, Shot

MIN_N = 15               # 始めと終わりを比べる、いちばん少ない数（3 分の 1 ずつで 5）
MIN_SPREAD_N = 8         # ばらつきを出す、いちばん少ない数
MIN_STREAK_INTERVALS = 3  # 打ち合いの平均のテンポに使う、いちばん少ない間の数
MAX_KMH = 450.0          # これより速い初速は当てはめの失敗とみなし、数えない（``batch.MAX_PLAUSIBLE_KMH`` と同じ）
MAX_CI_FRAC = 0.6        # 95% 信頼区間の幅が初速のこの割合を超えるものは、あてにならないので数えない
TRIM = 0.2
FAMILY_ALPHA = 0.05      # 1 つのレポートの比べ全部で、まちがって「変わった」と言う割合の上限
SAME_FRAC = 0.05         # 見分けられる差が値のこの割合より小さいときだけ「あまり変わらない」と言い切る
SPEED_TYPES = ("smash", "clear", "lob", "drive", "push", "drop")  # ばらつきを出す種類（ネット・サーブは値の揺れが大きい）
MAX_ANGLE_SD = 15.0      # 打ち出しの角度のばらつきがこれより大きい種類は、向きが安定して出ていないので角度を出さない


def _inner_range(v: np.ndarray) -> float:
    """両端の ``TRIM`` ずつを除いた値の幅。"""
    v, k = np.sort(v), int(TRIM * len(v))
    return float(v[len(v) - 1 - k] - v[k])


def compare_ends(t: Iterable[float], x: Iterable[float], n_compare: int = 1) -> dict[str, Any] | None:
    """始めと終わりの 3 分の 1 ずつを比べる。数が足りなければ None。``n_compare`` は一度に比べる数。

    Returns:
        ``first``・``last``（トリム平均）、``diff``、``lo``・``hi``（差の幅）、``detectable``（これより小さい差は
        見分けられない）、``changed``、``n``（使った数）、``n_part``（片方の数）
    """
    from scipy import stats

    t, x = np.asarray(list(t), float), np.asarray(list(x), float)
    ok = np.isfinite(t) & np.isfinite(x)
    t, x = t[ok], x[ok]
    if len(x) < MIN_N:
        return None
    x = x[np.argsort(t, kind="stable")]
    m = len(x) // 3
    a, b = x[:m], x[-m:]
    fa, fb = float(stats.trim_mean(a, TRIM)), float(stats.trim_mean(b, TRIM))
    scale = max(abs(fa), abs(fb), 1e-9)
    if max(np.ptp(a), np.ptp(b)) < 1e-9 * scale:          # どちらも全部同じ値
        fb = fa if abs(fb - fa) < 1e-9 * scale else fb
        lo = hi = fb - fa
    else:
        # 整数の値（続いた本数など）は、両端を除くと残りが全部同じになり、揺れが 0 に見えることがある。そのときは除かずに比べる
        trim = TRIM if min(_inner_range(a), _inner_range(b)) > 1e-9 * scale else 0.0
        fa, fb = float(stats.trim_mean(a, trim)), float(stats.trim_mean(b, trim))
        ci = stats.ttest_ind(b, a, equal_var=False, trim=trim).confidence_interval(1 - FAMILY_ALPHA / max(n_compare, 1))
        lo, hi = float(ci.low), float(ci.high)
    return {"n": int(len(x)), "n_part": int(m), "first": fa, "last": fb, "diff": fb - fa, "lo": lo, "hi": hi,
            "detectable": (hi - lo) / 2, "changed": bool(lo > 0 or hi < 0)}


def spread(x: Iterable[float]) -> dict[str, Any] | None:
    """中央値・真ん中の半分の範囲・速い方の 1 割の境・標準偏差（真ん中の半分の幅 / 1.349。外れた値に強い）。"""
    x = np.asarray(list(x), float)
    if len(x) < MIN_SPREAD_N:
        return None
    q1, med, q3, p90 = np.percentile(x, [25, 50, 75, 90])
    return {"n": int(len(x)), "median": float(med), "q1": float(q1), "q3": float(q3), "p90": float(p90),
            "sd": float((q3 - q1) / 1.349)}


# =============================================================================
# ショットの一覧（初速・打ち出しの角度）
# =============================================================================
def launch_angle_deg(s: Shot) -> float | None:
    """打ち出しの角度 [°]（水平が 0、下向きが負）。"""
    if s.v0_x_mps is None or s.v0_y_mps is None or s.v0_z_mps is None:
        return None
    return math.degrees(math.atan2(s.v0_z_mps, math.hypot(s.v0_x_mps, s.v0_y_mps)))


def _usable(s: Shot) -> bool:
    if s.speed_kmh is None or not math.isfinite(s.speed_kmh) or s.speed_kmh > MAX_KMH:
        return False
    if s.speed_ci_low_kmh is None or s.speed_ci_high_kmh is None:
        return True
    return s.speed_ci_high_kmh - s.speed_ci_low_kmh <= MAX_CI_FRAC * s.speed_kmh


def shot_consistency(shots: list[Shot]) -> list[dict[str, Any]]:
    """打った側・種類ごとの、初速と打ち出しの角度のばらつきと、始めと終わりの比べ（本数の多い順）。"""
    out = []
    for side in ("h", "o"):
        for k in SPEED_TYPES:
            mine = [s for s in shots if s.side == side and s.shot_type == k and _usable(s)]
            if len(mine) < MIN_SPREAD_N:
                continue
            ang = [(s.t_hit_s, a) for s in mine if (a := launch_angle_deg(s)) is not None]
            sp = spread([a for _, a in ang])
            if sp is None or sp["sd"] > MAX_ANGLE_SD:
                ang, sp = [], None
            out.append({"side": side, "type": k, "label": SHOT_TYPE_LABELS[k], "n": len(mine), "angle": sp,
                        "speed": spread([s.speed_kmh for s in mine]),
                        "_speed": ([s.t_hit_s for s in mine], [s.speed_kmh for s in mine]),
                        "_angle": tuple(zip(*ang)) if ang else ((), ())})
    n = sum(len(r[k][1]) >= MIN_N for r in out for k in ("_speed", "_angle"))
    for r in out:
        r["speed_change"], r["angle_change"] = (compare_ends(*r.pop(k), n_compare=n) for k in ("_speed", "_angle"))
    return sorted(out, key=lambda r: -r["n"])


def _signed(v: float, digits: int) -> str:
    return f"{v:+.{digits}f}"


def change_words(name: str, c: dict[str, Any] | None, up: str, down: str, unit: str, digits: int = 0) -> str | None:
    """始めと終わりの比べの 1 文。差がはっきりしないときは、見分けられる差の大きさを書く。"""
    if c is None:
        return None
    if c["changed"]:
        return (f"{name}が、始めの {c['first']:.{digits}f}{unit} から終わりの {c['last']:.{digits}f}{unit} へ"
                f"{up if c['diff'] > 0 else down}（差の幅 {_signed(c['lo'], digits)}〜{_signed(c['hi'], digits)}{unit}）")
    if c["detectable"] <= SAME_FRAC * abs(c["first"]):
        return f"{name}は、始めと終わりであまり変わらない（{c['first']:.{digits}f}{unit} と {c['last']:.{digits}f}{unit}）"
    return (f"{name}に、始めと終わりではっきりした変化は見つからない（差 {_signed(c['diff'], digits)}{unit}。"
            f"この数では、およそ {c['detectable']:.{digits}f}{unit}より小さい差は、測り方の誤差や 1 本ごとの揺れと見分けられない）")


def _change_cell(c: dict[str, Any] | None, unit: str) -> str:
    if c is None:
        return "—"
    if unit == "" and c["detectable"] > 0.5 * abs(c["first"]):
        return "本数が足りない"
    mark = ("↑" if c["diff"] > 0 else "↓") if c["changed"] else "差は揺れの中"
    return f"{c['first']:.0f}→{c['last']:.0f}{unit} {mark}（±{max(c['detectable'], 0.5):.0f}）"


def consistency_section(shots: list[Shot], side_names: dict[str, str]) -> str:
    """レポートの「ばらつきと、始めから終わりへの変化」の節。本数の足りる種類がなければ空文字。"""
    rows, words, compared = [], [], 0
    for r in shot_consistency(shots):
        who = f"{side_names.get(r['side'], r['side'])}・{r['label']}"
        sp, an, cs, ca = r["speed"], r["angle"], r["speed_change"], r["angle_change"]
        rows.append([who, str(r["n"]), f"{sp['median']:.0f}", _change_cell(cs, ""),
                     f"{sp['q1']:.0f}〜{sp['q3']:.0f}", f"{sp['p90']:.0f}", "—" if an is None else f"{an['median']:.0f}°（±{an['sd']:.0f}°）",
                     _change_cell(ca, "°")])
        compared += (cs is not None) + (ca is not None)
        words += [f"{who}：{change_words(*a)}" for a in (("初速", cs, "上がった", "下がった", " km/h"),
                                                      ("打ち出しの角度", ca, "上向きに変わった", "下向きに変わった", "°"))
                  if a[1] is not None and a[1]["changed"]]
    if not rows:
        return ""
    if compared and not words:
        words = ["始めと終わりで、1 本ごとの揺れを超える変化は見つかりませんでした（変わっていないという意味ではなく、"
                 "表の ± より小さい差は、この本数では見分けられません）"]
    head = ["打った側・種類", "本数", "ふつう km/h", "始め→終わり km/h", "真ん中の半分", "速い方の 1 割", "打ち出しの角度", "角度の始め→終わり"]
    th = "".join(f"<th>{escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f'<td{" class=n" if j in (1, 2, 5) else ""}>{escape(c)}</td>' for j, c in enumerate(r))
                   + "</tr>" for r in rows)
    return ('<section><h2>ばらつきと、始めから終わりへの変化</h2>'
            + "".join(f"<p>{escape(w)}。</p>" for w in words)
            + f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'
            + '<p class="note">「ふつう」は中央値、「速い方の 1 割」は 10 本に 1 本がこれより速い値。角度は水平が 0°で、下向きがマイナス。'
              'ばらつきには、打ち方の違いと測り方の誤差の両方が入っています。始め→終わりは 3 分の 1 ずつの平均の比べ'
              f'（{MIN_N} 本から）で、（±）はこの本数で見分けられる差の目安。速さで種類を分けているので、種類が変わるほどの変化は'
              f'ここには出ません。{MIN_SPREAD_N} 本に満たない種類、値の揺れが大きいネットとサーブは出していません。</p></section>')


# =============================================================================
# 基礎打ち（テンポ・続いた本数）
# =============================================================================
def streak_rows(iv: Any, streak_t: Iterable[float], streak_hits: Iterable[float]) -> list[dict[str, Any]]:
    """続いた打ち合いごとの、始まりの時刻 ``t``・本数 ``n``・平均の打つ間隔 ``tempo``（間が少なければ None）。時刻の順。"""
    ts, ns = np.asarray(list(streak_t), float), np.asarray(list(streak_hits), float)
    order = np.argsort(ts, kind="stable")
    ts, ns = ts[order], ns[order]
    if not len(ts):
        return []
    which, dt = np.empty(0, int), np.empty(0)
    if len(iv):
        which = np.searchsorted(ts, iv["t"].to_numpy(float) + 2e-3, side="right") - 1
        dt = iv["dt"].to_numpy(float)
    return [{"t": float(ts[k]), "n": int(ns[k]),
             "tempo": float(np.mean(dt[which == k])) if (which == k).sum() >= MIN_STREAK_INTERVALS else None}
            for k in range(len(ts))]


def drill_changes(iv: Any, streak_t: Iterable[float], streak_hits: Iterable[float]) -> dict[str, Any]:
    """基礎打ちの始めと終わりの比べ。``iv`` は打球の間の表（列 ``t, dt``。``drill.repair_intervals``）、``streak_t``・``streak_hits``
    は続いた打ち合いの始まりの時刻と本数。

    テンポは打ち合いごとの平均の間を、本数は（長いものが数本混ざるので）対数にして比べ、終わり / 始めの比にして返す。
    """
    rows = streak_rows(iv, streak_t, streak_hits)
    out: dict[str, Any] = {"tempo": None, "streak_hits": None}
    tempo = [(x["t"], x["tempo"]) for x in rows if x["tempo"] is not None]
    if tempo:
        out["tempo"] = compare_ends(*zip(*tempo), n_compare=2)
    ts, ns = np.array([x["t"] for x in rows]), np.array([x["n"] for x in rows], float)
    c = compare_ends(ts, np.log(np.maximum(ns, 1)), n_compare=2)
    if c is not None:
        c = {**c, **{k: float(math.exp(c[k])) for k in ("first", "last")},
             "ratio": math.exp(c["diff"]), "ratio_lo": math.exp(c["lo"]), "ratio_hi": math.exp(c["hi"])}
        out["streak_hits"] = c
    return out


def drill_change_words(c: dict[str, Any]) -> list[str]:
    """``drill_changes`` の言葉。"""
    words = []
    w = change_words("打つ間隔", c.get("tempo"), "長くなった（テンポが落ちた）", "短くなった（テンポが上がった）", " 秒", 2)
    if w:
        words.append(w)
    s = c.get("streak_hits")
    if s and s["changed"]:
        words.append(f"続いた本数が、始めのおよそ {s['first']:.0f} 本から終わりのおよそ {s['last']:.0f} 本へ"
                     f"{'増えた' if s['diff'] > 0 else '減った'}（{s['ratio']:.1f} 倍。幅 {s['ratio_lo']:.1f}〜{s['ratio_hi']:.1f} 倍）")
    elif s:
        words.append(f"続いた本数に、始めと終わりではっきりした変化は見つからない（およそ {s['first']:.0f} 本と {s['last']:.0f} 本。"
                     f"この回数では、およそ {math.exp(s['detectable']):.1f} 倍までの差は見分けられない）")
    if not words:
        words.append(f"続いた打ち合いが少ないので、始めと終わりの比べは出していない（{MIN_N} 回から）")
    return words
