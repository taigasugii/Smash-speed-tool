"""配球とショットのつながり：打った人ごとに、どこへ落としているか・どこで打たされているか・何のあとに何を打つか。

``rally_stats`` の着地点の図は種類ごとで、2 人の分が混ざっている。ここでは打った側（1 対 1 なら選手）ごとに分け、
左右は **打つ人から見た向き**（ネットに向かって左・右）にそろえる。入力は ``shots.Shot`` の列。

- 落とした所（``placement``）：相手の半面を 前・中・後 × 左・中央・右 に分けた本数。打ち返されたショットは、そのまま
  飛んだら落ちた所（``Shot.land_x_m``。``rally_stats`` と同じ）。
- 打たされた所（``contact``）：自分の半面で、打点が前・中・後 × 左・中央・右 のどこだったか。サーブは入れない。
- つながり（``answers``）：相手のショットの種類ごとに、次に何を打ったか。同じラリーで続けて打った、打った側が
  入れ替わっている 2 本だけを数える（間の打球を見落とした所は、側が続くので入らない）。

本数が少ない割合は、1 本の違いで大きく変わる。``MIN_MAP`` 本に満たない図と、``MIN_ROW`` 本に満たない行は出さない
（合わせた本数だけを知らせる）。「多い」と言葉にするのは、偶然ではめったに起きない偏り（``P_WORD``）だけにする。
"""

from __future__ import annotations

from html import escape
from typing import Any, Iterable

from smash_speed.rally_stats import DEPTH_NAMES
from smash_speed.shots import SHOT_TYPE_LABELS, SHOT_TYPES, Shot

LANE_NAMES = ("左", "中央", "右")   # 打つ人がネットに向かって見た向き
MIN_MAP = 10          # 図と割合を出す、いちばん少ない本数
MIN_ROW = 8           # つながりの 1 行（相手の 1 種類への返球）を出す、いちばん少ない本数
MAX_GAP_S = 4.0       # 続けて打ったとみなす打球の間の上限 [s]（高いクリアでも 2.5 秒ほど）
OUTSIDE_M = 1.0       # コートの線からこれより外の着地点は、当てはめの外れとみなして数えない [m]
P_WORD = 0.0005       # 偏りを言葉にする基準：偏りがないときに、これだけ偏る確率の上限


def lane_of(y_m: float, side: str, half_width_m: float) -> int:
    """コートの幅を 3 つに分けた番号（0 左・1 中央・2 右。``side`` の側に立ち、ネットに向かって見た向き）。"""
    left = y_m if side == "h" else -y_m   # h の側（x < 0）は +x を向くので、+y が左
    return 0 if left > half_width_m / 3 else 2 if left < -half_width_m / 3 else 1


def _depth_of(x_m: float, half_length_m: float) -> int:
    return min(int(abs(x_m) / (half_length_m / 3)), 2)


def _grid(points: Iterable[tuple[int, int]]) -> list[list[int]]:
    g = [[0] * 3 for _ in range(3)]
    for d, lane in points:
        g[d][lane] += 1
    return g


def placement(shots: list[Shot], side: str, court: dict[str, Any] | None = None) -> dict[str, Any]:
    """``side`` の人が打ったショットの落とした所。``grid[深さ][左右]`` の本数・合計 ``n``・線の外へ出た本数 ``n_out``。"""
    c = court or {}
    half_len, half_w = c.get("half_length_m", 6.70), c.get("half_width_doubles_m", 3.05)
    points, n_out = [], 0
    for s in shots:
        if s.side != side or s.land_x_m is None or s.land_y_m is None or s.land_x_m * (-1 if side == "h" else 1) >= 0:
            continue  # ネットを越えなかったものは、落とした所に数えない
        if abs(s.land_x_m) > half_len + OUTSIDE_M or abs(s.land_y_m) > half_w + OUTSIDE_M:
            continue
        if abs(s.land_x_m) > half_len or abs(s.land_y_m) > half_w:
            n_out += 1
        points.append((_depth_of(s.land_x_m, half_len), lane_of(s.land_y_m, side, half_w)))
    return {"n": len(points), "n_out": n_out, "grid": _grid(points)}


def contact(shots: list[Shot], side: str, court: dict[str, Any] | None = None) -> dict[str, Any]:
    """``side`` の人が打たされた所（打点の真下）。サーブは自分で決めた場所なので入れない。"""
    c = court or {}
    half_len, half_w = c.get("half_length_m", 6.70), c.get("half_width_doubles_m", 3.05)
    points = [(_depth_of(s.hit_x_m, half_len), lane_of(s.hit_y_m, side, half_w)) for s in shots
              if s.side == side and s.shot_type != "serve" and s.index_in_rally != 1
              and s.hit_x_m is not None and s.hit_y_m is not None
              and abs(s.hit_x_m) <= half_len + 2 and abs(s.hit_y_m) <= half_w + OUTSIDE_M]
    return {"n": len(points), "grid": _grid(points)}


def answer_pairs(shots: list[Shot], side: str) -> list[tuple[str, str]]:
    """（相手のショットの種類、``side`` の人の返球の種類）の列。どちらかの種類が分からないものは入れない。"""
    by_rally: dict[int, list[Shot]] = {}
    for s in shots:
        if s.rally_id is not None:
            by_rally.setdefault(s.rally_id, []).append(s)
    out = []
    for mine in by_rally.values():
        mine.sort(key=lambda s: s.t_hit_s)
        for a, b in zip(mine, mine[1:]):
            if (b.side == side and a.side and a.side != side and b.t_hit_s - a.t_hit_s <= MAX_GAP_S
                    and "unknown" not in (a.shot_type, b.shot_type)):
                out.append((a.shot_type, b.shot_type))
    return out


def answers(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """相手のショットの種類ごとの返球の表。``MIN_ROW`` 本に満たない種類は ``n_hidden`` にまとめる。"""
    rows, hidden = {}, 0
    for k in SHOT_TYPES:
        mine = [b for a, b in pairs if a == k]
        if len(mine) < MIN_ROW:
            hidden += len(mine)
            continue
        counts = {t: mine.count(t) for t in SHOT_TYPES if t in mine}
        rows[k] = {"n": len(mine), "answers": dict(sorted(counts.items(), key=lambda kv: -kv[1]))}
    return {"n": len(pairs), "n_hidden": hidden, "rows": dict(sorted(rows.items(), key=lambda kv: -kv[1]["n"]))}


def _words(side_stats: dict[str, Any], pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """はっきりした偏りだけを言葉にする。左右は 1/3 ずつ、つながりはその人のほかの返球と比べる。"""
    from scipy.stats import binom, hypergeom

    out = []
    for key, text in (("placement", "落とした所は{}に集まっています"), ("contact", "{}で打たされることが多くなっています")):
        g, n = side_stats[key]["grid"], side_stats[key]["n"]
        if n < MIN_MAP:
            continue
        lanes = [sum(g[d][k] for d in range(3)) for k in range(3)]
        k = max(range(3), key=lambda i: lanes[i])
        if binom.sf(lanes[k] - 1, n, 1 / 3) <= P_WORD / 3:
            name = ("自分から見て" if k != 1 else "") + LANE_NAMES[k] + ("側" if k != 1 else "")
            out.append({"kind": key, "n": lanes[k], "of": n,
                        "text": f"{text.format(name)}（{n} 本のうち {lanes[k]} 本・{100 * lanes[k] / n:.0f}%）"})
    total = len(pairs)
    for a, row in side_stats["answers"]["rows"].items():
        for b, n in row["answers"].items():
            all_b = sum(y == b for _, y in pairs)
            others = total - row["n"]
            # ほかのショットへの返球と比べて多いか（この行の本数 row["n"] を、全体からくじで引いたときの確率）
            if others >= MIN_ROW and hypergeom.sf(n - 1, total, all_b, row["n"]) <= P_WORD:
                rest = 100 * (all_b - n) / others
                out.append({"kind": "answer", "n": n, "of": row["n"], "text":
                            f"相手の{SHOT_TYPE_LABELS[a]}には{SHOT_TYPE_LABELS[b]}で返すことが多くなっています"
                            f"（{row['n']} 本のうち {n} 本・{100 * n / row['n']:.0f}%。ほかのショットへの返球では {rest:.0f}%）"})
    return out


def shot_patterns(shots: list[Shot], court: dict[str, Any] | None = None) -> dict[str, Any]:
    """打った側（h・o）ごとの配球・打たされた所・つながり・言葉。"""
    out: dict[str, Any] = {"depth_names": list(DEPTH_NAMES), "lane_names": list(LANE_NAMES), "sides": {}}
    for side in ("h", "o"):
        pairs = answer_pairs(shots, side)
        st = {"placement": placement(shots, side, court), "contact": contact(shots, side, court), "answers": answers(pairs)}
        st["words"] = _words(st, pairs)
        out["sides"][side] = st
    return out


# =============================================================================
# レポートの節
# =============================================================================
def half_court_svg(grid: list[list[int]], title: str, net_at_top: bool) -> str:
    """半面を 9 つに分けた図（打つ人から見た向き。左が左）。マスの色が濃いほど多い。

    ``net_at_top`` が真なら自分の半面（ネットが上）、偽なら相手の半面（ネットが下で、奥が上）。
    """
    n = sum(map(sum, grid))
    top = max(1, max(map(max, grid)))
    w, h = 74, 40
    cells = []
    for d in range(3):
        for k in range(3):
            v = grid[d][k]
            y = 24 + (d if net_at_top else 2 - d) * h
            level = 0 if v == 0 else -(-4 * v // top)
            cells.append(f'<rect class="z{level}" x="{30 + k * w}" y="{y}" width="{w}" height="{h}"/>'
                         f'<rect class="court" x="{30 + k * w}" y="{y}" width="{w}" height="{h}"/>'
                         f'<text class="num" x="{30 + (k + 0.5) * w:.0f}" y="{y + 25}" text-anchor="middle">'
                         f'{100 * v / n:.0f}%</text>')
    depth = "".join(f'<text class="cap" x="22" y="{24 + (d if net_at_top else 2 - d) * h + 25}" text-anchor="end">'
                    f'{DEPTH_NAMES[d]}</text>' for d in range(3))
    net_y = 24 if net_at_top else 24 + 3 * h
    lanes = "".join(f'<text class="cap" x="{30 + (k + 0.5) * w:.0f}" y="{24 + 3 * h + 16}" text-anchor="middle">'
                    f'{LANE_NAMES[k]}</text>' for k in range(3))
    return (f'<svg class="lm sp" viewBox="0 0 260 166" width="100%" role="img" aria-label="{escape(title)}">'
            f'<text class="title" x="30" y="14">{escape(title)}</text>{"".join(cells)}{depth}{lanes}'
            f'<line class="net" x1="24" x2="{36 + 3 * w}" y1="{net_y}" y2="{net_y}"/></svg>')


def patterns_section(shots: list[Shot], court: dict[str, Any] | None, side_names: dict[str, str]) -> str:
    """レポートの「配球とつながり」の節。2 人とも本数が足りなければ空文字。"""
    from smash_speed.rally_stats import SVG_STYLE

    st = shot_patterns(shots, court)
    parts = []
    for side, s in st["sides"].items():
        maps = [half_court_svg(s[key]["grid"], f"{name}（{s[key]['n']} 本）", net_at_top) for key, name, net_at_top in
                (("placement", "落とした所（相手のコート）", False), ("contact", "打たされた所（自分のコート）", True))
                if s[key]["n"] >= MIN_MAP]
        rows = s["answers"]["rows"]
        if not maps and not rows:
            continue
        body = "".join(
            f'<tr><td>{escape(SHOT_TYPE_LABELS[a])}</td><td class="n">{r["n"]}</td><td>'
            + "、".join(f'{escape(SHOT_TYPE_LABELS[b])} {100 * n / r["n"]:.0f}%' for b, n in list(r["answers"].items())[:3])
            + "</td></tr>" for a, r in rows.items())
        hidden = s["answers"]["n_hidden"]
        parts.append(
            f'<h3>{escape(side_names.get(side, side))}の人</h3>'
            + "".join(f"<p>{escape(w['text'])}。</p>" for w in s["words"])
            + (f'<div class="courts">{"".join(f"<div>{m}</div>" for m in maps)}</div>' if maps else "")
            + (f'<table class="kv"><thead><tr><th>相手のショット</th><th>本数</th><th>次に打ったショット（多い順）</th></tr></thead>'
               f'<tbody>{body}</tbody></table>' if rows else "")
            + (f'<p class="note">ほかの種類への返球 {hidden} 本は、種類ごとの本数が {MIN_ROW} 本に満たないので出していません。</p>'
               if hidden else ""))
    if not parts:
        return ""
    style = (f'<style>{SVG_STYLE}.sp .num {{ fill: var(--ink); font-size: 13px; }} '
             '.sp .cap { fill: var(--ink2); font-size: 12px; }</style>')
    return ('<section><h2>配球とつながり</h2>' + style + "".join(parts)
            + '<p class="note">左右は、打つ人がネットに向かって見た向きです。打ち返されたショットの「落とした所」は、そのまま飛んだら'
              f'落ちた所です。{MIN_MAP} 本に満たない図は出していません。種類は軌道から決めた目安なので、つながりも目安です。</p></section>')
