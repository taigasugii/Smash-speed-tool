"""1 本の動画の統計を、スマホでも見やすい 1 枚のページ（HTML）にまとめる（ROADMAP C3）。

ショットの一覧の出力先（``shot_list.analyze_video`` の ``shots.csv``・``rallies.csv``・``shot_list.json``）から、
``rally_stats`` の統計を出し、``report.html`` に書き出す。ページは 1 つのファイルで完結する（外のファイル・
ネットを使わない。メールで送る・スマホに入れるだけで見られる）。PDF は、ブラウザの「印刷」→「PDF に保存」で作る
（印刷用の見た目にしてある）。

ページの中身（上から）：

1. 動画の名前・撮った日時・解析した区間
2. 大きな数字：ラリーの数・ショットの数・いちばん速い初速（種類）・ラリーの平均の長さ
3. ショットの種類の割合（横の棒）と、種類ごとの本数・平均と最高の初速の表（打った側ごとにも）
4. ラリーの長さ（本数）の分布（棒）
5. 着地点の分布図（``rally_stats.landing_svg``）
6. 打った人ごとの配球と、何のあとに何を打つか（``shot_patterns``。本数が足りるときだけ）
7. 選手の動き（選手の位置も出したときだけ。``movement`` の移動距離・速さの表と、いた場所の分布図）
8. ダブルス（1 側に 2 人の選手がいたときだけ。``doubles`` の選手ごとの本数・陣形・ローテーション・落とされた所）
9. 速いショット 10 本と、ラリーの一覧の表

基礎打ちの出力先（``drill``）には、``build_drill_report`` で「基礎打ち」の節のレポートを書く（G5）。

``python -m smash_speed.rally_report <ショットの一覧の出力先>`` で書き出す（``shot_list.analyze_video`` も最後に書き出す）。
"""

from __future__ import annotations

import json
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import numpy as np

from smash_speed.movement import MOVEMENT_SVG, load_movement
from smash_speed.rally_stats import END_REASON_LABELS, LANDING_FILE, MAX_RUN_MPS, landing_svg, landing_types, rally_stats
from smash_speed.session_change import consistency_section
from smash_speed.shot_patterns import patterns_section
from smash_speed.shots import RALLIES_FILE, SHOT_TYPE_LABELS, SHOTS_FILE, Rally, Shot, read_rallies, read_shots
from smash_speed.speed_range import range_text, reliable, unsure_mark

REPORT_FILE = "report.html"
SHOT_LIST_FILE = "shot_list.json"   # shot_list.SHOT_LIST_FILE と同じ（読み込みの循環を避けて、ここにも書く）
SIDE_NAMES = {"h": "h の側", "o": "o の側", "": "分からない"}  # 手前・奥はカメラの位置で変わるので書かない

CSS = """
:root { color-scheme: light; --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --bar: #2a78d6; --border: rgba(11,11,11,0.10); }
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) { color-scheme: dark; --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec;
    --ink2: #c3c2b7; --grid: #2c2c2a; --axis: #383835; --bar: #3987e5; --border: rgba(255,255,255,0.10); }
}
:root[data-theme="dark"] { color-scheme: dark; --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec;
  --ink2: #c3c2b7; --grid: #2c2c2a; --axis: #383835; --bar: #3987e5; --border: rgba(255,255,255,0.10); }
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
  font-family: system-ui, -apple-system, "Segoe UI", "Yu Gothic UI", "Hiragino Sans", sans-serif; line-height: 1.5; }
main { max-width: 760px; margin: 0 auto; padding: 16px; }
h1 { font-size: 1.35rem; margin: 0.2rem 0 0.1rem; overflow-wrap: anywhere; }
h2 { font-size: 1.05rem; margin: 0 0 0.6rem; }
h3 { font-size: 0.95rem; margin: 1rem 0 0.4rem; }
.meta, .note { color: var(--ink2); font-size: 0.85rem; margin: 0; }
section { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px;
  margin: 14px 0; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 14px 0; }
.tile { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
.tile .k { color: var(--ink2); font-size: 0.8rem; }
.tile .v { font-size: 1.6rem; font-weight: 650; }
.tile .s { color: var(--ink2); font-size: 0.8rem; }
.bars { margin: 4px 0 10px; }
.bars .row { display: grid; grid-template-columns: 6.5em 1fr; align-items: center; gap: 8px; min-height: 28px; }
.bars .lab { text-align: right; font-size: 0.85rem; }
.bars .track { display: flex; align-items: center; gap: 6px; border-left: 1px solid var(--axis); min-height: 28px; }
.bars .bar { display: block; height: 16px; background: var(--bar); border-radius: 0 4px 4px 0; min-width: 0; }
.bars .val { color: var(--ink2); font-size: 0.8rem; white-space: nowrap; font-variant-numeric: tabular-nums; }
.bars .row:hover .bar { opacity: 0.8; }
.courts { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 10px; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 0.85rem; }
th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th { color: var(--ink2); font-weight: 600; }
td.n { text-align: right; font-variant-numeric: tabular-nums; }
table.kv td { white-space: normal; }
table.kv td.n { white-space: nowrap; vertical-align: top; }
details summary { cursor: pointer; color: var(--ink2); font-size: 0.85rem; margin-top: 8px; }
@media print {
  body { background: #fff; }
  section, .tile { break-inside: avoid; border-color: #ccc; }
  details { display: block; }
  details > summary { display: none; }
}
"""


# スマホの幅では、列の多い表（``class="cards"``）の 1 行を 1 つのまとまりにして 2 つずつ並べる。横に長いままだと、右の列
# （最高の速さなど）が画面の外に隠れて、あることに気づけない
PHONE_CSS = """
@media (max-width: 560px) {
  th, td { padding: 5px 4px; }
  th { white-space: normal; }
  table.cards thead { display: none; }
  table.cards tr { display: grid; grid-template-columns: 1fr 1fr; gap: 2px 10px; padding: 8px 0; border-bottom: 1px solid var(--grid); }
  table.cards td, table.cards td.n { border: 0; padding: 0 4px; text-align: left; white-space: normal; }
  table.cards td:first-child { grid-column: 1 / -1; font-weight: 600; }
  svg.lm { max-width: 100%; height: auto; }
  table.cards td::before { content: attr(data-l) "："; color: var(--ink2); font-size: 0.8rem; font-weight: 400; }
}
"""
CSS += PHONE_CSS
STACK_COLS = 6      # これ以上の列の表は、スマホでは縦に並べる


def _f(v: float | None, fmt: str = "{:.0f}", none: str = "—") -> str:
    return none if v is None else fmt.format(v)


def bars_html(items: list[tuple[str, float, str]], max_value: float | None = None) -> str:
    """横の棒グラフ（1 色。HTML なので、スマホでも文字が小さくならない）。items は（名前、値、値の文字）。

    棒に指を乗せると名前と値が出る。値は棒の右に書く。
    """
    if not items:
        return ""
    top = max_value or max(v for _, v, _ in items) or 1.0
    rows = "".join(
        f'<div class="row" title="{escape(name)}：{escape(text)}"><span class="lab">{escape(name)}</span>'
        f'<span class="track"><span class="bar" style="width:{100 * max(v, 0) / top:.1f}%"></span>'
        f'<span class="val">{escape(text)}</span></span></div>' for name, v, text in items)
    return f'<div class="bars" role="list">{rows}</div>'


def _table(head: list[str], rows: list[list[str]], numeric: set[int] | None = None, long: bool = False) -> str:
    """``long`` は、列は少ないが 1 つの値が長い表（スマホでは、列の多い表と同じに縦に並べる）。"""
    numeric = numeric or set()
    stack = long or len(head) >= STACK_COLS
    th = "".join(f"<th>{escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f'<td{" class=n" if j in numeric else ""}{_label(head[j]) if stack else ""}>{escape(c)}</td>'
                                    for j, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="scroll"><table{" class=cards" if stack else ""}><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def _label(head: str) -> str:
    """スマホで縦に並べるときに、値の前に出す列の名前。"""
    return f' data-l="{escape(head)}"'


def _recorded_at(info: dict[str, Any]) -> str:
    """撮った日時（``shot_list.json`` の ``recorded_at``。なければ空文字）を読みやすい形にする。"""
    v = info.get("recorded_at") or ""
    try:
        return datetime.fromisoformat(v.replace("Z", "+00:00")).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return v


def _span(info: dict[str, Any]) -> str:
    a, b = info.get("start_s"), info.get("end_s")
    if a is None and b is None:
        return "動画全体"
    return f"{_f(a, '{:.1f}', '0')}〜{_f(b, '{:.1f}', '終わり')} 秒"


def movement_section(movement: dict[str, Any], svg: str = "") -> str:
    """選手の動きの節（``movement.json`` の中身と ``movement.svg``）。選手がいなければ空文字。"""
    def mixed(p: dict[str, Any]) -> bool:
        return (p.get("max_speed_mps") or 0) > MAX_RUN_MPS

    rows = [[SIDE_NAMES.get(p["side"], p["side"]) + (f"・{p['player'] + 1} 人目" if p["player"] else ""),
             _f(p["seconds"]), _f(p["distance_m"]), _f(p["distance_per_min_m"]),
             _f(p.get("rally_mean_distance_m"), "{:.1f}"), _f(None if mixed(p) else p["max_speed_mps"], "{:.1f}"),
             _f(None if p["moving_share"] is None else 100 * p["moving_share"])]
            for p in movement.get("players", {}).values()]
    if not rows:
        return ""
    # いた場所：自分の半面の前・中・後（ネットからの深さ）と、コートの外にいた時間の割合
    depth = movement.get("depth_names") or ["前", "中", "後"]
    zone_rows = []
    for p in movement.get("players", {}).values():
        z = p.get("zones") or {}
        grid = z.get("grid") or []
        if not grid:
            continue
        zone_rows.append([SIDE_NAMES.get(p["side"], p["side"]) + (f"・{p['player'] + 1} 人目" if p["player"] else "")]
                         + [_f(100 * sum(row), "{:.0f}") for row in grid]
                         + [_f(100 * z.get("outside", 0.0), "{:.0f}")])
    zones = (_table(["選手"] + [f"{d} %" for d in depth] + ["コートの外 %"], zone_rows, set(range(1, len(depth) + 2)))
             if zone_rows else "")
    return ('<section><h2>選手の動き</h2>'
            + _table(["選手", "時間 秒", "移動距離 m", "1 分あたり m", "1 ラリーあたり m", "最高の速さ m/s",
                      "動いていた割合 %"], rows, {1, 2, 3, 4, 5, 6})
            + ('<p class="note">最高の速さが「—」の人は、別の人の位置が混ざっているとみられます（人が出せない速さになった）。'
               '移動距離も実際より長く出ています。</p>' if any(map(mixed, movement["players"].values())) else "")
            + (f'<div>{svg}</div>' if svg else "")
            + (f'<details><summary>いた場所の割合（ネットからの深さ）</summary>{zones}</details>' if zones else "")
            + '<p class="note">足元の位置をならしてから測った目安です（揺れを強くならすほど短く出ます）。'
              '「動いていた」は秒速 1 m より速く動いていた時間。図は色が濃いマスほど長くいた所で、十字は平均の位置。</p>'
              '</section>')


def doubles_section(d: dict[str, Any], svg: str = "") -> str:
    """ダブルスの節（``doubles.json`` の中身と、落とされた所の図）。2 人の側がなければ空文字。"""
    if not d or not d.get("players"):
        return ""
    pct = lambda v: _f(None if v is None else 100 * v)  # noqa: E731
    rows = [[name, SIDE_NAMES.get(p["side"], p["side"]), str(p["n_shots"]), pct(p.get("share_of_pair")),
             _f(p.get("max_kmh")), _f(p.get("mean_kmh")), str(p.get("n_front", 0)), str(p.get("n_mid", 0)),
             str(p.get("n_back", 0)), _f(p.get("distance_m"))] for name, p in d["players"].items()]
    parts = ['<section><h2>ダブルス</h2>',
             _table(["選手", "側", "打った本数", "ペアの中の割合 %", "最高 km/h", "平均 km/h", "前で", "中で", "後ろで",
                     "移動距離 m"], rows, set(range(2, 10))),
             '<p class="note">選手は P1〜P4 と呼んでいます（P1・P2 が h の側、P3・P4 が o の側）。「前で・中で・後ろで」は、'
             '打ったときに立っていた所（ネットからの深さを 3 つに分けたもの）ごとの本数です。</p>']
    form = d.get("formation") or {}
    if form:
        frows = []
        for side, f in form.items():
            front = "、".join(f"{k} {100 * v:.0f}%" for k, v in (f.get("front_share") or {}).items())
            frows.append([SIDE_NAMES.get(side, side), pct(f.get("attack")), pct(f.get("defence")),
                          pct(f.get("transition")), str(f.get("n_changes", 0)), front or "—"])
        parts += ['<h3>陣形</h3>',
                  _table(["側", "前後（攻めの形）%", "横並び（守りの形）%", "移っている途中 %", "形が変わった回数",
                          "前後のとき前にいた割合"], frows, {1, 2, 3, 4}),
                  '<p class="note">ラリーの間の時間の割合です。2 人がコートの縦に並んでいれば「前後」、横に並んでいれば「横並び」と数えています。</p>']
    rot = d.get("rotation") or {}
    rrows = []
    for side, r in rot.items():
        for kind, label in (("lift", "上げた後（ロブ・クリア）→ 横並び"), ("attack", "攻めた後（スマッシュ・ドロップなど）→ 前後")):
            k = r.get(kind) or {}
            if not k.get("n"):
                continue
            rrows.append([SIDE_NAMES.get(side, side), label, str(k["n"]),
                          f"{k['n_in_time']} / {k['n_judged']}" if k.get("n_judged") else "—",
                          _f(k.get("median_s"), "{:.1f}")])
    if rrows:
        parts += ['<h3>ローテーション</h3>',
                  _table(["側", "場面", "本数", "相手が打つまでに形になれた", "かかった時間 秒（まん中の値）"], rrows, {2, 3, 4}, long=True),
                  '<p class="note">「かかった時間」は、打ってからその形になるまで（打ったときにもうその形だったものは除く）。'
                  '相手が打ち返さなかったショットは「なれた」の数に入れていません。</p>']
    gaps = d.get("gaps") or {}
    grows = [[SIDE_NAMES.get(side, side), str(g["n"])] + [str(g["by_kind"][k]["n"]) for k in g["by_kind"]]
             + [_f(g.get("mean_d_near_m"), "{:.1f}")] for side, g in gaps.items() if g.get("n")]
    if grows:
        kinds = [v["label"] for v in next(iter(gaps.values()))["by_kind"].values()]
        parts += ['<h3>落とされた所</h3>',
                  _table(["落とされた側", "本数"] + kinds + ["近い方の選手からの距離 m（平均）"], grows,
                         set(range(1, len(kinds) + 3))),
                  f'<div>{svg}</div>' if svg else "",
                  '<p class="note">自分たちのコートに落ちたシャトルが、相手が打った瞬間の 2 人の立ち位置から見てどこだったかです。'
                  '「2 人の間」が多ければ、どちらが取るかの決めごとを確かめてください。</p>']
    h = d.get("hitters") or {}
    if h.get("n"):
        parts.append(f'<p class="note">誰が打ったかは、打った瞬間のシャトルと 2 人の位置から決めた目安です'
                     f'（{h["n"]} 本のうち、2 人の差が小さく確かでないもの {h.get("n_low_conf", 0)} 本）。'
                     '2 人が重なって写る向きのカメラでは間違えやすくなります。</p>')
    parts.append('</section>')
    return "".join(parts)


def build_report(shots: list[Shot], rallies: list[Rally], info: dict[str, Any] | None = None,
                 court: dict[str, Any] | None = None, title: str | None = None,
                 movement: dict[str, Any] | None = None, movement_svg: str = "",
                 doubles: dict[str, Any] | None = None) -> str:
    """レポートの HTML（1 つのファイルで完結する）。``movement`` があれば選手の動きの節、``doubles`` があればダブルスの節も入れる。"""
    info = info or {}
    st = rally_stats(shots, rallies, court)
    name = title or (Path(info["video"]).name if info.get("video") else "ショットの統計")
    meta = [x for x in (_recorded_at(info) and f"撮影 {_recorded_at(info)}", f"解析した区間：{_span(info)}",
                        f"作成 {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                        info.get("calib_note")) if x]

    fastest = max(reliable(shots), key=lambda s: s.speed_kmh, default=None)
    rs, sec = st["rally_shots"], st["rally_seconds"]
    tiles = [("ラリー", f"{st['n_rallies']}", f"最長 {_f(rs['max'])} 本" if rs["n"] else ""),
             ("ショット", f"{st['n_shots']}", f"初速が出たもの {st['n_shots_with_speed']} 本"),
             ("いちばん速い初速", f"{_f(fastest.speed_kmh if fastest else None)} km/h{unsure_mark(fastest) if fastest else ''}",
              f"{SHOT_TYPE_LABELS[fastest.shot_type]}・{fastest.t_hit_s:.1f} 秒{range_text(fastest)}" if fastest else ""),
             ("ラリーの平均", f"{_f(rs['mean'], '{:.1f}')} 本", f"{_f(sec['mean'], '{:.1f}')} 秒" if sec["n"] else "")]
    tiles_html = "".join(f'<div class="tile"><div class="k">{escape(k)}</div><div class="v">{escape(v)}</div>'
                         f'<div class="s">{escape(s)}</div></div>' for k, v, s in tiles)

    types = st["types"]
    known = [(k, v) for k, v in types.items() if k != "unknown"]
    known.sort(key=lambda kv: -kv[1]["n"])
    share_bars = bars_html([(v["label"], v["share"] or 0.0, f"{v['n']} 本（{100 * (v['share'] or 0):.0f}%）")
                          for _, v in known])
    unknown = types.get("unknown", {}).get("n", 0)
    n_low = sum(v.get("n_low_confidence", 0) for _, v in known)
    unsure = any(v["n_speed"] and not v["n_reliable"] for t in (types, *st["types_by_side"].values())
                 for k, v in t.items() if k != "unknown")

    def speeds(v: dict[str, Any]) -> list[str]:
        """本数・平均に使った本数・平均・最高。確かな初速が 1 本もなければ「？」を付ける。"""
        q = "？" if v["n_speed"] and not v["n_reliable"] else ""
        return [str(v["n"]), str(v["n_reliable"]), *(_f(v[k]) + q for k in ("mean_kmh", "max_kmh"))]

    speed_rows = [[v["label"], *speeds(v)] for _, v in known]
    side_rows = []
    for side in ("h", "o"):
        for k, v in st["types_by_side"][side].items():
            if k != "unknown":
                side_rows.append([SIDE_NAMES[side], v["label"], *speeds(v)])
    speed_bars = bars_html([(v["label"], v["max_kmh"], f"最高 {v['max_kmh']:.0f} km/h") for _, v in
                          sorted(known, key=lambda kv: -(kv[1]["max_kmh"] or 0)) if v["max_kmh"] is not None and v["n_reliable"]])

    hist = st["rally_length_hist"]
    hist_bars = bars_html([(h["label"], float(h["n"]), f"{h['n']} ラリー") for h in hist]) if rallies else ""
    ends = "、".join(f"{v['label']} {v['n']}" for v in st["end_reasons"].values())
    wins = "、".join(f"{SIDE_NAMES[k]} {n}" for k, n in sorted(st["points_won"].items()))

    land = "".join(f"<div>{landing_svg(shots, court, columns=1, types=[k])}</div>" for k in landing_types(shots))
    top10 = sorted(reliable(shots), key=lambda s: -s.speed_kmh)[:10]
    top_rows = [[f"{s.t_hit_s:.2f}", SHOT_TYPE_LABELS[s.shot_type], _f(s.speed_kmh) + unsure_mark(s),
                 f"{s.rally_id or '—'}・{s.index_in_rally or '—'}", SIDE_NAMES.get(s.side, s.side)] for s in top10]
    rally_rows = [[str(r.rally_id), f"{r.t_start_s:.1f}", str(r.n_shots),
                   _f(None if r.t_end_s is None else r.t_end_s - r.t_start_s, "{:.1f}"),
                   END_REASON_LABELS.get(r.end_reason, r.end_reason), SIDE_NAMES.get(r.winner_side, r.winner_side)]
                  for r in sorted(rallies, key=lambda r: r.t_start_s)]

    parts = [
        f'<header><p class="meta">ショットの統計</p><h1>{escape(name)}</h1>'
        f'<p class="meta">{escape("・".join(meta))}</p></header>',
        (f'<p class="note"><b>注意</b>：{escape(info["camera_moved"]["text"])}</p>' if info.get("camera_moved") else "")
        + f'<div class="tiles">{tiles_html}</div>',
        '<section><h2>ショットの種類の割合</h2>' + (share_bars or '<p class="note">種類の分かったショットがありません。</p>')
        + (f'<p class="note">種類が分からないショット {unknown} 本は割合に入れていません。</p>' if unknown else "")
        + '<p class="note">種類は軌道から決まりで決めた目安です（手で直した正解との比べはまだ）。</p></section>',
        '<section><h2>種類ごとの初速</h2>' + speed_bars
        + _table(["種類", "本数", "使った本数", "平均 km/h", "最高 km/h"], speed_rows, {1, 2, 3, 4})
        + (f'<details><summary>打った側ごと</summary>'
           + _table(["打った側", "種類", "本数", "使った本数", "平均 km/h", "最高 km/h"], side_rows, {2, 3, 4, 5}) + '</details>'
           if side_rows else "")
        + (f'<p class="note">初速の確かさが低いショット {n_low} 本は、平均と最高に入れていません（大きく外れた 1 本が最高になるのを防ぐため）。'
           + ("「？」は、確かさの低い初速しかなく、それで出した値です。" if unsure else "") + "</p>" if n_low else "")
        + '</section>',
    ]
    if hist_bars:
        parts.append('<section><h2>ラリーの長さ</h2>' + hist_bars
                     + f'<p class="note">平均 {_f(rs["mean"], "{:.1f}")} 本・まん中の値 {_f(rs["median"], "{:.1f}")} 本'
                     + (f'、平均 {_f(sec["mean"], "{:.1f}")} 秒' if sec["n"] else "") + "。"
                     + (f"終わり方：{escape(ends)}。" if ends else "")
                     + (f"得点：{escape(wins)}（着地点からの目安）。" if wins else "")
                     + (f"ラリーの外の打球 {st['n_shots_outside_rallies']} 本（選手の動きから、ラリーの間に拾って返した・"
                        "となりのコートのシャトルとみなしたもの）は、ラリーに入れていません。"
                        if st["n_shots_outside_rallies"] else "") + '</p></section>')
    consistency = consistency_section(shots, {"h": "h の側", "o": "o の側"})
    if consistency:
        parts.append(consistency)
    if land:
        parts.append('<section><h2>着地点</h2><div class="courts">' + land + '</div>'
                     + '<p class="note">コートを上から見た図（左が h の側、右が o の側）。点は 1 本ずつの着地点'
                       '（打ち返されたショットは、そのまま飛んだら落ちた所）。色が濃い区画ほど多く落ちています。</p>'
                       '</section>')
    parts.append(patterns_section(shots, court, SIDE_NAMES))
    if movement:
        parts.append(movement_section(movement, movement_svg))
    if doubles:
        from smash_speed.doubles import gaps_svg

        parts.append(doubles_section(doubles, gaps_svg(doubles, court)))
    if top_rows:
        parts.append('<section><h2>速いショット</h2>'
                     + _table(["時刻 秒", "種類", "初速 km/h", "ラリー・何本目", "打った側"], top_rows, {0, 2})
                     + '</section>')
    if rally_rows:
        parts.append('<section><h2>ラリーの一覧</h2>'
                     + _table(["#", "始まり 秒", "本数", "長さ 秒", "終わり方", "得点した側"], rally_rows, {0, 1, 2, 3})
                     + '</section>')
    parts.append('<p class="note">smash-speed で作成。数字は動画の解析の結果で、検出の抜け・誤りがあると変わります。</p>')
    return ('<!doctype html><html lang="ja"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{escape(name)} の統計</title><style>{CSS}</style></head>'
            f'<body><main>{"".join(parts)}</main></body></html>')


# =============================================================================
# 基礎打ち（G5。``drill.summarize`` の ``drill_stats.json``）
# =============================================================================
DRILL_SIDE_NAMES = {"near_far": {"h": "手前の人", "o": "奥の人"}, "left_right": {"h": "左の人", "o": "右の人"},
                    "one_near": {"h": "手前の人", "o": "奥の人"}, "one_far": {"h": "手前の人", "o": "奥の人"}}


def _drill_kind_label(kind: str | None) -> str:
    from smash_speed.drill import DRILL_KINDS

    if not kind:
        return "練習の種類：決めていない"
    return f"練習の種類：{DRILL_KINDS.get(kind, kind)}"


def trend_svg(trend: list[dict[str, Any]], key: str, label: str, fmt: str = "{:.2f}") -> str:
    """時間の中の変化の折れ線（1 本。横は分、縦は ``key``）。値のない幅は線を切る。"""
    pts = [(b["t_start"] / 60.0, b[key]) for b in trend]
    vals = [v for _, v in pts if v is not None]
    if len(vals) < 2:
        return ""
    W, H, L, R, T, B = 420, 170, 46, 12, 12, 26   # スマホの幅（約 320 px）でも目盛りの文字が 10 px ほどになる大きさ
    x_max = max(max(x for x, _ in pts), 1e-9)
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.15 or abs(hi) * 0.1 or 1.0
    lo, hi = lo - pad, hi + pad

    def X(x: float) -> float:
        return L + (W - L - R) * x / x_max

    def Y(v: float) -> float:
        return T + (H - T - B) * (hi - v) / (hi - lo)

    lines, cur = [], []
    for x, v in pts:
        if v is None:
            if len(cur) > 1:
                lines.append(cur)
            cur = []
        else:
            cur.append((x, v))
    if len(cur) > 1:
        lines.append(cur)
    paths = "".join('<polyline fill="none" stroke="var(--bar)" stroke-width="2" points="'
                    + " ".join(f"{X(x):.1f},{Y(v):.1f}" for x, v in ln) + '"/>' for ln in lines)
    dots = "".join(f'<circle cx="{X(x):.1f}" cy="{Y(v):.1f}" r="3" fill="var(--bar)"><title>{x:.0f} 分：'
                   f'{escape(fmt.format(v))}</title></circle>' for x, v in pts if v is not None)
    grid = "".join(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--grid)"/>'
                   f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="14" fill="var(--muted)">'
                   f'{escape(fmt.format(v))}</text>' for v in np.linspace(lo + pad, hi - pad, 3))
    xt = "".join(f'<text x="{min(X(m), W - 22):.1f}" y="{H - 8}" text-anchor="middle" font-size="14" fill="var(--muted)">'
                 f'{m:.0f} 分</text>' for m in np.unique(np.round(np.linspace(0, x_max, 5))))
    return (f'<figure style="margin:0 0 10px"><figcaption class="note">{escape(label)}</figcaption>'
            f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{escape(label)}">'
            f'{grid}{paths}{dots}{xt}</svg></figure>')


def drill_section(stats: dict[str, Any]) -> str:
    """「基礎打ち」の節（まとめの数字・テンポ・続いた本数・とぎれ方）と「時間の中の変化」の節。"""
    names = DRILL_SIDE_NAMES.get(stats.get("sides_split") or "", {"h": "h の側", "o": "o の側"})
    t, sh = stats["tempo"], stats["streak_hits"]
    alt = bool(t.get("alternating"))
    active_min = None if stats.get("active_s") is None else stats["active_s"] / 60.0
    share = None if stats.get("active_share") is None else 100 * stats["active_share"]
    tiles = [("打球", f"{stats['n_hits']}", f"1 分あたり {_f(stats.get('hits_per_min'))} 本"),
             ("打ち合っていた時間", f"{_f(active_min, '{:.1f}')} 分", f"全体の {_f(share)}%"),
             ("続いた打ち合い" + ("（目安）" if stats.get("rough_share") else ""), f"{stats['n_streaks']} 回", f"本数のまん中の値 {_f(sh['median'], '{:g}')}・最長 {_f(sh['max'])}"
              + (f"（1 本だけの {stats['n_single']} 回は数えない）" if stats.get("n_single") else "")),
             ("打つ間隔（テンポ）", f"{_f(t['mean_s' if alt else 'median_s'], '{:.2f}')} 秒",
              "短い間と長い間が交互なので平均" if alt else f"平均 {_f(t['mean_s'], '{:.2f}')} 秒")]
    tiles_html = "".join(f'<div class="tile"><div class="k">{escape(k)}</div><div class="v">{escape(v)}</div>'
                         f'<div class="s">{escape(s)}</div></div>' for k, v, s in tiles)
    long_share = sh.get("share_10_plus")
    rows = [["打つ間隔のまん中の値", f"{_f(t['median_s'], '{:.2f}')} 秒"],
            ["打つ間隔のばらつき（真ん中の半分の幅）", f"{_f(t['iqr_s'], '{:.2f}')} 秒"],
            ["打つ間隔のばらつき（平均に対する揺れ）", f"{_f(None if t['cv'] is None else 100 * t['cv'])}%"],
            ["10 本以上続いた打ち合いの割合" + ("（目安）" if stats.get("rough_share") else ""), f"{_f(None if long_share is None else 100 * long_share)}%"]]
    for s in ("h", "o"):
        v = stats["tempo_by_side"][s]
        if v["n"]:
            rows.append([f"{names[s]}が打ってから相手が打つまで（まん中の値）", f"{_f(v['median_s'], '{:.2f}')} 秒（{v['n']} 回）"])
    ends = "、".join(f"{k} {v['n']} 回（{100 * v['share']:.0f}%）" for k, v in stats.get("ends", {}).items())
    words = stats.get("trend_words") or []
    charts = (trend_svg(stats["trend"], "tempo_s", f"2 分ごとの打つ間隔の{'平均' if alt else 'まん中の値'}（秒。上ほどゆっくり）")
              + trend_svg(stats["trend"], "streak_hits_median", "2 分ごとの続いた本数のまん中の値" + ("（目安）" if stats.get("rough_share") else ""), "{:.0f}")
              + trend_svg(stats["trend"], "break_rate", "2 分ごとのとぎれる割合（打球 1 本あたり）"))
    return ('<section><h2>基礎打ち</h2>'
            f'<p class="note">{escape(_drill_kind_label(stats.get("kind")))}</p>'
            f'<div class="tiles">{tiles_html}</div>'
            + (f'<p id="rough">{escape(stats["rough_words"])}</p>' if stats.get("rough_words") else "")
            + '<table class="kv"><tbody>' + "".join(f'<tr><td>{escape(k)}</td><td class="n">{escape(v)}</td></tr>'
                                                for k, v in rows) + "</tbody></table>"
            + (f'<p class="note">とぎれ方（画面の上で分かる所だけ）：{escape(ends)}。</p>' if ends else "")
            + '</section><section><h2>時間の中の変化</h2>'
            + "".join(f"<p>{escape(w)}。</p>" for w in words)
            + (charts or '<p class="note">短い動画なので、変化は出していません。</p>')
            + '<p class="note">言葉は、続いた打ち合いを順に並べて、はじめと終わりの 3 分の 1 ずつを比べたものです。打ち合いごとの揺れで説明できる差は「変わった」と言いません。</p></section>')


def build_drill_report(stats: dict[str, Any], title: str | None = None) -> str:
    """基礎打ちのレポート（1 つのファイルで完結する HTML）。"""
    name = title or (Path(stats["video"]).name if stats.get("video") else "基礎打ちのまとめ")
    meta = f"作成 {datetime.now().strftime('%Y-%m-%d %H:%M')}・動画の長さ {stats['duration_s'] / 60.0:.1f} 分"
    parts = [f'<header><p class="meta">基礎打ちのまとめ</p><h1>{escape(name)}</h1>'
             f'<p class="meta">{escape(meta)}</p></header>',
             drill_section(stats),
             '<p class="note">smash-speed で作成。コート合わせなしで、シャトルの検出・打球音・人の枠から出した目安です。'
             '打球の抜け・見つけすぎがあると、続いた本数とテンポが変わります。</p>']
    return ('<!doctype html><html lang="ja"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{escape(name)} の基礎打ち</title><style>{CSS}</style></head>'
            f'<body><main>{"".join(parts)}</main></body></html>')


def _with_summary_link(html: str, summary: Path) -> str:
    """レポートの見出しの下に、同じフォルダに書いた 1 枚の練習まとめへのリンクを足す。"""
    return html.replace("</header>", f'<p class="meta"><a href="{summary.name}">1 枚の練習まとめ（印刷用）</a></p></header>', 1)


def write_drill_report(out_dir: str | Path, stats: dict[str, Any]) -> Path:
    """基礎打ちの出力先に ``report.html`` を書く。"""
    from smash_speed.drill_sure import mark

    path = Path(out_dir) / REPORT_FILE
    html = build_drill_report(mark(stats, out_dir))
    from smash_speed.practice_summary import DRILL_STATS_FILE, write_summary

    if (Path(out_dir) / DRILL_STATS_FILE).exists():
        html = _with_summary_link(html, write_summary(out_dir, drill=True))
    path.write_text(html, encoding="utf-8")
    return path


def write_report(out_dir: str | Path, court: dict[str, Any] | None = None, shots: list[Shot] | None = None,
                 rallies: list[Rally] | None = None) -> Path:
    """ショットの一覧の出力先に ``report.html`` を書く（ショット・ラリーを省略すると CSV から読む）。"""
    out_dir = Path(out_dir)
    shots = read_shots(out_dir / SHOTS_FILE) if shots is None else shots
    if rallies is None:
        rallies = read_rallies(out_dir / RALLIES_FILE) if (out_dir / RALLIES_FILE).exists() else []
    info_path = out_dir / SHOT_LIST_FILE
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    # 選手の動きは、この解析で選手の位置も出したときだけ（前の解析の movement.json が残っていても使わない）
    movement, svg = load_movement(out_dir), ""
    if movement is not None and (out_dir / MOVEMENT_SVG).exists():
        svg = (out_dir / MOVEMENT_SVG).read_text(encoding="utf-8")
    path = out_dir / REPORT_FILE
    # ダブルスも、この解析で 2 人の側があったときだけ（``shot_list.json`` の ``players.doubles``）
    from smash_speed.doubles import load_doubles

    doubles = load_doubles(out_dir) if (info.get("players") or {}).get("doubles") else None
    html = build_report(shots, rallies, info, court, movement=movement, movement_svg=svg, doubles=doubles)
    from smash_speed.practice_summary import write_summary
    from smash_speed.side_names import rename

    if (out_dir / SHOTS_FILE).exists():
        html = _with_summary_link(html, write_summary(out_dir, court))
    path.write_text(rename(html, info.get("calib")), encoding="utf-8")
    # 図だけを開いたとき・画面に出したときも、同じ呼び名にする
    for p in (out_dir / MOVEMENT_SVG, out_dir / LANDING_FILE):
        if p.exists():
            p.write_text(rename(p.read_text(encoding="utf-8"), info.get("calib")), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    import argparse

    from smash_speed.config import load_config

    ap = argparse.ArgumentParser(description="ショットの一覧の結果を、1 枚のレポート（HTML）にまとめる")
    ap.add_argument("out_dir", type=Path, help="ショットの一覧の出力先（shots.csv がある所）")
    ap.add_argument("--config", type=Path, default=None)
    a = ap.parse_args(argv)
    path = write_report(a.out_dir, load_config(a.config)["court"])
    print(f"{path} に書き出しました（PDF はブラウザの印刷から保存できます）")


if __name__ == "__main__":
    import sys

    if (sys.stdout.encoding or "").lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    main()
