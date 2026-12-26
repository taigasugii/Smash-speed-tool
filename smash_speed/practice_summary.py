"""1 枚の練習まとめ：1 本の動画の数字と、数字の裏付けがある「次に取り組むこと」を A4 の 1 ページにまとめる。

ショットの一覧の出力先（``shots.csv``・``rallies.csv`` など）には ``summary.html``、基礎打ちの出力先（``drill_stats.json``）には
``drill_summary.html`` を、レポートを書くときにいっしょに書く。同じ動画の両方があれば、1 枚にまとめることもできる::

    python -m smash_speed.practice_summary <ショットの一覧の出力先> <基礎打ちの出力先> --out まとめ.html

「次に取り組むこと」は、決めた条件を数字が満たしたときだけ、その数字といっしょに出す（``shot_points``・``drill_points``）。

- 起きたことの割合（失点のうちネットとアウト、奥まで届かなかったクリアなど）：10 本以上あって、半分を超えたとき
- 始めと終わりの変化は ``session_change`` の比べ、配球の偏りは ``shot_patterns`` の言葉。どちらも、たまたまでは
  起きにくいほどはっきりしたものだけ

条件を満たすものがなければ「見つからなかった」と書く。うまい人の値と比べた良し悪しは、比べる元のデータがないので言わない。
"""

from __future__ import annotations

import json
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import numpy as np

from smash_speed.rally_stats import MAX_RUN_MPS
from smash_speed.session_change import SPEED_TYPES, _usable, shot_consistency
from smash_speed.drill_sure import mark
from smash_speed.session_compare import compare_with_previous
from smash_speed.shot_patterns import shot_patterns
from smash_speed.shots import RALLIES_FILE, SHOT_TYPE_LABELS, SHOT_TYPES, SHOTS_FILE, Rally, Shot, read_rallies, read_shots
from smash_speed.speed_range import range_text

SUMMARY_FILE = "summary.html"
DRILL_SUMMARY_FILE = "drill_summary.html"
DRILL_STATS_FILE = "drill_stats.json"   # drill.STATS_FILE と同じ（読み込みの循環を避けて、ここにも書く）
SIDES = {"h": "h の側", "o": "o の側"}
MIN_SHARE_N = 10          # 割合の条件を見る、いちばん少ない数
MAX_POINTS = 3            # 取り組むことの数（打った側が 2 つとも出るときは、側ごとに 2 つまで）
PRACTICE_DEPTH = {"clear": ("deep",), "drive": (), "push_receive": (), "smash": (), "smash_receive": ()}   # 練習の種類ごとに見る深さ
HALF_COURT_SHARE = 0.85   # 着地点がこの割合より片側の半分に集まれば、半面の練習とみなす


def _mostly(k: int, n: int) -> bool:
    """この動画で起きたことの半分を超えるか（``MIN_SHARE_N`` 以上あるときだけ）。"""
    return n >= MIN_SHARE_N and 2 * k > n


def _of(k: int, n: int, unit: str = "本") -> str:
    return f"{n} {unit}のうち {k} {unit}・{100 * k / n:.0f}%"


# =============================================================================
# 次に取り組むこと
# =============================================================================
def _lost(rallies: list[Rally], side: str) -> dict[str, int]:
    """``side`` が失点したラリーの終わり方ごとの数（終わり方と得点した側の分かるものだけ）。"""
    out = {"in": 0, "net": 0, "out": 0}
    for r in rallies:
        if r.winner_side and r.winner_side != side and r.end_reason in out:
            out[r.end_reason] += 1
    return out


def half_court(shots: list[Shot]) -> bool:
    """着地点がコートの縦半分の片側に集まっているか（半面で打つ練習。配球の偏りは練習の決まりなので、癖とは言えない）。"""
    y = np.array([s.land_y_m for s in shots if s.land_y_m is not None], float)
    return len(y) >= MIN_SHARE_N and max(np.mean(y > 0), np.mean(y < 0)) > HALF_COURT_SHARE


def _point(head: str, text: str, watch: str, side: str = "", kind: str = "") -> dict[str, str]:
    return {"side": side, "kind": kind, "head": head, "text": text, "watch": watch}


def shot_points(shots: list[Shot], rallies: list[Rally], court: dict[str, Any] | None = None, practice: bool = False,
                kind: str | None = None) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """ショットの一覧から、取り組むことと、よくなったこと。``practice`` は基礎打ちの動画（決まった打ち合いなので、失点・配球・
    つながりは見ない）。``kind``（``drill.DRILL_KINDS``）が分かれば、その練習のねらいでないショットの深さも見ない。"""
    third = float((court or {}).get("half_length_m", 6.70)) / 3
    points: list[dict[str, str]] = []
    better: list[dict[str, str]] = []
    fixed = practice or half_court(shots)
    changes = shot_consistency(shots)
    patterns = {} if fixed else shot_patterns(shots, court)["sides"]
    for side in ("h", "o"):
        lost = _lost(rallies, side)
        n, own = sum(lost.values()), lost["net"] + lost["out"]
        if not fixed and _mostly(own, n):
            points.append(_point("ネットとアウトを減らす",
                                 f"失点 {n} 回のうち {own} 回（{100 * own / n:.0f}%）が、自分のショットのネット（{lost['net']} 回）か"
                                 f"アウト（{lost['out']} 回）でした", "失点のうち、ネットとアウトの割合", side, "errors"))
        mine = [s for s in shots if s.side == side and s.land_x_m is not None
                and s.land_x_m * (1 if side == "h" else -1) > 0]   # 相手のコートに届いたもの
        for depth, kinds, name, bad, head, what, watch in (
                ("deep", ("clear", "lob"), "クリアとロブ", lambda d: d < 2 * third, "クリアとロブを奥まで飛ばす",
                 "相手のコートの奥の 3 分の 1 に届いていません", "奥の 3 分の 1 まで届いた割合"),
                ("short", ("drop",), "ドロップ", lambda d: d > third, "ドロップをネットの近くに落とす",
                 "相手のコートの前の 3 分の 1 より奥に落ちています", "前の 3 分の 1 に落ちた割合")):
            if depth not in PRACTICE_DEPTH.get(kind or "", (depth,)):
                continue
            d = [abs(s.land_x_m) for s in mine if s.shot_type in kinds]
            k = sum(bad(v) for v in d)
            if _mostly(k, len(d)):
                points.append(_point(head, f"{name} {_of(k, len(d))}が、{what}（打ち返されたものは、そのまま飛んだら落ちた所）",
                                     watch, side, depth))
        for r in (r for r in changes if r["side"] == side):
            c = r["speed_change"]
            if c and c["changed"]:
                t = (f"{r['label']}の初速が、始めの {c['first']:.0f} km/h から終わりの {c['last']:.0f} km/h へ"
                     f"{'上がり' if c['diff'] > 0 else '下がり'}ました（{r['n']} 本。差の幅 {c['lo']:+.0f}〜{c['hi']:+.0f} km/h）")
                (better if c["diff"] > 0 else points).append(
                    _point(f"{r['label']}の速さを終わりまで保つ" if c["diff"] < 0 else f"{r['label']}が速くなった", t,
                           f"{r['label']}の始めと終わりの初速", side, "change"))
        for w in (patterns.get(side) or {}).get("words", []):
            if w["kind"] == "answer":   # 返球の癖は、打たれたショットで決まる分が大きい（ドライブにはドライブなど）ので課題とは言わない
                continue
            head, watch = {"placement": ("打つ方向を散らす", "落とした所の左・中央・右の割合"),
                           "contact": ("打たされやすい所に早く入る", "打たされた所の左・中央・右の割合")}[w["kind"]]
            points.append(_point(head, w["text"], watch, side, w["kind"]))
    return points, better


def drill_points(stats: dict[str, Any]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """基礎打ちのまとめ（``drill_stats.json``）から、取り組むことと、よくなったこと。"""
    points: list[dict[str, str]] = []
    better: list[dict[str, str]] = []
    change = stats.get("change") or {}
    c = change.get("streak_hits")
    if c and c["changed"]:
        up = c["diff"] > 0
        (better if up else points).append(
            _point("長く続くようになった" if up else "終わりまで長く続ける",
                   f"1 回に続いた本数が、始めのおよそ {c['first']:.0f} 本から終わりのおよそ {c['last']:.0f} 本へ"
                   f"{'増え' if up else '減り'}ました", "始めと終わりの続いた本数", kind="change"))
    n, share = stats.get("n_streaks") or 0, (stats.get("streak_hits") or {}).get("share_10_plus")
    if share is not None and not stats.get("rough_share") and _mostly(n - round(share * n), n):
        k = round(share * n)
        points.append(_point("10 本続ける", f"続いた打ち合い {n} 回のうち、10 本以上続いたのは {k} 回（{100 * k / n:.0f}%）でした",
                             "10 本以上続いた割合", kind="streak"))
    c = change.get("tempo")
    if c and c["changed"]:
        up = c["diff"] > 0
        # 速い・遅いのどちらがよいかは練習のねらいによるので、遅くなったときだけ「保つ」と書き、速くなったことはそのまま知らせる
        (points if up else better).append(
            _point("終わりまでテンポを保つ" if up else "テンポが上がった",
                   f"打つ間隔が、始めの {c['first']:.2f} 秒から終わりの {c['last']:.2f} 秒へ{'長く' if up else '短く'}なりました",
                   "始めと終わりの打つ間隔", kind="tempo"))
    return points, better


def choose_points(points: list[dict[str, str]]) -> list[dict[str, str]]:
    """出す分を選ぶ。打った側が 2 つとも出るときは側ごとに 2 つまで、ほかは ``MAX_POINTS`` まで。同じ種類は 1 つの側に 1 つ。"""
    order = ("errors", "deep", "short", "streak", "change", "tempo", "contact", "placement")
    points = sorted(points, key=lambda p: order.index(p["kind"]))
    sides = {p["side"] for p in points if p["side"]}
    limit = 2 if len(sides) > 1 else MAX_POINTS
    out: list[dict[str, str]] = []
    for p in points:
        same = [q for q in out if q["side"] == p["side"]]
        if len(same) < limit and not any(q["kind"] == p["kind"] for q in same):
            out.append(p)
    return sorted(out, key=lambda p: p["side"])


# =============================================================================
# 1 枚のページ
# =============================================================================
EXTRA_CSS = """
main { max-width: 820px; }
.tiles { grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); }
ol.points { margin: 0; padding-left: 1.3em; }
ol.points li { margin: 0 0 0.6rem; }
ol.points b { display: block; }
ol.points .watch { display: block; color: var(--ink2); font-size: 0.85rem; }
.two { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 0 14px; align-items: start; }
.who { color: var(--ink2); font-weight: 600; font-size: 0.85rem; margin: 0.4rem 0 0.2rem; }
@page { size: A4; margin: 10mm; }
@media print {
  :root, :root[data-theme="dark"] { color-scheme: light; --page: #fff; --surface: #fff; --ink: #000; --ink2: #444;
    --grid: #ddd; --axis: #bbb; --bar: #2a78d6; --border: #bbb; }
  html { font-size: 12px; }
  main { max-width: none; padding: 0 2px; }
  section, .tiles { margin: 7px 0; }
  section { padding: 8px 10px; }
  .tiles { grid-template-columns: repeat(4, 1fr); }
  .two { grid-template-columns: 1fr 1fr; }
  th, td { padding: 2px 6px; }
  ol.points li { margin-bottom: 0.35rem; }
}
"""


def _tile(k: str, v: str, s: str = "") -> str:
    return (f'<div class="tile"><div class="k">{escape(k)}</div><div class="v">{escape(v)}</div>'
            f'<div class="s">{escape(s)}</div></div>')


def _points_html(points: list[dict[str, str]], better: list[dict[str, str]], now: list[str]) -> str:
    parts = ['<section><h2>次に取り組むこと</h2>']
    if not points:
        parts.append('<p>この動画の数字からは、はっきり言える課題は見つかりませんでした。本数が増えると、出ることがあります。</p>')
        if now:
            parts.append(f'<p>次の練習と比べる数字：{escape("、".join(now))}。</p>')
    for side in sorted({p["side"] for p in points}):
        if side:
            parts.append(f'<p class="who">{escape(SIDES.get(side, side))}</p>')
        parts.append('<ol class="points">' + "".join(
            f'<li><b>{escape(p["head"])}</b>{escape(p["text"])}。<span class="watch">次に見る数字：{escape(p["watch"])}</span></li>'
            for p in points if p["side"] == side) + "</ol>")
    if better:
        parts.append('<p class="who">始めより終わりでよくなったこと</p><ul>' + "".join(
            f'<li>{escape((SIDES[p["side"]] + "：") if p["side"] else "")}{escape(p["text"])}。</li>' for p in better[:2]) + "</ul>")
    return "".join(parts) + "</section>"


def _types_html(shots: list[Shot]) -> str:
    from smash_speed.rally_report import _table

    rows = []
    for k in SHOT_TYPES:
        by = {s: [x for x in shots if x.shot_type == k and x.side == s] for s in ("h", "o")}
        if k == "unknown" or not any(by.values()):
            continue
        row = [SHOT_TYPE_LABELS[k]]
        for s in ("h", "o"):
            v = [x.speed_kmh for x in by[s] if _usable(x)]
            row += [str(len(by[s])), f"{np.median(v):.0f}" if len(v) >= 3 else "—"]
        rows.append((sum(map(len, by.values())), row))
    if not rows:
        return ""
    rows.sort(key=lambda r: -r[0])
    return ('<section><h2>打ったショット</h2>'
            + _table(["種類", "h 本数", "h 初速", "o 本数", "o 初速"], [r for _, r in rows], {1, 2, 3, 4})
            + '<p class="note">初速はまん中の値 km/h（3 本から）。</p></section>')


def _movement_html(movement: dict[str, Any] | None) -> str:
    from smash_speed.rally_report import _f, _table

    players = list((movement or {}).get("players", {}).values())
    good = [p for p in players if (p.get("max_speed_mps") or 0) <= MAX_RUN_MPS]
    rows = [[f"{SIDES.get(p['side'], p['side'])}" + (f"・{p['player'] + 1} 人目" if p.get("player") else ""),
             _f(p.get("distance_m")), _f(p.get("distance_per_min_m")), _f(p.get("rally_mean_distance_m"), "{:.1f}"),
             _f(p.get("max_speed_mps"), "{:.1f}")] for p in good]
    if not players:
        return ""
    return ('<section><h2>動き</h2>'
            + (_table(["選手", "全部 m", "1 分 m", "1 ラリー m", "最高 m/s"], rows, {1, 2, 3, 4}) if rows else "")
            + ('<p class="note">位置の取り違えが混ざっているとみられる人（最高の速さがありえない値）は出していません。</p>'
               if len(good) < len(players) else "") + '</section>')


def build_summary(name: str, shots: list[Shot] | None = None, rallies: list[Rally] | None = None,
                  info: dict[str, Any] | None = None, movement: dict[str, Any] | None = None,
                  drill: dict[str, Any] | None = None, court: dict[str, Any] | None = None,
                  previous: dict[str, Any] | None = None) -> str:
    """1 枚のまとめの HTML（1 つのファイルで完結する）。"""
    from smash_speed.rally_report import CSS, _drill_kind_label, _f, _recorded_at, _span, trend_svg
    from smash_speed.rally_stats import rally_stats

    shots, rallies, info = shots or [], rallies or [], info or {}
    tiles, body, notes, now = [], [], [], []
    points: list[dict[str, str]] = []
    better: list[dict[str, str]] = []
    kind = (drill or {}).get("kind") or info.get("drill_kind")
    if drill:
        t, sh = drill["tempo"], drill["streak_hits"]
        alt, rough = bool(t.get("alternating")), "（目安）" if drill.get("rough_share") else ""
        tiles += [_tile("打球", f"{drill['n_hits']} 本", f"打ち合っていた時間 {_f(drill.get('active_s') and drill['active_s'] / 60, '{:.1f}')} 分"),
                  _tile("続いた打ち合い" + rough, f"{drill['n_streaks']} 回", f"ふつう {_f(sh['median'], '{:g}')} 本・最長 {_f(sh['max'])} 本"),
                  _tile("打つ間隔", f"{_f(t['mean_s' if alt else 'median_s'], '{:.2f}')} 秒", "平均" if alt else "まん中の値")]
        if sh.get("median") is not None and drill["n_streaks"] >= MIN_SHARE_N:
            now.append(f"続いた本数のまん中の値 {sh['median']:g} 本{rough}" + (
                "" if sh.get("share_10_plus") is None else f"（10 本以上続いたのは {100 * sh['share_10_plus']:.0f}%）"))
        p, b = drill_points(drill)
        points, better = points + p, better + b
    if shots:
        st = rally_stats(shots, rallies, court)
        fast = [s for s in shots if s.shot_type in SPEED_TYPES and _usable(s)]
        top = max(fast, key=lambda s: s.speed_kmh, default=None)
        rs = st["rally_shots"]
        if drill:       # 打球の本数は基礎打ちの方で出ている。別の見つけ方で数えた本数を並べると、どちらが本当か分からない
            tiles.append(_tile("初速が出たショット", f"{st['n_shots_with_speed']} 本", "ショットの一覧から"))
        else:
            tiles.append(_tile("ショット", f"{len(shots)} 本", f"初速が出たもの {st['n_shots_with_speed']} 本"))
        if not drill and rs["n"]:
            tiles.append(_tile("ラリー", f"{st['n_rallies']} 回", f"平均 {_f(rs['mean'], '{:.1f}')} 本・最長 {_f(rs['max'])} 本"))
        smash = [s.speed_kmh for s in fast if s.shot_type == "smash"]
        if len(smash) >= MIN_SHARE_N:
            now.append(f"スマッシュの初速のまん中の値 {np.median(smash):.0f} km/h")
            tiles.append(_tile("スマッシュの初速", f"{np.median(smash):.0f} km/h",
                               f"まん中の値。速い方の 1 割 {np.percentile(smash, 90):.0f}・最高 {max(smash):.0f}"))
        elif top:
            tiles.append(_tile("いちばん速い初速", f"{top.speed_kmh:.0f} km/h", f"{SHOT_TYPE_LABELS[top.shot_type]}・{top.t_hit_s:.0f} 秒{range_text(top)}"))
        p, b = shot_points(shots, rallies, court, practice=bool(drill or kind), kind=kind)
        points, better = points + p, better + b
        body += [_types_html(shots), _movement_html(movement)]
        if not drill and not kind and half_court(shots):
            notes.append("着地点が片側の半分に集まっているので、半面の練習とみなし、失点と配球の偏りは見ていません")
        if info.get("calib_note"):
            notes.append(str(info["calib_note"]))
    if previous:
        body.append(f'<section><h2>前回の同じ練習（{escape(previous["date"])}）とくらべて</h2><ul>'
                    + "".join(f"<li>{escape(w)}。</li>" for w in previous["words"])
                    + '</ul><p class="note">この 2 回の差です。その日の調子や相手の違いも入ります。</p></section>')
    if drill and len(drill.get("trend") or []) >= 2:
        body.append('<section><h2>時間の中の変化</h2>' + trend_svg(drill["trend"], "streak_hits_median", "2 分ごとの続いた本数" + ("（目安）" if drill.get("rough_share") else ""), "{:.0f}")
                    + "</section>")
    if (drill or {}).get("rough_words"):
        notes.append(drill["rough_words"])
    notes += [str(w) for w in info.get("video_warnings") or []]
    meta = [x for x in (_drill_kind_label(kind) if kind else "", _recorded_at(info) and f"撮影 {_recorded_at(info)}",
                        f"解析した区間 {_span(info)}" if shots else "", f"作成 {datetime.now():%Y-%m-%d}") if x]
    foot = ("数字は動画の解析の結果で、検出の抜けや誤りがあると変わります。「次に取り組むこと」は、この動画の数字が条件を満たしたものだけで、"
            "ほかの人の値と比べた良し悪しではありません。" + "".join(f"{n.rstrip('。')}。" for n in notes))
    return ('<!doctype html><html lang="ja"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{escape(name)} の練習まとめ</title><style>{CSS}{EXTRA_CSS}</style></head><body><main>'
            f'<header><p class="meta">練習まとめ</p><h1>{escape(name)}</h1><p class="meta">{escape("・".join(meta))}</p></header>'
            f'<div class="tiles">{"".join(tiles)}</div>{_points_html(choose_points(points), better, now)}'
            f'<div class="two">{"".join(body)}</div><p class="note">{escape(foot)}</p></main></body></html>')


def summary_for(dirs: list[Path], court: dict[str, Any] | None = None) -> str:
    """出力先（ショットの一覧・基礎打ち。どちらか 1 つでも、同じ動画の両方でもよい）からまとめを作る。"""
    from smash_speed.drill import load_drill_kind
    from smash_speed.errors import AnalysisError
    from smash_speed.movement import load_movement
    from smash_speed.rally_report import SHOT_LIST_FILE
    from smash_speed.side_names import rename

    kw: dict[str, Any] = {}
    videos = set()
    for d in map(Path, dirs):
        found = False
        if (d / SHOTS_FILE).exists():
            found = True
            info = json.loads((d / SHOT_LIST_FILE).read_text(encoding="utf-8")) if (d / SHOT_LIST_FILE).exists() else {}
            kw.update(shots=read_shots(d / SHOTS_FILE), info=info, movement=load_movement(d),
                      rallies=read_rallies(d / RALLIES_FILE) if (d / RALLIES_FILE).exists() else [])
            videos.add(Path(info["video"]).name if info.get("video") else "")
        if (d / DRILL_STATS_FILE).exists():
            found = True
            kw["drill"] = mark(json.loads((d / DRILL_STATS_FILE).read_text(encoding="utf-8")), d)
            kw["previous"] = compare_with_previous(d)
            videos.add(Path(kw["drill"]["video"]).name if kw["drill"].get("video") else "")
        if not found:
            raise AnalysisError(f"{d} に、ショットの一覧（{SHOTS_FILE}）も基礎打ちのまとめ（{DRILL_STATS_FILE}）もありません")
    videos.discard("")
    if len(videos) > 1:
        raise AnalysisError("違う動画の結果は 1 枚にまとめられません：" + "・".join(sorted(videos)))
    name = next(iter(videos), "練習")
    if kw.get("info") is not None:
        kw["info"] = {**kw["info"], "drill_kind": load_drill_kind(Path(name).stem)}
    return rename(build_summary(name, court=court, **kw), (kw.get("info") or {}).get("calib"))


def write_summary(out_dir: str | Path, court: dict[str, Any] | None = None, drill: bool = False) -> Path:
    """出力先に 1 枚のまとめを書く（``drill`` なら ``drill_summary.html``）。"""
    path = Path(out_dir) / (DRILL_SUMMARY_FILE if drill else SUMMARY_FILE)
    path.write_text(summary_for([Path(out_dir)], court), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    import argparse

    from smash_speed.config import load_config

    ap = argparse.ArgumentParser(description="1 枚の練習まとめ（印刷・スマホ用の HTML）を書く")
    ap.add_argument("dirs", nargs="+", type=Path, help="ショットの一覧・基礎打ちの出力先（同じ動画なら両方を並べてよい）")
    ap.add_argument("--out", type=Path, help=f"書き出す先（既定は最初の出力先の {SUMMARY_FILE}）")
    ap.add_argument("--config", type=Path, default=None)
    a = ap.parse_args(argv)
    path = a.out or a.dirs[0] / SUMMARY_FILE
    path.write_text(summary_for(a.dirs, load_config(a.config)["court"]), encoding="utf-8")
    print(f"{path} に書き出しました")


if __name__ == "__main__":
    import sys

    if (sys.stdout.encoding or "").lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    main()
