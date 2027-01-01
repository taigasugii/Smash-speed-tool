"""セッション（動画）をまたいだ記録（ROADMAP C4）：日付ごとの最高・平均速度の推移と、ショットの種類の割合の変化。

出力の場所の下にある、ショットの一覧の出力先（``shot_list.json`` と ``shots.csv`` がある所）をすべて集め、
撮った日（``shot_list.json`` の ``recorded_at``。なければ動画のファイルの更新日時、それもなければ
``shot_list.json`` の更新日時）ごとにまとめる。同じ日の動画は 1 つにまとめる。スマッシュの一括解析の出力先
（スマッシュだけの ``shots.csv``）は、種類の割合が偏るので入れない。

- ``history.csv``：1 行 1 日（日付・動画の数・ショットとラリーの数・スマッシュの本数と平均・最高の初速・
  全体の最高の初速とその種類・ラリーの平均の長さ・種類ごとの割合）
- ``history.html``：スマッシュの初速の推移（最高・平均の折れ線）、種類の割合の変化（日ごとの積み上げの棒）、表

基礎打ちの解析の出力先（``drill_stats.json`` がある所。ROADMAP v2 の G7）も集め、練習の種類ごとに
テンポ（打つ間隔）・続いた本数・ばらつきの推移と、月ごとのまとめ（練習の回数・時間・種類ごとの数字・前の月との差）を
同じページに足す。表は ``drill_history.csv``（1 行 1 回の練習）と ``drill_monthly.csv``（1 行 1 か月 × 種類。``all`` は全部）。

壊れた・途中で止まった・中身の足りない出力は飛ばし、同じ動画の重なる区間を何度も解析した記録は、いちばん新しい解析だけを数える
（ROADMAP M2）。飛ばした所と理由は、ページの下の「入れなかった記録」に出す。

``python -m smash_speed.history <出力の場所>`` で書き出す（出力の場所の直下に書く）。
"""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import numpy as np

from smash_speed.drill_sure import SHOOT_TIP, rough_share
from smash_speed.rally_report import PHONE_CSS, _label
from smash_speed.shots import RALLIES_FILE, SHOT_TYPE_LABELS, SHOTS_FILE, Rally, Shot, read_rallies, read_shots
from smash_speed.speed_range import is_reliable

HISTORY_CSV = "history.csv"
HISTORY_HTML = "history.html"
SHOT_LIST_FILE = "shot_list.json"   # shot_list.SHOT_LIST_FILE と同じ
DETECTIONS_FILE = "detections.csv"  # shot_list.DETECTIONS_FILE と同じ
SPEED_TYPE = "smash"                # 推移を出す種類
# 割合の棒の種類の順（色は ``TYPE_COLORS`` の順に決まっていて、日によって変わらない）
SHARE_TYPES = ("smash", "clear", "drop", "drive", "lob", "net", "push", "serve")


@dataclass
class Session:
    """ショットの一覧の出力先 1 つ（動画 1 本、またはその区間）。"""

    path: Path
    date: str                            # 撮った日 YYYY-MM-DD
    date_source: str                     # recorded_at | video_mtime | file_mtime
    video: str
    shots: list[Shot] = field(default_factory=list)
    rallies: list[Rally] = field(default_factory=list)
    video_key: str = ""                  # 同じ動画を見分ける鍵（``_video_key``）
    span: tuple[float, float] = (0.0, float("inf"))   # 解析した区間 [秒]
    analyzed: float = 0.0                # 解析した時刻（記録のファイルの更新日時。新しい方を残す）


@dataclass
class Skipped:
    """推移に入れなかった出力先と、その理由（画面に出す文）。"""

    where: str                           # 出力の場所からの相対のフォルダ
    reason: str


# 撮った日時がこれより前なら、カメラの時計が合っていない・書き出し直した動画の仮の値（1904・1970 年など）とみて使わない
MIN_RECORDED_YEAR = 2000


def _recorded(info: dict[str, Any]) -> datetime | None:
    """``recorded_at`` の日時（この PC の時刻帯）。ない・読めない・ありえない日時なら None。"""
    v = info.get("recorded_at")
    if not v:
        return None
    try:
        t = datetime.fromisoformat(str(v).replace("Z", "+00:00")).astimezone()
    except (ValueError, OverflowError, OSError):
        return None
    return t if t.year >= MIN_RECORDED_YEAR else None


def _date_of(info: dict[str, Any], info_path: Path) -> tuple[str, str]:
    t = _recorded(info)
    if t is not None:
        return t.strftime("%Y-%m-%d"), "recorded_at"
    video = Path(_video_of(info) or "")
    if _video_of(info) and video.exists():
        return datetime.fromtimestamp(video.stat().st_mtime).strftime("%Y-%m-%d"), "video_mtime"
    return datetime.fromtimestamp(info_path.stat().st_mtime).strftime("%Y-%m-%d"), "file_mtime"


def _video_of(info: dict[str, Any]) -> str:
    v = info.get("video")
    return str(v) if v else ""


def _num(v: Any) -> float | None:
    """数として読める値（有限）だけを float に。前の版・手で直した出力の文字列・空・NaN は None。"""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):     # 整数はそのまま（CSV に 8.0 と書かない）
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _video_key(info: dict[str, Any], d: Path) -> str:
    """同じ動画を見分ける鍵。撮った日時があれば、名前（コピーで付く「 (1)」を除く）と撮った日時（動画を動かしても同じ）。
    なければ動画のフルパス、それもなければ出力先のフォルダ。"""
    video = _video_of(info)
    if not video:
        return "dir:" + os.path.normcase(str(d.resolve()))
    t = _recorded(info)
    if t is not None:
        stem = re.sub(r" \(\d+\)$", "", re.split(r"[\\/]", video)[-1].rsplit(".", 1)[0])
        return f"rec:{stem.lower()}|{t.isoformat()}"
    return "path:" + os.path.normcase(os.path.normpath(video))


def _rel(p: Path, root: Path) -> str:
    try:
        return p.relative_to(root).as_posix() or "."
    except ValueError:
        return str(p)


def _overlaps(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return max(a[0], b[0]) < min(a[1], b[1])


def drop_duplicates(sessions: list[Any], root: Path, skipped: list[Skipped] | None = None) -> list[Any]:
    """同じ動画（``video_key``）の重なる区間を解析した記録が何か所にもあれば、いちばん新しい解析だけを残す
    （解析し直した・出力をコピーした・試しに解析した記録を二重に数えない）。重ならない区間は別々に数える。"""
    groups: dict[str, list[Any]] = {}
    for s in sessions:
        groups.setdefault(s.video_key, []).append(s)
    keep = []
    for g in groups.values():
        kept: list[Any] = []
        for s in sorted(g, key=lambda s: (s.analyzed, str(s.path)), reverse=True):
            newer = next((k for k in kept if _overlaps(k.span, s.span)), None)
            if newer is None:
                kept.append(s)
            elif skipped is not None:
                skipped.append(Skipped(_rel(s.path, root), f"同じ動画（{s.video}）を新しく解析した記録"
                                       f"（{_rel(newer.path, root)}）があるので、数えていません"))
        keep += kept
    return keep


def find_sessions(root: str | Path, skipped: list[Skipped] | None = None) -> list[Session]:
    """``root`` の下のショットの一覧の出力先を、日付の順に読む。

    壊れた・途中で止まった出力は飛ばし、同じ動画の古い解析は数えない（``drop_duplicates``）。飛ばした所と理由は ``skipped`` に足す。
    """
    root = Path(root)
    skipped = [] if skipped is None else skipped
    out = []
    for info_path in sorted(root.rglob(SHOT_LIST_FILE)):
        d = info_path.parent
        where = _rel(d, root)
        if not (d / SHOTS_FILE).exists():
            skipped.append(Skipped(where, f"ショットの一覧（{SHOTS_FILE}）がありません"))
            continue
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            skipped.append(Skipped(where, f"記録のファイル（{SHOT_LIST_FILE}）が壊れていて読めません。解析し直すと入ります"))
            continue
        if not isinstance(info, dict):
            skipped.append(Skipped(where, f"記録のファイル（{SHOT_LIST_FILE}）の中身の形が違います"))
            continue
        try:
            shots = read_shots(d / SHOTS_FILE)
            rallies = read_rallies(d / RALLIES_FILE) if (d / RALLIES_FILE).exists() else []
        except (OSError, ValueError, TypeError, KeyError, csv.Error):
            skipped.append(Skipped(where, f"ショットの一覧（{SHOTS_FILE}・{RALLIES_FILE}）が壊れていて読めません。"
                                          "解析し直すと入ります"))
            continue
        date, src = _date_of(info, info_path)
        start, end = _num(info.get("start_s")), _num(info.get("end_s"))
        out.append(Session(d, date, src, Path(_video_of(info) or d.name).name, shots, rallies,
                           _video_key(info, d), (start or 0.0, end if end is not None else float("inf")),
                           info_path.stat().st_mtime))
    # ショットの一覧は detections.csv・shots.csv・rallies.csv の後に shot_list.json を書くので、それがなければ途中で止まった解析
    # （スマッシュの一括解析は rallies.csv を、合成のラリーの正解は detections.csv を書かないので、ここに入らない）
    for shots_path in sorted(root.rglob(SHOTS_FILE)):
        d = shots_path.parent
        if (d / RALLIES_FILE).exists() and (d / DETECTIONS_FILE).exists() and not (d / SHOT_LIST_FILE).exists():
            skipped.append(Skipped(_rel(d, root), f"解析が途中で止まったようです（{SHOT_LIST_FILE} がありません）。"
                                                  "解析し直すと入ります"))
    out = drop_duplicates(out, root, skipped)
    return sorted(out, key=lambda s: (s.date, s.video))


def _round(v: float | None, n: int = 1) -> float | None:
    return None if v is None else round(float(v), n)


def day_row(date: str, sessions: list[Session]) -> dict[str, Any]:
    """1 日分（同じ日の動画をまとめたもの）の数字。"""
    shots = [s for x in sessions for s in x.shots]
    rallies = [r for x in sessions for r in x.rallies]
    # 速さが空・NaN（手で直した一覧など）のショットは速さの数字に入れない
    smash = [s for s in shots if s.shot_type == SPEED_TYPE and _num(s.speed_kmh) is not None]
    sp = [s.speed_kmh for s in smash if is_reliable(s)]        # 平均・最高に、確かさの低い初速は入れない（それしかない日は空）
    with_speed = [s for s in shots if _num(s.speed_kmh) is not None and is_reliable(s)]
    fastest = max(with_speed, key=lambda s: s.speed_kmh, default=None)
    known = [s for s in shots if s.shot_type != "unknown"]
    row: dict[str, Any] = {
        "date": date, "n_videos": len(sessions), "videos": " ".join(x.video for x in sessions),
        "n_shots": len(shots), "n_rallies": len(rallies),
        f"{SPEED_TYPE}_n": len(smash), f"{SPEED_TYPE}_mean_kmh": _round(np.mean(sp) if sp else None, 2),
        f"{SPEED_TYPE}_max_kmh": _round(max(sp) if sp else None, 2),
        "max_kmh": _round(fastest.speed_kmh if fastest else None, 2), "max_type": fastest.shot_type if fastest else "",
        "rally_mean_shots": _round(np.mean(rn) if (rn := [r.n_shots for r in rallies if _num(r.n_shots) is not None])
                                   else None, 2),
    }
    for k in SHARE_TYPES:
        row[f"share_{k}"] = _round(sum(s.shot_type == k for s in known) / len(known), 4) if known else None
    return row


def history_rows(sessions: list[Session]) -> list[dict[str, Any]]:
    by_date: dict[str, list[Session]] = {}
    for s in sessions:
        by_date.setdefault(s.date, []).append(s)
    return [day_row(d, by_date[d]) for d in sorted(by_date)]


def write_history_csv(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    path = Path(path)
    cols = list(rows[0]) if rows else ["date"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            # 速さは 0.1 の位まで（中では、画面の整数がずれないように 0.01 の位まで持っている）
            w.writerow(["" if r[c] is None else round(r[c], 1) if c.endswith("_kmh") else r[c] for c in cols])
    return path


# =============================================================================
# 基礎打ちの記録（練習の種類ごと・月ごと。ROADMAP v2 の G7）
# =============================================================================
DRILL_HISTORY_CSV = "drill_history.csv"
DRILL_MONTHLY_CSV = "drill_monthly.csv"
DRILL_STATS_FILE = "drill_stats.json"     # drill.STATS_FILE と同じ
DRILL_INFO_FILE = "drill_detect.json"     # drill.DETECT_INFO_FILE と同じ


@dataclass
class DrillSession:
    """基礎打ちの解析の出力先 1 つ（練習の動画 1 本）。"""

    path: Path
    date: str                            # 撮った日 YYYY-MM-DD
    date_source: str
    video: str
    kind: str                            # 練習の種類（決めていなければ ""）
    stats: dict[str, Any] = field(default_factory=dict)
    video_key: str = ""
    span: tuple[float, float] = (0.0, float("inf"))
    analyzed: float = 0.0
    hits_version: int = 1                # 打球の見つけ方の版（``drill.HITS_VERSION``。書いていない前の出力は 1）
    rough: bool = False                  # 打つ所が写っていない打球が多く、続いた本数は目安（``drill_sure``）
    detector: str = ""                   # シャトルの見つけ方（"tracknet" 練習させたモデル・"baseline" ふつう。書いていなければ ""）


def _read_json(path: Path) -> Any:
    """読めなければ ValueError（OSError・文字化けも含める）。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(str(e)) from e


def find_drill_sessions(root: str | Path, skipped: list[Skipped] | None = None) -> list[DrillSession]:
    """``root`` の下の基礎打ちの解析の出力先を、日付の順に読む。

    撮った日は ``drill_detect.json`` の ``recorded_at``（なければ動画のファイル・``drill_stats.json`` の更新日時）。
    壊れた・途中で止まった・中身の足りない出力は飛ばし、同じ動画の古い解析は数えない。飛ばした所と理由は ``skipped`` に足す。
    """
    root = Path(root)
    skipped = [] if skipped is None else skipped
    out = []
    for stats_path in sorted(root.rglob(DRILL_STATS_FILE)):
        d = stats_path.parent
        where = _rel(d, root)
        try:
            stats = _read_json(stats_path)
        except ValueError:
            skipped.append(Skipped(where, f"練習のまとめ（{DRILL_STATS_FILE}）が壊れていて読めません。解析し直すと入ります"))
            continue
        tp = stats.get("tempo") if isinstance(stats, dict) else None
        if not isinstance(stats, dict) or (_num((tp if isinstance(tp, dict) else {}).get("median_s")) is None
                                           and _num(stats.get("n_hits")) is None):
            skipped.append(Skipped(where, f"練習のまとめ（{DRILL_STATS_FILE}）にテンポも打球の数もありません"
                                          "（古い版の出力のようです）。解析し直すと入ります"))
            continue
        info: Any = {}
        if (d / DRILL_INFO_FILE).exists():
            try:
                info = _read_json(d / DRILL_INFO_FILE)
            except ValueError:
                info = {}      # 撮った日が分からないだけなので、まとめは使う（日付はファイルの日時）
        info = {"video": stats.get("video"), **(info if isinstance(info, dict) else {})}
        date, src = _date_of(info, stats_path)
        out.append(DrillSession(d, date, src, Path(_video_of(info) or d.name).name, str(stats.get("kind") or ""), stats,
                                _video_key(info, d), analyzed=stats_path.stat().st_mtime,
                                hits_version=int(_num(info.get("hits_version")) or 1), detector=str(info.get("detector") or ""),
                                rough=rough_share(d) is not None))
    # 練習の解析は最後に drill_stats.json を書くので、検出の記録だけがあるのは途中で止まった解析
    for info_path in sorted(root.rglob(DRILL_INFO_FILE)):
        if not (info_path.parent / DRILL_STATS_FILE).exists():
            skipped.append(Skipped(_rel(info_path.parent, root), "練習のまとめがまだありません（解析が途中で止まったか、まとめる前です）。"
                                                                 "解析し直すと入ります"))
    out = drop_duplicates(out, root, skipped)
    return sorted(out, key=lambda s: (s.date, s.video))


def _report_basis(stats: dict[str, Any]) -> str:
    """その回のレポート・画面のテンポの代表値（``drill.summarize`` の ``tempo.alternating`` なら平均、ふつうは中央値）。
    ``alternating`` も平均もない前の版の出力は中央値。"""
    tp = stats.get("tempo") if isinstance(stats.get("tempo"), dict) else {}
    return "mean" if tp.get("alternating") and _num(tp.get("mean_s")) is not None else "median"


def drill_row(s: DrillSession, basis: str | None = None) -> dict[str, Any]:
    """1 回の練習の数字（テンポは打つ間隔の ``basis``（``mean``・``median``。省くとレポートと同じ）、ばらつきは間隔の変動係数）。"""
    st = s.stats
    # 前の版・途中の出力で値が欠けていたり形が違ったりしても止まらないよう、数は _num で読む
    tp = st.get("tempo") if isinstance(st.get("tempo"), dict) else {}
    sh = st.get("streak_hits") if isinstance(st.get("streak_hits"), dict) else {}
    report = _report_basis(st)
    basis = basis or report
    tempo = _num(tp.get("mean_s")) if basis == "mean" else _num(tp.get("median_s"))
    if tempo is None:          # 平均のない前の版の出力は中央値で埋める
        tempo, basis = _num(tp.get("median_s")), "median"
    n_hits, n_streaks, streak_max = _num(st.get("n_hits")), _num(st.get("n_streaks")), _num(sh.get("max"))
    return {"date": s.date, "month": s.date[:7], "kind": s.kind, "video": s.video,
            "minutes": _round((_num(st.get("duration_s")) or 0) / 60.0, 1),
            "active_minutes": _round((_num(st.get("active_s")) or 0) / 60.0, 1),
            "n_hits": None if n_hits is None else int(n_hits),
            "n_streaks": None if n_streaks is None else int(n_streaks), "tempo_s": tempo,
            "tempo_basis": basis, "tempo_report_basis": report,
            "tempo_median_s": _num(tp.get("median_s")), "tempo_mean_s": _num(tp.get("mean_s")),
            "tempo_cv": _num(tp.get("cv")), "streak_median": _num(sh.get("median")),
            "streak_max": None if streak_max is None else int(streak_max),
            "share_10_plus": _num(sh.get("share_10_plus")), "hits_version": s.hits_version, "detector": s.detector,
            "rough": s.rough}


def kind_tempo_basis(sessions: list[DrillSession]) -> dict[str, str]:
    """練習の種類ごとに、推移のテンポの代表値を 1 つに決める（M1）。

    レポートは回ごとに、打った側ごとの間が大きく違えば平均・ふつうは中央値を出すので、同じ種類の推移で混ざらないよう、
    その種類の回の半分以上が平均なら平均、そうでなければ中央値にそろえる（多くの回でレポートと同じ値になる）。
    """
    votes: dict[str, list[bool]] = {}
    for s in sessions:
        votes.setdefault(s.kind, []).append(_report_basis(s.stats) == "mean")
    return {k: "mean" if 2 * sum(v) >= len(v) else "median" for k, v in votes.items()}


def drill_history_rows(sessions: list[DrillSession]) -> list[dict[str, Any]]:
    basis = kind_tempo_basis(sessions)
    return [drill_row(s, basis[s.kind]) for s in sessions]


def _mean(vals: list[Any], n: int = 3) -> float | None:
    v = [float(x) for x in vals if x is not None]
    return round(float(np.mean(v)), n) if v else None


def drill_monthly_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """月ごと × 練習の種類（``all`` は全部）のまとめと、同じ種類の前の月（練習のあった月）との差。

    テンポ・続いた本数（中央値）・ばらつきは、その月の練習ごとの値の平均（練習 1 回を同じ重さにする）。
    続いた本数は、目安の回（``rough``）を除いた平均。目安の回しかない月は ``streak_rough`` を真にし、前の月との差を出さない。
    """
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["month"], "all"), []).append(r)
        groups.setdefault((r["month"], r["kind"] or "unknown"), []).append(r)
    out, prev = [], {}
    for month, kind in sorted(groups, key=lambda k: (k[0], k[1] != "all", k[1])):
        g = groups[(month, kind)]
        sure = [r for r in g if not r.get("rough")]
        m = {"month": month, "kind": kind, "n_sessions": len(g),
             "minutes": round(sum(r["minutes"] or 0 for r in g), 1),
             "active_minutes": round(sum(r["active_minutes"] or 0 for r in g), 1),
             "n_hits": int(sum(r["n_hits"] or 0 for r in g)),
             "tempo_s": _mean([r["tempo_s"] for r in g]), "streak_median": _mean([r["streak_median"] for r in sure or g], 1),
             "streak_rough": not sure,
             "tempo_cv": _mean([r["tempo_cv"] for r in g]),
             "streak_max": max((r["streak_max"] or 0 for r in g), default=0)}
        p = prev.get(kind)
        for k in ("n_sessions", "minutes", "tempo_s", "streak_median", "tempo_cv"):
            m[f"d_{k}"] = (None if p is None or m[k] is None or p[k] is None
                           else round(m[k] - p[k], 3 if k in ("tempo_s", "tempo_cv") else 1))
        if m["streak_rough"] or (p and p["streak_rough"]):
            m["d_streak_median"] = None
        m["prev_month"] = p["month"] if p else None
        prev[kind] = m
        out.append(m)
    return out


# =============================================================================
# ページ（HTML）
# =============================================================================
# 種類の色（分類の色。いつも同じ順。明るい画面・暗い画面）
TYPE_COLORS = {
    "smash": ("#2a78d6", "#3987e5"), "clear": ("#eb6834", "#d95926"), "drop": ("#1baf7a", "#199e70"),
    "drive": ("#eda100", "#c98500"), "lob": ("#e87ba4", "#d55181"), "net": ("#008300", "#008300"),
    "push": ("#6250d6", "#9085e9"), "serve": ("#e34948", "#e66767"),
}

CSS = """
:root { color-scheme: light; --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10); --s1: #2a78d6; --s2: #eb6834; %LIGHT% }
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) { color-scheme: dark; --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec;
    --ink2: #c3c2b7; --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10); --s1: #3987e5;
    --s2: #d95926; %DARK% }
}
:root[data-theme="dark"] { color-scheme: dark; --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec;
  --ink2: #c3c2b7; --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10); --s1: #3987e5;
  --s2: #d95926; %DARK% }
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
  font-family: system-ui, -apple-system, "Segoe UI", "Yu Gothic UI", "Hiragino Sans", sans-serif; line-height: 1.5; }
main { max-width: 860px; margin: 0 auto; padding: 16px; }
h1 { font-size: 1.35rem; margin: 0.2rem 0; }
h2 { font-size: 1.05rem; margin: 0 0 0.6rem; }
.note { color: var(--ink2); font-size: 0.85rem; margin: 6px 0 0; }
section { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px; margin: 14px 0; }
.chart { width: 100%; height: auto; display: block; }
.chart text { fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
.chart .grid { stroke: var(--grid); stroke-width: 1; }
.chart .axis { stroke: var(--axis); stroke-width: 1; }
.chart .l1 { stroke: var(--s1); } .chart .l2 { stroke: var(--s2); }
.chart .ln { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.chart .p1 { fill: var(--s1); } .chart .p2 { fill: var(--s2); }
.chart .pt { stroke: var(--surface); stroke-width: 2; }
.chart .p1r { fill: var(--surface); stroke: var(--s1); }
.chart .lab { fill: var(--ink); font-size: 11px; }
.chart .hit { fill: transparent; }
.chart g.day:hover .pt { r: 6; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 0.85rem; margin: 0 0 8px; color: var(--ink2); }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }
.stack .row { display: grid; grid-template-columns: 6.5em 1fr; gap: 8px; align-items: center; min-height: 26px; }
.stack .d { font-size: 0.8rem; color: var(--ink2); text-align: right; font-variant-numeric: tabular-nums; }
.stack .bar { display: flex; height: 16px; gap: 2px; }
.stack .seg { display: block; height: 100%; min-width: 2px; }
.stack .seg:first-child { border-radius: 0; } .stack .seg:last-child { border-radius: 0 4px 4px 0; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 0.85rem; }
th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th { color: var(--ink2); font-weight: 600; }
td.n { text-align: right; font-variant-numeric: tabular-nums; }
h3 { font-size: 0.9rem; margin: 10px 0 4px; color: var(--ink2); }
td .d { color: var(--muted); font-size: 0.8em; margin-left: 2px; }
ul.skipped { margin: 6px 0 0; padding-left: 1.2em; font-size: 0.85rem; color: var(--ink2); }
ul.skipped code { color: var(--ink); overflow-wrap: anywhere; }
tr.all td { font-weight: 600; }
.narrow { display: none; }
@media (max-width: 560px) { .wide { display: none; } .narrow { display: block; } }
@media print { body { background: #fff; } section { break-inside: avoid; } .wide { display: block; } .narrow { display: none; } }
"""


def _css() -> str:
    light = " ".join(f"--t-{k}: {c[0]};" for k, c in TYPE_COLORS.items())
    dark = " ".join(f"--t-{k}: {c[1]};" for k, c in TYPE_COLORS.items())
    return CSS.replace("%LIGHT%", light).replace("%DARK%", dark) + PHONE_CSS


def speed_chart(rows: list[dict[str, Any]], width: int = 820, height: int = 280) -> str:
    """スマッシュの初速の推移（最高・平均の 2 本の折れ線。日付は等間隔）。点に指を乗せると値が出る。"""
    pts = [(i, r) for i, r in enumerate(rows) if r.get(f"{SPEED_TYPE}_max_kmh") is not None]
    if not pts:
        return ""
    vals = [r[f"{SPEED_TYPE}_max_kmh"] for _, r in pts] + [r[f"{SPEED_TYPE}_mean_kmh"] for _, r in pts]
    lo = max(0.0, 20 * np.floor((min(vals) - 20) / 20))
    hi = 20 * np.ceil((max(vals) + 10) / 20)
    left, right, top, bottom = 44, 56, 12, 30
    pw, ph = width - left - right, height - top - bottom
    n = len(rows)
    X = lambda i: left + (pw / 2 if n == 1 else pw * i / (n - 1))  # noqa: E731
    Y = lambda v: top + ph * (1 - (v - lo) / (hi - lo))  # noqa: E731
    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="スマッシュの初速の推移">']
    step = 20 if hi - lo <= 120 else 50
    for v in np.arange(lo, hi + 0.1, step):
        out.append(f'<line class="grid" x1="{left}" x2="{width - right}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                   f'<text x="{left - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:.0f}</text>')
    out.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{top + ph}" y2="{top + ph}"/>')
    every = max(1, int(np.ceil(n / max(2, width // 100))))  # 日付の目盛りは 100 px に 1 つまで
    for i, r in enumerate(rows):
        if i % every == 0 or i == n - 1:
            out.append(f'<text x="{X(i):.1f}" y="{height - 10}" text-anchor="middle">{escape(r["date"][5:])}</text>')
    for key, cls in ((f"{SPEED_TYPE}_max_kmh", "1"), (f"{SPEED_TYPE}_mean_kmh", "2")):
        d = " ".join(f'{"M" if j == 0 else "L"}{X(i):.1f},{Y(r[key]):.1f}' for j, (i, r) in enumerate(pts))
        out.append(f'<path class="ln l{cls}" d="{d}"/>')
    for i, r in pts:
        tip = (f'{r["date"]}：最高 {r[f"{SPEED_TYPE}_max_kmh"]:.0f} km/h・平均 {r[f"{SPEED_TYPE}_mean_kmh"]:.0f} km/h'
               f'（{r[f"{SPEED_TYPE}_n"]} 本）')
        out.append(f'<g class="day"><title>{escape(tip)}</title>'
                   f'<rect class="hit" x="{X(i) - 14:.1f}" y="{top}" width="28" height="{ph}"/>'
                   f'<circle class="pt p1" cx="{X(i):.1f}" cy="{Y(r[f"{SPEED_TYPE}_max_kmh"]):.1f}" r="4"/>'
                   f'<circle class="pt p2" cx="{X(i):.1f}" cy="{Y(r[f"{SPEED_TYPE}_mean_kmh"]):.1f}" r="4"/></g>')
    # 線の名前は右の端に直接書く（凡例もある）
    i, r = pts[-1]
    y1, y2 = Y(r[f"{SPEED_TYPE}_max_kmh"]) + 4, Y(r[f"{SPEED_TYPE}_mean_kmh"]) + 4
    if y2 - y1 < 14:          # 最高と平均が近い日（1 本だけの日など）は、重ならないように上下に離す
        y1, y2 = (y1 + y2) / 2 - 7, (y1 + y2) / 2 + 7
    out.append(f'<text class="lab" x="{X(i) + 8:.1f}" y="{y1:.1f}">最高</text>'
               f'<text class="lab" x="{X(i) + 8:.1f}" y="{y2:.1f}">平均</text>')
    out.append("</svg>")
    return "".join(out)


def share_bars(rows: list[dict[str, Any]]) -> str:
    """日ごとの種類の割合（積み上げの横の棒。種類の順と色はいつも同じ）。"""
    lines = []
    for r in rows:
        segs = []
        for k in SHARE_TYPES:
            v = r.get(f"share_{k}")
            if v:
                segs.append(f'<span class="seg" style="flex:{v:.4f};background:var(--t-{k})" '
                            f'title="{r["date"]}：{SHOT_TYPE_LABELS[k]} {100 * v:.0f}%"></span>')
        if segs:
            lines.append(f'<div class="row"><span class="d">{escape(r["date"])}</span>'
                         f'<span class="bar">{"".join(segs)}</span></div>')
    if not lines:
        return ""
    legend = "".join(f'<span><i style="background:var(--t-{k})"></i>{SHOT_TYPE_LABELS[k]}</span>' for k in SHARE_TYPES)
    return f'<div class="legend">{legend}</div><div class="stack">{"".join(lines)}</div>'


def _kind_label(kind: str) -> str:
    from smash_speed.drill import DRILL_KINDS

    return {"all": "すべて", "unknown": "種類を決めていない", "": "種類を決めていない"}.get(kind, DRILL_KINDS.get(kind, kind))


def drill_chart(rows: list[dict[str, Any]], key: str, label: str, fmt: str = "{:.2f}", width: int = 820,
                height: int = 200) -> str:
    """1 つの練習の種類の、練習ごとの値の推移（1 本の折れ線。練習は等間隔）。値が 2 つ未満なら書かない。"""
    pts = [(i, r[key]) for i, r in enumerate(rows) if r.get(key) is not None]
    rough = {i for i, r in enumerate(rows) if key == "streak_median" and r.get("rough")}     # 目安の回は、線でつながず白い丸
    if len(pts) < 2:
        return ""
    vals = [v for _, v in pts]
    pad = (max(vals) - min(vals)) * 0.15 or abs(max(vals)) * 0.1 or 1.0
    lo, hi = min(vals) - pad, max(vals) + pad
    left, right, top, bottom = 52, 16, 12, 30
    pw, ph = width - left - right, height - top - bottom
    n = len(rows)
    X = lambda i: left + pw * i / max(1, n - 1)  # noqa: E731
    Y = lambda v: top + ph * (1 - (v - lo) / (hi - lo))  # noqa: E731
    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(label)}">']
    for v in np.linspace(lo + pad, hi - pad, 3):
        out.append(f'<line class="grid" x1="{left}" x2="{width - right}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                   f'<text x="{left - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{fmt.format(v)}</text>')
    out.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{top + ph}" y2="{top + ph}"/>')
    every = max(1, int(np.ceil(n / max(2, width // 90))))
    for i, r in enumerate(rows):
        if i % every == 0 or i == n - 1:
            out.append(f'<text x="{X(i):.1f}" y="{height - 10}" text-anchor="middle">{escape(r["date"][5:])}</text>')
    d = " ".join(f'{"M" if j == 0 else "L"}{X(i):.1f},{Y(v):.1f}' for j, (i, v) in enumerate(p for p in pts if p[0] not in rough))
    if d:
        out.append(f'<path class="ln l1" d="{d}"/>')
    for i, v in pts:
        out.append(f'<g class="day"><title>{escape(rows[i]["date"])}：{escape(label)} {fmt.format(v)}{"（目安）" if i in rough else ""}</title>'
                   f'<circle class="pt {"p1r" if i in rough else "p1"}" cx="{X(i):.1f}" cy="{Y(v):.1f}" r="4"/></g>')
    out.append("</svg>")
    return "".join(out)


def _diff(v: Any, unit: str, fmt: str = "{:+.2f}") -> str:
    return "" if v is None else f'<span class="d">（{fmt.format(v)}{unit}）</span>'


def drill_section(drows: list[dict[str, Any]], mrows: list[dict[str, Any]]) -> str:
    """基礎打ちの記録の節：月ごとのまとめの表と、練習の種類ごとの推移の図（テンポ・続いた本数・ばらつき）。"""
    if not drows:
        return ""
    head = ["月", "練習の種類", "回数", "時間", "打ち合い", "テンポ", "続いた本数", "ばらつき"]
    # 種類によってテンポも続く本数も違う。混ぜた「すべて」の値と前の月との差は、種類の割合の違いを見ているだけなので出さない
    mixed = len({r["kind"] for r in drows}) > 1
    body = []
    # 新しい月から。同じ月の中は「すべて」を先に
    for m in sorted(mrows, key=lambda m: (m["month"], m["kind"] == "all"), reverse=True):
        cells = [m["month"], escape(_kind_label(m["kind"])),
                 f'{m["n_sessions"]} 回{_diff(m["d_n_sessions"], " 回", "{:+.0f}")}',
                 f'{_f(m["minutes"])} 分{_diff(m["d_minutes"], " 分", "{:+.0f}")}', f'{_f(m["active_minutes"])} 分',
                 *(["—"] * 3 if mixed and m["kind"] == "all" else [
                 f'{_f(m["tempo_s"], "{:.2f}")} 秒{_diff(m["d_tempo_s"], " 秒")}',
                 f'{_f(m["streak_median"], "{:.1f}")} 本{"（目安）" if m.get("streak_rough") else ""}{_diff(m["d_streak_median"], " 本", "{:+.1f}")}',
                 f'{_f(m["tempo_cv"], "{:.2f}")}{_diff(m["d_tempo_cv"], "")}'])]
        cls = ' class="all"' if m["kind"] == "all" else ""
        body.append(f"<tr{cls}>" + "".join(f"<td{' class=n' if j >= 2 else ''}{_label(head[j])}>{c}</td>" for j, c in enumerate(cells))
                    + "</tr>")
    table = (f'<div class="scroll"><table class="monthly cards"><thead><tr>{"".join(f"<th>{h}</th>" for h in head)}</tr>'
             f'</thead><tbody>{"".join(body)}</tbody></table></div>')
    parts = [f'<section><h2>基礎打ち：月ごとのまとめ</h2>{table}'
             '<p class="note">（ ）は、同じ種類の練習をした前の月との差です。時間は動画の長さ、打ち合いは打ち合っていた時間、'
             'テンポは打つ間隔（短いほど速い）、続いた本数は打ち合い 1 回のまん中の本数、ばらつきは打つ間隔のそろい方'
             '（0 に近いほどそろっている）です。1 か月に何回か練習したときは、その平均です。'
             f'{"種類が違うとテンポなどは比べられないので、「すべて」の行には出しません。" if mixed else ""}'
             f'{_version_note(drows)}{_rough_note(drows)}</p></section>']
    for k in sorted({r["kind"] for r in drows}, key=lambda k: (k == "", k)):
        rows = [r for r in drows if r["kind"] == k]
        charts = []
        for key, label, fmt in (("tempo_s", "テンポ（秒）", "{:.2f}"), ("streak_median", "続いた本数（まん中の値）", "{:.0f}"),
                                ("tempo_cv", "ばらつき", "{:.2f}")):
            c = drill_chart(rows, key, label, fmt)
            if c:
                charts.append(f'<h3>{label}</h3><div class="wide">{c}</div>'
                              f'<div class="narrow">{drill_chart(rows, key, label, fmt, 400, 200)}</div>')
        last = rows[-1]
        note = (f'{len(rows)} 回の練習（{rows[0]["date"]}〜{last["date"]}）。いちばん新しい練習：'
                f'テンポ {_f(last["tempo_s"], "{:.2f}")} 秒・続いた本数 {_f(last["streak_median"], "{:.1f}")} 本{"（目安）" if last.get("rough") else ""}・'
                f'ばらつき {_f(last["tempo_cv"], "{:.2f}")}。{_tempo_basis_note(rows)}{_version_note(rows)}{_rough_note(rows)}')
        parts.append(f'<section><h2>基礎打ちの推移：{escape(_kind_label(k))}</h2><p class="note">{note}</p>'
                     f'{"".join(charts) or "<p class=note>練習が 2 回になると推移の図が出ます。</p>"}</section>')
    return "".join(parts)


def _tempo_basis_note(rows: list[dict[str, Any]]) -> str:
    """種類ごとの推移のテンポが中央値か平均か、と、レポートと違う代表値になった回の数。"""
    mean = any(r.get("tempo_basis") == "mean" for r in rows)
    text = ("テンポは打つ間隔の平均（短い間と長い間が交互の練習なので）。" if mean else "テンポは打つ間隔のまん中の値。")
    other = [r for r in rows if r.get("tempo_report_basis", r.get("tempo_basis")) != r.get("tempo_basis")]
    if other:
        text += (f'{len(other)} 回はその回のレポートでは{"まん中の値" if mean else "平均"}を出しているので、'
                 'レポートのテンポと少し違います。')
    return text


def _version_note(rows: list[dict[str, Any]]) -> str:
    """打球の数え方が違う版や、シャトルの見つけ方が違う結果が混ざっているときの注意。"""
    old = sum(r.get("hits_version", 1) < max(x.get("hits_version", 1) for x in rows) for r in rows)
    text = (f"{old} 回は、打球の数え方を直す前に解析したものです。本数やテンポは、そのままでは比べられません"
            "（「まとめて解析」で「済んだ基礎打ちも選ぶ」に印を付けて解析し直すと、そろいます）。") if old else ""
    model = sum(r.get("detector") == "tracknet" for r in rows)
    other = sum(r.get("detector") not in ("tracknet", "", None) for r in rows)
    if model and other:
        text += (f"シャトルの見つけ方が違う回が混ざっています（練習させた見つけ方 {model} 回・ほか {other} 回）。"
                 "見つけ方が違うと、同じ動画でも続いた本数などが変わります。")
    return text


def _rough_note(rows: list[dict[str, Any]]) -> str:
    """続いた本数が目安の回があるときの注意（``drill_sure``）。"""
    n = sum(bool(r.get("rough")) for r in rows)
    return (f"{n} 回は、打つ所が画面に写っていない打球が多いので、続いた本数は目安です（図では白い丸。ほかの回があれば、月の平均には入れません）。"
            f"増えた・減ったの判断には使わないでください。{SHOOT_TIP}") if n else ""


def _f(v: Any, fmt: str = "{:.0f}") -> str:
    return "—" if v is None else fmt.format(v)


SKIPPED_SHOWN = 30   # 入れなかった記録を一覧に出す数（多いときは残りを数だけ）


def skipped_section(skipped: list[Skipped], undated: list[str] | None = None) -> str:
    """推移に入れなかった記録とその理由、撮った日が分からず解析した日で並べた動画（M2）。"""
    undated = undated or []
    if not skipped and not undated:
        return ""
    parts = ['<section><h2>入れなかった記録・日付の分からない動画</h2>']
    if skipped:
        items = "".join(f"<li><code>{escape(x.where)}</code>：{escape(x.reason)}</li>" for x in skipped[:SKIPPED_SHOWN])
        more = (f"<li>ほか {len(skipped) - SKIPPED_SHOWN} か所</li>" if len(skipped) > SKIPPED_SHOWN else "")
        parts.append(f'<p class="note">次の {len(skipped)} か所は推移に入れていません'
                     '（フォルダは出力の場所から見た場所）。</p>'
                     f'<ul class="skipped">{items}{more}</ul>')
    if undated:
        parts.append(f'<p class="note">撮った日が分からない動画（{escape("・".join(undated))}）は、'
                     '解析した日（記録のファイルの日付）で並べています。</p>')
    parts.append("</section>")
    return "".join(parts)


def build_history_page(rows: list[dict[str, Any]], title: str = "記録の推移",
                       drill_rows: list[dict[str, Any]] | None = None, skipped: list[Skipped] | None = None,
                       undated: list[str] | None = None) -> str:
    # 横に広い画面用と、スマホ用（文字が小さくなりすぎないように、狭い図を別に作る）
    chart = speed_chart(rows)
    if chart:
        chart = f'<div class="wide">{chart}</div><div class="narrow">{speed_chart(rows, 400, 260)}</div>'
    shares = share_bars(rows)
    head = ["日付", "動画", "ショット", "ラリー", f"{SHOT_TYPE_LABELS[SPEED_TYPE]}", "平均 km/h", "最高 km/h",
            "全体の最高", "ラリーの平均"]
    body = "".join(
        "<tr>" + "".join(f"<td{' class=n' if j >= 1 else ''}{_label(head[j])}>{escape(c)}</td>" for j, c in enumerate([
            r["date"], str(r["n_videos"]), str(r["n_shots"]), str(r["n_rallies"]), str(r[f"{SPEED_TYPE}_n"]),
            _f(r[f"{SPEED_TYPE}_mean_kmh"]), _f(r[f"{SPEED_TYPE}_max_kmh"]),
            (_f(r["max_kmh"]) + (f"（{SHOT_TYPE_LABELS[r['max_type']]}）" if r["max_type"] else "")),
            _f(r["rally_mean_shots"], "{:.1f} 本")])) + "</tr>" for r in reversed(rows))
    table = (f'<div class="scroll"><table class="cards"><thead><tr>{"".join(f"<th>{h}</th>" for h in head)}</tr></thead>'
             f'<tbody>{body}</tbody></table></div>')
    legend = ('<div class="legend"><span><i style="background:var(--s1)"></i>最高</span>'
              '<span><i style="background:var(--s2)"></i>平均</span></div>')
    drill_rows = drill_rows or []
    counts = "・".join(x for x in (f"{len(rows)} 日分" if rows or not drill_rows else "",
                                   f"基礎打ち {len(drill_rows)} 回" if drill_rows else "",
                                   f"入れなかった記録 {len(skipped)} か所" if skipped else "") if x)
    parts = [f'<header><h1>{escape(title)}</h1><p class="note">{counts}・作成 '
             f'{datetime.now().strftime("%Y-%m-%d %H:%M")}</p></header>']
    if chart:
        parts.append(f'<section><h2>{SHOT_TYPE_LABELS[SPEED_TYPE]}の初速の推移（km/h）</h2>{legend}{chart}'
                     '<p class="note">日付は等間隔に並べています（間の空いた日は詰めています）。</p></section>')
    if shares:
        parts.append(f'<section><h2>ショットの種類の割合</h2>{shares}'
                     '<p class="note">種類の分かったショットの中の割合。種類は軌道から決まりで決めた目安です。</p></section>')
    if rows or not drill_rows:
        parts.append(f'<section><h2>日ごとの数字</h2>{table}</section>')
    parts.append(drill_section(drill_rows, drill_monthly_rows(drill_rows)))
    parts.append(skipped_section(skipped or [], undated))
    return ('<!doctype html><html lang="ja"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{escape(title)}</title><style>{_css()}</style></head><body><main>{"".join(parts)}</main>'
            '</body></html>')


def write_history(root: str | Path, out_dir: str | Path | None = None) -> tuple[list[dict[str, Any]], Path, Path]:
    """``root`` の下のセッションを集めて、``history.csv``・``history.html`` を ``out_dir``（省略時は root）に書く。"""
    out = Path(out_dir or root)
    out.mkdir(parents=True, exist_ok=True)
    skipped: list[Skipped] = []
    sessions = find_sessions(root, skipped)
    rows = history_rows(sessions)
    csv_path = write_history_csv(out / HISTORY_CSV, rows)
    dsessions = find_drill_sessions(root, skipped)
    drows = drill_history_rows(dsessions)
    if drows:   # 基礎打ちの記録（G7）。なければ書かない
        write_history_csv(out / DRILL_HISTORY_CSV, drows)
        write_history_csv(out / DRILL_MONTHLY_CSV, drill_monthly_rows(drows))
    undated = sorted({s.video for s in [*sessions, *dsessions] if s.date_source == "file_mtime"})
    html_path = out / HISTORY_HTML
    html_path.write_text(build_history_page(rows, drill_rows=drows, skipped=skipped, undated=undated), encoding="utf-8")
    return rows, csv_path, html_path


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="ショットの一覧の結果を日付ごとにまとめ、記録の推移を書き出す")
    ap.add_argument("root", type=Path, help="出力の場所（この下のショットの一覧の出力先をすべて集める）")
    ap.add_argument("--out", type=Path, default=None, help="書き出す場所（省略時は root）")
    a = ap.parse_args(argv)
    rows, csv_path, html_path = write_history(a.root, a.out)
    print(f"{len(rows)} 日分を {csv_path}・{html_path} に書き出しました")
    skipped: list[Skipped] = []
    find_sessions(a.root, skipped)
    drows = drill_history_rows(find_drill_sessions(a.root, skipped))
    if drows:
        print(f"基礎打ち {len(drows)} 回（{len({r['month'] for r in drows})} か月）も足しました")
    if skipped:
        print(f"入れなかった記録 {len(skipped)} か所（理由は {html_path.name} の下）：")
        for x in skipped[:5]:
            print(f"  {x.where}：{x.reason}")
    for r in rows[-5:]:
        print(f"  {r['date']}：ショット {r['n_shots']} 本、{SHOT_TYPE_LABELS[SPEED_TYPE]} 最高 {_f(r[f'{SPEED_TYPE}_max_kmh'])}"
              f"・平均 {_f(r[f'{SPEED_TYPE}_mean_kmh'])} km/h")


if __name__ == "__main__":
    import sys

    if (sys.stdout.encoding or "").lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    main()
