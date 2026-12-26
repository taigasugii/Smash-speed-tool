"""打球の仮の正解（AI が付けたもの）を、人が短い場面を見て確かめる（ROADMAP N17）。

画面は「打った・打っていない・分からない」を押すだけ。どの場面がなぜ選ばれたか（仮の正解・見つけた打球と合うか）は画面にもその通信にも出さない。

1. ``prepare``：確かめる所を選び（``build_items``）、短い動画に切り出して、始めるためのファイル（``start.bat``）を置く
2. ``serve``：画面を開く。答えは 1 件ごとに ``answers.csv`` へ書くので、途中で閉じても続きから始められる
3. ``result``：くじの分から、仮の正解の誤り率を出す（``error_rates``）

すべて ``outputs/hit_check/`` に置く（人が写るので Git に入れない）。仮の正解のファイル（``agent/truth/``）は読むだけ。

    python -m smash_speed.hit_check prepare --videos <動画のフォルダ>
    python -m smash_speed.hit_check serve
    python -m smash_speed.hit_check result

選び方（``KINDS``）。それぞれの中はくじで引くので、選んだ分から全体に戻せる：

- ``unsure``：仮の正解で「決められない」とした所
- ``truth_only``：仮の正解にあって、見つけた打球にない所
- ``found_only``：見つけた打球にあって、仮の正解にない所
- ``agree``：両方にある所（くじで混ぜる分。仮の正解の誤りを測る）
- ``neither``：どちらにもない打球音（くじで混ぜる分。仮の正解の見落としを測る）
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from smash_speed.config import PROJECT_ROOT
from smash_speed.safe_file import write_text

OUT = PROJECT_ROOT / "outputs" / "hit_check"
TRUTH = PROJECT_ROOT / "agent" / "truth"
ITEMS_FILE, ANSWERS_FILE, START_FILE = "items.json", "answers.csv", "start.bat"
KINDS = {"unsure": 6, "truth_only": 18, "found_only": 22, "agree": 22, "neither": 12}    # 種類ごとの件数の上限（合わせて 80）
ANSWERS = {"hit": "打った", "no": "打っていない", "unknown": "分からない"}
COLUMNS = ["id", "video", "t_s", "answer", "seconds", "answered_at", "labeled_by"]
SEED = 20261228
MATCH_S = 0.3              # 仮の正解と見つけた打球を組にする時刻の差 [s]（打球の採点と同じ）
APART_S = 0.35             # どちらにもない音は、どちらの打球からもこれより離れたもの [s]
HALF_S = 0.9               # 場面の前後の長さ [s]
MARK_S = 0.1               # 印（黄色い枠）を出す、前後の長さ [s]
WIDTH = 1280
PORT = 8790
QUIT_S = 180.0             # 画面を閉じてから終わるまで [s]
VIDEO_EXT = (".mov", ".mp4", ".m4v", ".avi")


# =============================================================================
# 選ぶ
# =============================================================================
def pools(truth: pd.DataFrame, found: list[float], sounds: list[float], windows: list[list[float]]) -> dict[str, list[float]]:
    """動画 1 本の候補の時刻を、種類ごとに分ける。``truth`` は列 ``t_s, note``。つなぎ（拾う・すくい上げる）の行はどれにも入れない。"""
    inside = lambda t: any(a <= t <= b for a, b in windows)     # noqa: E731
    note = truth.note.fillna("").astype(str)
    unsure = note.str.contains("決められない", regex=False).to_numpy()
    skip = note.str.startswith("つなぎ").to_numpy()
    t = truth.t_s.to_numpy(float)
    pairs = sorted((abs(x - y), i, j) for i, x in enumerate(t) for j, y in enumerate(found) if abs(x - y) <= MATCH_S)
    ti: set[int] = set()
    fj: set[int] = set()
    for _, i, j in pairs:
        if i not in ti and j not in fj:
            ti.add(i)
            fj.add(j)
    known = np.r_[t, np.array(found, float)]
    out = {"unsure": [t[i] for i in range(len(t)) if unsure[i] and not skip[i]],
           "truth_only": [t[i] for i in range(len(t)) if i not in ti and not unsure[i] and not skip[i]],
           "found_only": [y for j, y in enumerate(found) if j not in fj],
           "agree": [t[i] for i in range(len(t)) if i in ti and not unsure[i] and not skip[i]],
           "neither": [s for s in sounds if not len(known) or np.abs(known - s).min() > APART_S]}
    return {k: sorted(float(x) for x in v if inside(x)) for k, v in out.items()}


def draw(by_video: dict[str, dict[str, list[float]]], counts: dict[str, int] | None = None, seed: int = SEED) -> dict[str, Any]:
    """種類ごとにくじで引き、混ぜて並べる。途中でやめても、どの種類もほぼ同じ割合だけ済んでいる並びにする。

    Returns: ``population``（種類ごとの全体の数）と ``items``（``id, video, t_s, kind`` の並び）
    """
    rng = np.random.default_rng(seed)
    items, population = [], {}
    for kind, n in (counts or KINDS).items():
        pool = [(v, t) for v in sorted(by_video) for t in by_video[v][kind]]
        population[kind] = len(pool)
        pick = rng.permutation(len(pool))[:n]
        for k, i in enumerate(pick):
            v, t = pool[i]
            items.append(((k + rng.uniform()) / len(pick), {"id": f"{v}_{t:.2f}", "video": v, "t_s": round(t, 2), "kind": kind}))
    return {"population": population, "items": [x for _, x in sorted(items, key=lambda x: x[0])]}


def build_items(drills: Path, truth_dir: Path = TRUTH, seed: int = SEED) -> dict[str, Any]:
    """練習の動画の正解の区間から、確かめる所を選ぶ。``drills`` は保存した検出のフォルダ（``<動画>/detections.csv``・``onsets.csv``）。"""
    from smash_speed.drill import drill_hits, load_drill_truth

    size = (3840, 2160)
    load = lambda name: json.loads((truth_dir / name).read_text(encoding="utf-8"))  # noqa: E731
    windows = [load("drill_windows.json"), load("drill_extra_windows.json")]
    unused = load("drill_n16_windows.json") if (truth_dir / "drill_n16_windows.json").exists() else {}
    old = load_drill_truth(truth_dir / "drill_windows.json")
    out = {}
    for name in sorted(windows[0]):
        d = drills / name
        det = pd.read_csv(d / "detections.csv")
        on = pd.read_csv(d / "onsets.csv")
        fps = 1.0 / float(np.median(np.diff(np.unique(det.timestamp))))
        hits = drill_hits(det, fps, list(zip(on.t.astype(float), on.strength.astype(float))), size)
        truth = pd.concat([old[name][0][["t_s", "note"]], pd.read_csv(truth_dir / f"{name}_extra_hits.csv")[["t_s", "note"]]])
        ws = [w for f in windows for w in f[name]]
        for a, b in unused.get(name, []):      # まだ使っていない区間は、次の確かめに残す
            assert all(b <= lo or a >= hi for lo, hi in ws), f"{name}：使わない区間 {a}〜{b} と重なっている"
        out[name] = pools(truth, [h.t for h in hits], on.t.astype(float).tolist(), ws)
    return draw(out, seed=seed)


# =============================================================================
# 切り出す
# =============================================================================
def cut(video: Path, out: Path, t: float) -> None:
    """時刻 ``t`` の前後 ``HALF_S`` を切り出し、``t`` の瞬間に黄色い枠を付ける（ブラウザでそのまま見られる形）。"""
    from smash_speed.video_io import find_tool

    start = max(t - HALF_S, 0.0)
    at = t - start
    mark = f"drawbox=x=0:y=0:w=iw:h=ih:t=16:color=yellow:enable='between(t,{max(at - MARK_S, 0):.3f},{at + MARK_S:.3f})'"
    tmp = out.with_name(out.stem + ".part.mp4")
    subprocess.run([find_tool("ffmpeg"), "-v", "error", "-y", "-ss", f"{start:.6f}", "-i", str(video), "-t", f"{at + HALF_S:.6f}",
                    "-map", "0:v:0", "-map", "0:a:0?", "-vf", f"scale='min({WIDTH},iw)':-2,{mark},format=yuv420p",
                    "-c:v", "libx264", "-crf", "22", "-preset", "fast", "-g", "15", "-c:a", "aac", "-movflags", "+faststart", str(tmp)],
                   check=True)
    os.replace(tmp, out)


def find_video(folder: Path, name: str) -> Path:
    for p in sorted(folder.glob(name + ".*")):
        if p.suffix.lower() in VIDEO_EXT:
            return p
    raise FileNotFoundError(f"動画 {name} が {folder} に見つかりません")


def prepare(plan: dict[str, Any], videos: Path, out: Path = OUT) -> None:
    """選んだ所を切り出し、一覧と ``start.bat`` を置く。もう一度動かすと、足りない場面だけ切り出す。答えには触らない。"""
    clips = out / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    for i, it in enumerate(plan["items"], 1):
        p = clips / f"{it['id']}.mp4"
        if not p.exists():
            cut(find_video(videos, it["video"]), p, it["t_s"])
        print(f"\r場面を切り出しています {i}/{len(plan['items'])}", end="", flush=True)
    print()
    write_text(out / ITEMS_FILE, json.dumps(plan, ensure_ascii=False, indent=1))
    # 日本語の場所でも動くように、このファイルからの相対の場所は使わず、文字コードを UTF-8 にそろえる
    exe = Path(sys.executable)
    pythonw = exe.with_name("pythonw.exe") if exe.with_name("pythonw.exe").exists() else exe
    write_text(out / START_FILE, "\r\n".join([
        "@echo off", "chcp 65001 >nul", f'cd /d "{PROJECT_ROOT}"', f'set "PYTHONPATH={PROJECT_ROOT}"',
        f'start "" "{pythonw}" -m smash_speed.hit_check serve --out "{out.resolve()}"', ""]))


# =============================================================================
# 答え
# =============================================================================
def load_answers(out: Path) -> dict[str, dict[str, str]]:
    p = out / ANSWERS_FILE
    if not p.exists():
        return {}
    with p.open(encoding="utf-8", newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def save_answer(out: Path, item: dict[str, Any], answer: str, seconds: float) -> None:
    """1 件の答えを書く（付け直しは、前の答えと置きかえる）。"""
    if answer not in ANSWERS:
        raise ValueError("答えは「打った・打っていない・分からない」のどれかです")
    rows = load_answers(out)
    rows[item["id"]] = {"id": item["id"], "video": item["video"], "t_s": f"{item['t_s']:.2f}", "answer": answer,
                        "seconds": f"{float(np.clip(seconds, 0, 9999)):.1f}", "answered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "labeled_by": "human"}
    buf = io.StringIO()
    w = csv.DictWriter(buf, COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows.values())
    write_text(out / ANSWERS_FILE, buf.getvalue())


# =============================================================================
# 誤り率
# =============================================================================
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """割合 k/n の 95% の範囲（ウィルソンの式）。"""
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, float(m - h)), min(1.0, float(m + h))


def error_rates(plan: dict[str, Any], answers: dict[str, dict[str, str]]) -> dict[str, Any]:
    """種類ごとの答えと、仮の正解の誤り率。「分からない」は割合の計算から外し、数を別に出す。

    - 余分（仮の正解にあるが、人は打っていない）：``agree`` と ``truth_only`` の割合を、全体の数で重みを付けて合わせる
    - 見落とし（仮の正解にないが、人は打った）：``found_only`` と ``neither`` の割合に全体の数を掛けた本数を、本当の打球の推定の本数で割る
    範囲は、種類ごとの 95% の範囲の端どうしを合わせたもの（広めに出る）。答えのない種類があれば None。
    """
    kinds: dict[str, dict[str, Any]] = {}
    for kind, total in plan["population"].items():
        got = [answers[i["id"]]["answer"] for i in plan["items"] if i["kind"] == kind and i["id"] in answers]
        hit, no = got.count("hit"), got.count("no")
        lo, hi = wilson(hit, hit + no)
        kinds[kind] = {"all": total, "asked": len(got), "hit": hit, "no": no, "unknown": got.count("unknown"),
                       "hit_rate": hit / (hit + no) if hit + no else None, "low": lo, "high": hi}

    def usable(*names: str) -> bool:
        return all(kinds[k]["hit_rate"] is not None or not kinds[k]["all"] for k in names)

    def count(names: tuple[str, ...], key: str) -> float:
        return sum(kinds[k]["all"] * (kinds[k][key] or 0.0) for k in names if kinds[k]["all"])

    labelled, others = ("agree", "truth_only"), ("found_only", "neither")
    n = sum(kinds[k]["all"] for k in labelled)
    wrong = missed = None
    if n and usable(*labelled):
        wrong = [1 - count(labelled, k) / n for k in ("hit_rate", "high", "low")]
        if usable(*others):
            true = [count(labelled, k) for k in ("hit_rate", "high", "low")]
            extra = [count(others, k) for k in ("hit_rate", "low", "high")]
            missed = [e / (e + t) if e + t else 0.0 for e, t in zip(extra, true)]
    return {"kinds": kinds, "wrong": wrong, "missed": missed}


NAMES = {"unsure": "AI が決められなかった所", "truth_only": "仮の正解だけにある所", "found_only": "見つけた打球だけにある所",
         "agree": "両方にある所（くじ）", "neither": "どちらにもない音（くじ）"}


def report(plan: dict[str, Any], answers: dict[str, dict[str, str]]) -> str:
    r = error_rates(plan, answers)
    lines = [f"答え {sum(k['asked'] for k in r['kinds'].values())} / {len(plan['items'])} 件"]
    for kind, k in r["kinds"].items():
        lines.append(f"- {NAMES[kind]}（全体 {k['all']}）：打った {k['hit']}・打っていない {k['no']}・分からない {k['unknown']}")
    for key, label in (("wrong", "仮の正解の余分（打っていないのに入れた）"), ("missed", "仮の正解の見落とし")):
        v = r[key]
        lines.append(f"- {label}：" + ("まだ出せない（答えが足りない）" if v is None else f"{v[0]:.1%}（95% の範囲 {v[1]:.1%}〜{v[2]:.1%}）"))
    return "\n".join(lines)


# =============================================================================
# 画面
# =============================================================================
def make_app(out: Path):
    """確かめの画面。この PC の自分の画面からだけ使える。"""
    from urllib.parse import urlsplit

    from flask import Flask, abort, jsonify, request, send_file, send_from_directory

    app = Flask(__name__, static_folder=None)
    plan = json.loads((out / ITEMS_FILE).read_text(encoding="utf-8"))
    items = plan["items"]
    lock = threading.Lock()
    app.config["last_ping"] = time.time()

    @app.before_request
    def own_page_only():
        origin = request.headers.get("Origin")
        host = urlsplit(f"//{request.host}").hostname
        if host not in ("127.0.0.1", "localhost") or (request.method == "POST" and origin and urlsplit(origin).netloc != request.host):
            abort(403)

    @app.get("/")
    def page():
        return send_from_directory(Path(__file__).parent / "webapp" / "static", "hitcheck.html", max_age=0)

    @app.get("/api/ping")
    def ping():
        app.config["last_ping"] = time.time()
        return jsonify(app="hit_check", out=str(out.resolve()))

    @app.get("/api/items")
    def listing():
        done = load_answers(out)      # 選んだ理由（kind）・動画の名前・時刻は渡さない
        return jsonify([done.get(it["id"], {}).get("answer") for it in items])

    @app.get("/clip/<int:n>.mp4")
    def clip(n: int):
        if not 0 <= n < len(items):
            abort(404)
        p = (out / "clips").resolve() / (items[n]["id"] + ".mp4")
        if not p.exists():
            abort(404)
        return send_file(p, mimetype="video/mp4", download_name=f"{n}.mp4", conditional=True, max_age=0)      # 元の名前（動画と時刻）は出さない

    @app.post("/api/answer")
    def answer():
        b = request.get_json(silent=True) or {}
        n = b.get("n")
        if not isinstance(n, int) or not 0 <= n < len(items) or b.get("answer") not in ANSWERS:
            return jsonify(ok=False, error="答えを受け取れませんでした"), 400
        try:
            with lock:
                save_answer(out, items[n], b["answer"], float(b.get("seconds") or 0))
        except OSError as e:
            return jsonify(ok=False, error=f"答えを保存できませんでした（{e.strerror or e}）。answers.csv をほかのアプリで開いていたら閉じてください"), 500
        return jsonify(ok=True)

    return app


def serve(out: Path = OUT, port: int = PORT, open_browser: bool = True) -> None:
    import http.client
    import socket

    if not (out / ITEMS_FILE).exists():
        raise SystemExit("確かめる場面がまだありません。先に prepare を動かしてください")
    for p in range(port, port + 10):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            free = s.connect_ex(("127.0.0.1", p)) != 0
        if free:
            break
        try:                         # もう動いていれば、その画面を開くだけ
            c = http.client.HTTPConnection("127.0.0.1", p, timeout=3)
            c.request("GET", "/api/ping")
            if json.loads(c.getresponse().read(10000)).get("out") == str(out.resolve()):
                if open_browser:
                    webbrowser.open(f"http://127.0.0.1:{p}/")
                return
        except (OSError, http.client.HTTPException, ValueError, AttributeError):
            pass
    else:
        raise SystemExit("使える番号（ポート）がありません。PC を再起動してから、もう一度始めてください")
    app = make_app(out)

    def watch() -> None:             # 画面を閉じたら終わる
        while time.time() - app.config["last_ping"] < QUIT_S:
            time.sleep(5)
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{p}/")).start()
    app.run(host="127.0.0.1", port=p, threaded=True, debug=False, use_reloader=False)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="打球の仮の正解を、人が短い場面を見て確かめる")
    ap.add_argument("what", choices=("prepare", "serve", "result"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--videos", type=Path, help="練習の動画のフォルダ（prepare）")
    ap.add_argument("--drills", type=Path, default=PROJECT_ROOT / "outputs" / "drills", help="保存した検出のフォルダ（prepare）")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    if a.what == "prepare":
        if a.videos is None:
            ap.error("prepare には --videos が要ります")
        prepare(build_items(a.drills), a.videos, a.out)
        print(f"用意できました。{a.out / START_FILE} をダブルクリックすると始まります")
    elif a.what == "serve":
        serve(a.out, a.port, not a.no_browser)
    else:
        print(report(json.loads((a.out / ITEMS_FILE).read_text(encoding="utf-8")), load_answers(a.out)))


if __name__ == "__main__":
    main()
