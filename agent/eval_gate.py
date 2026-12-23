"""エージェントの品質チェック：これが通らない変更は main に入れない。

1. テスト（pytest）がすべて通る
2. 合成データでのスマッシュの初速の誤差（MAPE）が、基準（``agent/baseline.json``）より悪くなっていない
3. ``agent/checks/check_*.py`` の追加のチェック（実動画・ショットの種類など。エージェントが足していく）

使い方::

    .venv\\Scripts\\python.exe agent\\eval_gate.py                # すべて
    .venv\\Scripts\\python.exe agent\\eval_gate.py --skip-tests   # テスト以外（調べるとき用）
    .venv\\Scripts\\python.exe agent\\eval_gate.py --update-baseline   # 基準を今の値にする（人が決めたときだけ）
    .venv\\Scripts\\python.exe agent\\eval_gate.py --jobs 1       # 並べずに 1 つずつ（前のやり方。調べるとき用）

追加のチェックは ``run(ctx) -> dict`` を持つファイル。``dict`` は ``ok``（bool）、``summary``（1 行の日本語）、
任意で ``skipped``（動画がないなどで調べなかった）と ``metrics``。``ctx`` は ``root``（リポジトリ）と
``config``（``.agent/config.json`` の中身。``main_repo``・``videos_dir`` など）。

テストのファイル・合成データ・追加のチェックは、別々のプロセスで ``--jobs`` 個（既定は CPU の数の 1/3、最大 8）ずつ
並べて動かす。どれも互いに独立していて、調べる中身と数字は 1 つずつ動かしたときと同じ（並べ方を変えただけ）。
かかった時間の長いものから始めるよう、前回のそれぞれの秒数を ``.agent/gate_seconds.json``（なければ
``agent/gate_seconds.json``）から読む。並べたプロセスでは行列計算（OpenBLAS など）のスレッドを CPU の数 / ``--jobs`` にする。

結果は ``.agent/gate.json`` に書く。``tree`` は調べた時点の作業ツリーの中身のハッシュ。
``run.ps1`` はこのファイルを信じず、回の終わりに自分でもう一度このチェックを実行する。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("baseline.json")
CHECKS = Path(__file__).with_name("checks")
STATE = ROOT / ".agent"

# 合成データの条件（基準と同じでないと比べられない）
SYN_SHOTS = 30
SYN_FPS = [30, 240]
SYN_SEED = 0
SYN_KEYS = [("physics", "audio"), ("physics", "hitter_position")]
TOLERANCE_PT = 0.5      # 基準からこれだけ（パーセントポイント）悪くなったら失敗
SECONDS = "gate_seconds.json"   # 前回のそれぞれの秒数（長いものから始めるため）。.agent/ になければ agent/ のもの
THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
SPLIT_S = 200           # 前回これより長かったテストのファイルは、テストを分けて複数のプロセスで動かす


def worktree_tree(root: Path = ROOT) -> str | None:
    """作業ツリーの今の中身（無視するファイルを除く）の tree ハッシュ。Git がなければ None。"""
    try:
        git_dir = subprocess.run(["git", "rev-parse", "--absolute-git-dir"], cwd=root, capture_output=True,
                                 text=True, check=True).stdout.strip()
        with tempfile.TemporaryDirectory() as td:
            idx = Path(td) / "index"
            if (Path(git_dir) / "index").exists():
                shutil.copy(Path(git_dir) / "index", idx)
            env = {**os.environ, "GIT_INDEX_FILE": str(idx)}
            subprocess.run(["git", "add", "-A"], cwd=root, env=env, capture_output=True, check=True)
            return subprocess.run(["git", "write-tree"], cwd=root, env=env, capture_output=True, text=True,
                                  check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def default_jobs() -> int:
    """並べて動かすプロセスの数：CPU の数の 1/3（最大 8）。``GATE_JOBS`` で変えられる。"""
    if os.environ.get("GATE_JOBS", "").isdigit():
        return max(1, int(os.environ["GATE_JOBS"]))
    return max(1, min(8, (os.cpu_count() or 2) // 3))


def child_env(jobs: int) -> dict[str, str]:
    """並べたプロセスの環境変数：行列計算のスレッドを CPU の数 / ``jobs`` にする（すでに決めてある値はそのまま）。

    28 スレッドの PC で何本も並べると、スレッドの奪い合いとメモリ（1 プロセス 1.5 GB。``shot_fit._WORKER_ENV``）で遅くなる。
    """
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    n = str(max(1, (os.cpu_count() or 1) // max(jobs, 1)))
    for k in THREAD_VARS:
        env.setdefault(k, n)
    return env


def load_seconds() -> dict[str, float]:
    for p in (STATE / SECONDS, Path(__file__).with_name(SECONDS)):
        try:
            return {k: float(v) for k, v in json.loads(p.read_text(encoding="utf-8")).items()}
        except (OSError, ValueError, AttributeError):
            continue
    return {}


def save_seconds(seconds: dict[str, float]) -> None:
    try:
        STATE.mkdir(parents=True, exist_ok=True)
        old = load_seconds()
        (STATE / SECONDS).write_text(json.dumps({**old, **{k: round(v, 1) for k, v in seconds.items()}}, indent=1,
                                                sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError:
        pass


def _count(text: str) -> dict[str, int]:
    """pytest の最後の行の「3 passed, 1 skipped」などの数。"""
    lines = [ln for ln in text.strip().splitlines() if re.search(r"\d+ (passed|failed|errors?|skipped)", ln)]
    return {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|error|errors|skipped)", lines[-1] if lines else "")}


def _pytest_file(path: Path, env: dict[str, str], nodeids: list[str] | None = None) -> dict[str, Any]:
    """テストのファイル 1 つ（``nodeids`` を与えたらその中のそれらのテストだけ）を別のプロセスで動かす。"""
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider",
                        *(nodeids or [str(path.relative_to(ROOT))])],
                       cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    out = (r.stdout + r.stderr).strip()
    return {"file": path.name, "ok": r.returncode == 0, "counts": _count(out), "seconds": time.time() - t,
            "tail": "\n".join(out.splitlines()[-15:])}


def _split_file(path: Path, parts: int, env: dict[str, str]) -> list[list[str]]:
    """ファイルのテストを ``parts`` 組に分ける（集めたテストの順に 1 つずつ配る）。集められなければ分けない（[]）。"""
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--collect-only",
                        str(path.relative_to(ROOT))],
                       cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    ids = [ln.strip() for ln in r.stdout.splitlines() if "::" in ln and not ln.startswith(" ")]
    if r.returncode != 0 or len(ids) < 2:
        return []
    parts = min(parts, len(ids))
    return [ids[i::parts] for i in range(parts)]


def _check_in_child(p: Path, cfg: dict[str, Any], env: dict[str, str]) -> dict[str, Any]:
    """追加のチェック 1 つを別のプロセスで動かす（``--run-check``。``ctx`` の ``config`` も同じものを渡す）。"""
    t = time.time()
    with tempfile.TemporaryDirectory() as td:
        res, cfg_file = Path(td) / "result.json", Path(td) / "config.json"
        cfg_file.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--run-check", str(p), "--result", str(res),
                            "--config", str(cfg_file)],
                           cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        try:
            out = json.loads(res.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            out = {"ok": False, "summary": "チェックが途中で止まりました",
                   "detail": (r.stdout + r.stderr)[-2000:]}
    out["name"] = p.stem
    out["seconds"] = round(time.time() - t)
    return out


def _synthetic_in_child(env: dict[str, str]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        res = Path(td) / "result.json"
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--run-synthetic", "--result", str(res)],
                           cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        try:
            return json.loads(res.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"name": "synthetic", "ok": False, "summary": "合成データのチェックが途中で止まりました",
                    "detail": (r.stdout + r.stderr)[-2000:], "seconds": 0}


def run_parallel(cfg: dict[str, Any], jobs: int, tests: bool) -> list[dict[str, Any]]:
    """テストのファイル・合成データ・追加のチェックを ``jobs`` 個ずつ別々のプロセスで動かす。

    返す順と中身は 1 つずつ動かしたとき（``run_tests``・``check_synthetic``・``run_extra_checks``）と同じ形。
    """
    env = child_env(jobs)
    prev = load_seconds()
    items: list[tuple[str, Any]] = []
    est: dict[str, float] = {}       # それぞれの見込みの秒数（前回の秒数。ないものは先に始める）
    if tests:
        # pytest が集めるファイル（python_files の既定 test_*.py・*_test.py）と同じもの
        files = sorted({*(ROOT / "tests").rglob("test_*.py"), *(ROOT / "tests").rglob("*_test.py")})
        for p in files:
            key = f"test:{p.name}"
            groups = _split_file(p, math.ceil(prev[key] / SPLIT_S), env) if prev.get(key, 0) > SPLIT_S else []
            if groups:
                for i, g in enumerate(groups):
                    items.append((f"{key}#{i}", (p, g)))
                    est[f"{key}#{i}"] = prev[key] / len(groups)
            else:
                items.append((key, (p, None)))
    items.append(("synthetic", None))
    checks = sorted(CHECKS.glob("check_*.py"))
    items += [(f"check:{p.stem}", p) for p in checks]
    items.sort(key=lambda kv: -est.get(kv[0], prev.get(kv[0], 1e9)))

    def work(key: str, obj: Any) -> Any:
        if key.startswith("test:"):
            return _pytest_file(obj[0], env, obj[1])
        if key == "synthetic":
            return _synthetic_in_child(env)
        return _check_in_child(obj, cfg, env)

    with concurrent.futures.ThreadPoolExecutor(jobs) as ex:
        futs = {k: ex.submit(work, k, o) for k, o in items}
        res = {k: f.result() for k, f in futs.items()}

    steps: list[dict[str, Any]] = []
    seconds: dict[str, float] = {}
    for k, r in res.items():      # 分けたテストのファイルは、ファイルごとに足す
        seconds[k.split("#")[0]] = seconds.get(k.split("#")[0], 0.0) + float(r["seconds"])
    if tests:
        files = [r for k, r in res.items() if k.startswith("test:")]
        counts: dict[str, int] = {}
        for r in files:
            for k, v in r["counts"].items():
                counts[k] = counts.get(k, 0) + v
        bad = [r for r in files if not r["ok"]]
        ok = not bad
        n_bad = counts.get("failed", 0) + counts.get("error", 0) + counts.get("errors", 0)
        summary = f"テスト：{counts.get('passed', 0)} 件通過" + ("" if ok else f"、{max(n_bad, len(bad))} 件失敗")
        slow = max(files, key=lambda r: r["seconds"]) if files else None
        steps.append({"name": "tests", "ok": ok, "summary": summary, "metrics": counts,
                      "seconds": round(sum(r["seconds"] for r in files)),
                      "slowest": f"{slow['file']} {slow['seconds']:.0f} 秒" if slow else "",
                      "detail": "\n\n".join(f"{r['file']}:\n{r['tail']}" for r in bad)[-6000:]})
    steps.append(res["synthetic"])
    steps += [res[f"check:{p.stem}"] for p in checks]
    save_seconds(seconds)
    return steps


def run_tests() -> dict[str, Any]:
    # pyproject.toml の addopts に -q があるので、ここで -q を足すと（-qq）最後の「N passed」の行が出ず、
    # 通過の数がいつも 0 件と出ていた
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider"], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = (r.stdout + r.stderr).strip().splitlines()[-15:]
    counts = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|error|errors|skipped)", "\n".join(tail))}
    ok = r.returncode == 0
    summary = f"テスト：{counts.get('passed', 0)} 件通過" + ("" if ok else f"、{counts.get('failed', 0) + counts.get('error', 0) + counts.get('errors', 0)} 件失敗")
    return {"name": "tests", "ok": ok, "summary": summary, "metrics": counts, "seconds": round(time.time() - t),
            "detail": "\n".join(tail) if not ok else ""}


def synthetic_mape() -> dict[str, float]:
    sys.path.insert(0, str(ROOT))
    from smash_speed.config import load_config
    from smash_speed.validate import synthetic_study

    with tempfile.TemporaryDirectory() as td:
        df = synthetic_study(load_config(), Path(td), n_shots=SYN_SHOTS, fps_list=SYN_FPS, seed=SYN_SEED)
    df = df[df.est_kmh.notna()]
    out = {}
    for m, imp in SYN_KEYS:
        for fps in SYN_FPS:
            g = df[(df.method == m) & (df.impact == imp) & (df.fps == fps)]
            out[f"{m}/{imp}/{fps}fps"] = round(float(((g.est_kmh - g.true_kmh).abs() / g.true_kmh).mean() * 100), 3)
            out[f"{m}/{imp}/{fps}fps/n"] = int(len(g))
    return out


def check_synthetic(update: bool) -> dict[str, Any]:
    t = time.time()
    cur = synthetic_mape()
    if update or not BASELINE.exists():
        BASELINE.write_text(json.dumps({"synthetic_mape": cur, "conditions": {
            "n_shots": SYN_SHOTS, "fps": SYN_FPS, "seed": SYN_SEED}}, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8")
        return {"name": "synthetic", "ok": True, "summary": "合成データ：基準を今の値にしました", "metrics": cur,
                "seconds": round(time.time() - t)}
    base = json.loads(BASELINE.read_text(encoding="utf-8"))["synthetic_mape"]
    worse, parts = [], []
    for k, b in base.items():
        if k.endswith("/n"):
            if cur.get(k, 0) < b:      # 推定できた本数が減った
                worse.append(f"{k[:-2]} の推定できた本数 {b}→{cur.get(k, 0)}")
            continue
        c = cur.get(k)
        parts.append(f"{k} {c}%（基準 {b}%）")
        if c is None or c > b + TOLERANCE_PT:
            worse.append(f"{k} {b}%→{c}%")
    ok = not worse
    return {"name": "synthetic", "ok": ok, "metrics": cur, "seconds": round(time.time() - t),
            "summary": "合成データの初速 MAPE：" + ("、".join(parts) if ok else "悪くなった：" + "、".join(worse))}


def run_check(p: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    t = time.time()
    try:
        spec = importlib.util.spec_from_file_location(p.stem, p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        r = dict(mod.run({"root": ROOT, "config": cfg}))
        r.setdefault("summary", "")
        r["ok"] = bool(r.get("ok"))
    except Exception:  # noqa: BLE001  チェック自体が壊れていたら失敗として扱う
        r = {"ok": False, "summary": "チェックが途中で止まりました", "detail": traceback.format_exc()[-2000:]}
    r["name"] = p.stem
    r["seconds"] = round(time.time() - t)
    return r


def run_extra_checks(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return [run_check(p, cfg) for p in sorted(CHECKS.glob("check_*.py"))]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--out", default=str(STATE / "gate.json"))
    ap.add_argument("--jobs", type=int, default=default_jobs(), help="並べて動かすプロセスの数（1 なら前のとおり 1 つずつ）")
    ap.add_argument("--run-check", help=argparse.SUPPRESS)        # 並べるときの子のプロセス用
    ap.add_argument("--run-synthetic", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--result", help=argparse.SUPPRESS)
    ap.add_argument("--config", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if (sys.stdout.encoding or "").lower() != "utf-8":     # パイプに書くとき（エージェント・run.ps1）も文字化けしないように
        sys.stdout.reconfigure(encoding="utf-8")

    cfg_path = Path(a.config) if a.config else STATE / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    if a.run_check or a.run_synthetic:
        r = run_check(Path(a.run_check), cfg) if a.run_check else check_synthetic(False)
        Path(a.result).write_text(json.dumps(r, ensure_ascii=False, default=str), encoding="utf-8")
        return 0
    tree = worktree_tree()
    t0 = time.time()
    if a.jobs > 1 and not a.update_baseline:
        steps = run_parallel(cfg, a.jobs, tests=not a.skip_tests)
    else:
        steps = [] if a.skip_tests else [run_tests()]
        steps.append(check_synthetic(a.update_baseline))
        steps += run_extra_checks(cfg)

    ok = all(s["ok"] for s in steps) and not a.skip_tests
    for s in steps:
        mark = "飛ばした" if s.get("skipped") else ("OK" if s["ok"] else "NG")
        print(f"[{mark}] {s['name']}: {s['summary']}（{s['seconds']} 秒）")
        if not s["ok"] and s.get("detail"):
            print(s["detail"])
    wall = round(time.time() - t0)
    print("品質チェック：" + ("テストを飛ばしたので判定なし" if a.skip_tests else "通った" if ok else "通らなかった")
          + f"（全体 {wall} 秒、{a.jobs} 個ずつ並べた）")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"ok": ok, "tree": tree, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": a.jobs,
                               "wall_seconds": wall, "steps": steps}, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
