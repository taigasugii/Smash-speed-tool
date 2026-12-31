"""基礎打ちの続いた打ち合いの区切りのチェック（学習したモデルを使わない「ふつうの見つけ方」）。

``check_drill_segments.py`` は学習したモデルの検出だけを見るので、ふつうの見つけ方だけが悪くなる変更に気づけなかった
（JOURNAL 2026-12-31 N22）。同じ動画を、ふつうの見つけ方で保存した検出（``outputs/drills_normal/<動画>/detections.csv``）で区切り、
打球の正解と比べる。打球音と人の枠は、打った側のチェックと同じフォルダのものを使う。

正しく区切れる数が少ないので、正解のある 20 区間（``drill_windows.json``・``drill_fresh_windows.json``・``drill_ends_windows.json``）を全部使う。
基準（``drill_segments_normal_baseline.json``）より、打ち合いかとぎれの再現率か適合率が 0.03 より下がったら失敗にする。
保存したファイルがない動画・打球音の波形（``audio.wav``）がない動画・基準を作ったときと違う動画は飛ばす。1 分ほどで終わる。

保存した検出がないときは、動画ごとに次のように作り、``detections.csv`` を置く::

    .venv\\Scripts\\python.exe -m smash_speed.drill <動画> --baseline-detector --out outputs\\drills_normal\\<動画の名前>

使い方::

    .venv\\Scripts\\python.exe agent\\checks\\check_drill_segments_normal.py                   # チェックだけ
    .venv\\Scripts\\python.exe agent\\checks\\check_drill_segments_normal.py --make-baseline   # 今の結果を基準にする（人が決めたときだけ）
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path(__file__).with_name("drill_segments_normal_baseline.json")
MARGIN = 0.03           # 基準からこれより下がったら失敗
KEYS = ("found/segments", "found/breaks")
LABELS = {"found/segments": "打ち合い", "found/breaks": "とぎれ"}
OUT_DIR = "drills_normal"
EXTRA_TRUTH = ("fresh", "ends")     # 動画ごとの正解に足す区間（``drill_<名前>_hits.csv``・``drill_<名前>_windows.json``）


def _model_check():
    """区切り方・数え方は、学習したモデルのチェックと同じ。"""
    spec = importlib.util.spec_from_file_location("check_drill_segments", Path(__file__).with_name("check_drill_segments.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_truth() -> dict[str, tuple[Any, list[list[float]]]]:
    """動画ごとの打球の正解と区間。``EXTRA_TRUTH`` の区間も合わせる。"""
    import pandas as pd

    from smash_speed.drill import TRUTH_DIR, load_drill_truth

    out = load_drill_truth()
    for tag in EXTRA_TRUTH:
        hits = pd.read_csv(TRUTH_DIR / f"drill_{tag}_hits.csv")
        windows = json.loads((TRUTH_DIR / f"drill_{tag}_windows.json").read_text(encoding="utf-8"))
        for name, w in windows.items():
            truth, ws = out[name]
            more = hits[hits.video == name].copy()
            more["rally"] += 1000 + (0 if truth.empty else float(truth.rally.max()))    # ほかの正解と番号が重ならないように
            out[name] = (pd.concat([truth, more], ignore_index=True), ws + w)
    return out


def find_detections(name: str, cfg: dict[str, Any], root: Path = ROOT) -> Path | None:
    """ふつうの見つけ方の検出。この作業の場所、なければ本体（``main_repo``）から。"""
    for base in [root] + ([Path(cfg["main_repo"])] if cfg.get("main_repo") else []):
        p = base / "outputs" / OUT_DIR / name / "detections.csv"
        if p.exists():
            return p
    return None


def files_hash(detections: Path, folder_hash: str) -> str:
    """使うファイルの中身のハッシュ（改行の形の違いは無視する）。"""
    return hashlib.sha1(folder_hash.encode() + detections.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def rates(counts: list[dict[str, dict[str, int]]]) -> dict[str, float]:
    """動画ごとの数を足して、``KEYS`` ごとの再現率・適合率にする。"""
    out: dict[str, float] = {}
    for key in KEYS:
        tp, fp, fn = (sum(c[key][k] for c in counts) for k in ("tp", "fp", "fn"))
        out[f"{key}/recall"] = tp / max(tp + fn, 1)
        out[f"{key}/precision"] = tp / max(tp + fp, 1)
    return out


def run(ctx: dict[str, Any], make_baseline: bool = False) -> dict[str, Any]:
    root = Path(ctx.get("root", ROOT))
    sys.path.insert(0, str(root))
    cfg = ctx.get("config", {})
    check = _model_check()
    files = check._sides_check()
    base = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
    cur: dict[str, dict[str, Any]] = {}
    skipped: list[str] = []
    for name, (truth, windows) in load_truth().items():
        d, det = files.find_drill_dir(name, cfg, root), find_detections(name, cfg, root)
        if d is None or det is None:
            skipped.append(f"{name}（保存した検出か人の枠がない）")
            continue
        if files.sound_path(d) is None:      # 音色を使わない数字は、基準と条件が違うので比べない
            skipped.append(f"{name}（音がない）")
            continue
        digest = files_hash(det, files.files_hash(d))
        if not make_baseline and name in base and base[name]["files"] != digest:
            skipped.append(f"{name}（検出が基準を作ったときと違う）")
            continue
        size = base.get(name, {}).get("frame_size", [3840, 2160])    # 練習の動画は 4K
        counts = check.analyze_video(d, truth, windows, tuple(size), detections=det)
        cur[name] = {"files": digest, "frame_size": size, "expected": {k: counts[k] for k in KEYS}}
    if make_baseline:
        BASELINE.write_text(json.dumps({**base, **cur}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    names = [n for n in cur if n in base or make_baseline]
    if not names:
        return {"ok": True, "skipped": True, "summary": "基礎打ちの区切り（ふつうの見つけ方）：比べられる動画がないので飛ばしました（"
                + "、".join(skipped or ["基準がない"]) + "）"}
    now = rates([cur[n]["expected"] for n in names])
    ref = rates([(cur if make_baseline else base)[n]["expected"] for n in names])
    ok = all(now[k] >= ref[k] - MARGIN for k in ref)
    summary = (f"基礎打ちの区切り（ふつうの見つけ方、{len(names)} 本。再現率 / 適合率）："
               + "・".join(f"{LABELS[k]} {now[k + '/recall']:.3f} / {now[k + '/precision']:.3f}"
                          f"（基準 {ref[k + '/recall']:.3f} / {ref[k + '/precision']:.3f}）" for k in KEYS)
               + ("、飛ばした：" + "、".join(skipped) if skipped else ""))
    return {"ok": ok, "summary": summary, "metrics": {**now, "videos": {n: cur[n]["expected"] for n in names}}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--make-baseline", action="store_true")
    a = ap.parse_args(argv)
    if (sys.stdout.encoding or "").lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    cfg_path = ROOT / ".agent" / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    r = run({"root": ROOT, "config": cfg}, a.make_baseline)
    for name, c in r.get("metrics", {}).get("videos", {}).items():
        print(name, c)
    print(("OK " if r["ok"] else "NG ") + r["summary"])
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
