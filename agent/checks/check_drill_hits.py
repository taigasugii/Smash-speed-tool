"""基礎打ちの打球のチェック：練習の動画の打球の正解（``agent/truth/IMG_528x_hits.csv``）と、打球を見つけた結果を比べる（G2c）。

動画の全コマの検出は 1 本に 15〜20 分かかるので、保存してある検出（``outputs/drills/<動画>/detections.csv``・``onsets.csv``。
``python -m smash_speed.drill`` の出力）から ``drill.drill_hits`` で打球を見つけ直す。そのため、確かめるのは打球の見つけ方で、
シャトルの検出の変更はここには現れない（検出は ``check_real_hits_model`` が見る）。比べ方は ``drill.score_drill_hits``
（正解のある区間だけ。時刻の差 0.3 秒以内）。

基準（``drill_hits_baseline.json``）より、合計の再現率（画面に写る打球・全部の打球）か適合率が 0.03 より下がったら失敗にする。
保存した検出がない動画・検出が基準を作ったときと違う動画は飛ばす（1 本もなければ「飛ばした」として通す）。数秒で終わる。

使い方::

    .venv\\Scripts\\python.exe agent\\checks\\check_drill_hits.py                   # チェックだけ（区間ごとの数字も出す）
    .venv\\Scripts\\python.exe agent\\checks\\check_drill_hits.py --make-baseline   # 今の結果を基準にする（人が決めたときだけ）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path(__file__).with_name("drill_hits_baseline.json")
MARGIN = 0.03           # 基準からこれより下がったら失敗
COUNTS = ("n_true", "n_found", "tp", "off_true", "off_tp")


def find_drill_dir(name: str, cfg: dict[str, Any], root: Path = ROOT) -> Path | None:
    """保存した検出のあるフォルダ。この作業の場所、なければ本体（``main_repo``）の ``outputs/drills/<動画>``。"""
    bases = [root] + ([Path(cfg["main_repo"])] if cfg.get("main_repo") else [])
    for base in bases:
        d = base / "outputs" / "drills" / name
        if (d / "detections.csv").exists() and (d / "onsets.csv").exists():
            return d
    return None


def detections_hash(d: Path) -> str:
    """検出と打球音の中身のハッシュ（改行の形の違いは無視する）。"""
    h = hashlib.sha1()
    for name in ("detections.csv", "onsets.csv"):
        h.update((d / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def analyze_video(d: Path, truth: Any, windows: list[list[float]], frame_size: tuple[int, int]) -> dict[str, int]:
    """保存した検出から打球を見つけて、正解のある区間の数を足し合わせる。"""
    import numpy as np
    import pandas as pd

    from smash_speed.drill import drill_hits, score_drill_hits
    from smash_speed.video_io import load_wav

    det = pd.read_csv(d / "detections.csv")
    on = pd.read_csv(d / "onsets.csv")
    fps = 1.0 / float(np.median(np.diff(np.unique(det.timestamp.to_numpy(float)))))
    hits = drill_hits(det, fps, list(zip(on.t.astype(float), on.strength.astype(float))), frame_size,
                      sound=load_wav(d / "audio.wav") if (d / "audio.wav").exists() else None)     # 音が残っていれば音色も使う
    total = dict.fromkeys(COUNTS, 0)
    for w in windows:
        r = score_drill_hits(hits, truth, [w])
        for k in COUNTS:
            total[k] += r[k]
    return total


def rates(counts: list[dict[str, int]]) -> dict[str, float]:
    s = {k: sum(c[k] for c in counts) for k in COUNTS}
    ok = s["tp"] + s["off_tp"]
    return {"recall": s["tp"] / max(s["n_true"], 1), "recall_all": ok / max(s["n_true"] + s["off_true"], 1),
            "precision": ok / max(s["n_found"], 1)}


def run(ctx: dict[str, Any], make_baseline: bool = False) -> dict[str, Any]:
    root = Path(ctx.get("root", ROOT))
    sys.path.insert(0, str(root))
    from smash_speed.drill import load_drill_truth

    base = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
    cur: dict[str, dict[str, Any]] = {}
    skipped: list[str] = []
    silent: list[str] = []
    for name, (truth, windows) in load_drill_truth().items():
        d = find_drill_dir(name, ctx.get("config", {}), root)
        if d is None:
            skipped.append(f"{name}（保存した検出がない）")
            continue
        digest = detections_hash(d)
        if not make_baseline and name in base and base[name]["detections"] != digest:
            skipped.append(f"{name}（検出が基準を作ったときと違う）")
            continue
        if not (d / "audio.wav").exists():
            silent.append(name)
        size = base.get(name, {}).get("frame_size", [3840, 2160])    # 練習の動画は 4K
        cur[name] = {"detections": digest, "frame_size": size,
                     "expected": analyze_video(d, truth, windows, tuple(size))}
    if make_baseline:
        BASELINE.write_text(json.dumps({**base, **cur}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    names = [n for n in cur if n in base or make_baseline]
    if not names:
        return {"ok": True, "skipped": True, "summary": "基礎打ちの打球：比べられる動画がないので飛ばしました（"
                + "、".join(skipped or ["基準がない"]) + "）"}
    now = rates([cur[n]["expected"] for n in names])
    ref = rates([(cur if make_baseline else base)[n]["expected"] for n in names])
    ok = all(now[k] >= ref[k] - MARGIN for k in ref)
    silent = [n for n in silent if n in names]
    labels = {"recall": "再現率", "recall_all": "画面の外も含む再現率", "precision": "適合率"}
    summary = (f"基礎打ちの打球（{len(names)} 本）：" + "・".join(f"{v} {now[k]:.3f}（基準 {ref[k]:.3f}）" for k, v in labels.items())
               + ("、飛ばした：" + "、".join(skipped) if skipped else "")
               + ("、音がないので音色を使わずに測った：" + "、".join(silent) if silent else ""))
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
