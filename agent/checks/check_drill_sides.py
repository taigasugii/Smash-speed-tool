"""基礎打ちの打った側のチェック：練習の動画の打球の正解の打った側と、打った側を決めた結果を比べる（G3）。

人の検出は 1 本に数分、シャトルの検出は 15〜20 分かかるので、保存してある検出と人の枠（``outputs/drills/<動画>/``
か ``outputs/drills_g3/<動画>/`` の ``detections.csv``・``onsets.csv``・``people.csv``。
``python -m smash_speed.drill <動画> --people`` の出力）から、
打球を見つけ直して打った側を決め直す。確かめるのは打球の見つけ方と側の決め方で、シャトル・人の検出の変更はここには現れない。

基準（``drill_sides_baseline.json``）より、正解と組めた打球の打った側の正しさか、側が付いた打球の数（正解の数に対する割合）が
0.03 より下がったら失敗にする。保存したファイルがない動画・基準を作ったときと違う動画は飛ばす。数十秒で終わる。

使い方::

    .venv\\Scripts\\python.exe agent\\checks\\check_drill_sides.py                   # チェックだけ
    .venv\\Scripts\\python.exe agent\\checks\\check_drill_sides.py --make-baseline   # 今の結果を基準にする（人が決めたときだけ）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path(__file__).with_name("drill_sides_baseline.json")
MARGIN = 0.03           # 基準からこれより下がったら失敗
FILES = ("detections.csv", "onsets.csv", "people.csv")
COUNTS = ("n_true", "side_n", "side_correct")
OUT_DIRS = ("drills", "drills_g3")    # drills_g3 は G3 の確かめで検出と人の枠をそろえた所


def find_drill_dir(name: str, cfg: dict[str, Any], root: Path = ROOT) -> Path | None:
    """検出と人の枠のそろったフォルダ。この作業の場所、なければ本体（``main_repo``）の ``outputs/<OUT_DIRS>/<動画>``。"""
    bases = [root] + ([Path(cfg["main_repo"])] if cfg.get("main_repo") else [])
    for base in bases:
        for out in OUT_DIRS:
            d = base / "outputs" / out / name
            if all((d / f).exists() for f in FILES):
                return d
    return None


def sound_path(d: Path) -> Path | None:
    """保存してある打球音の波形のファイル。``drills_g3`` には音がないので、同じ動画の ``drills`` も探す。なければ None。"""
    for out in ("", *OUT_DIRS):
        p = (d.parent.parent / out / d.name if out else d) / "audio.wav"
        if p.exists():
            return p
    return None


def saved_sound(d: Path) -> Any:
    """保存してある打球音の波形（音色に使う）。なければ None。"""
    from smash_speed.video_io import load_wav

    p = sound_path(d)
    return load_wav(p) if p else None


def silent_note(silent: list[str]) -> str:
    """音色を使わずに測った動画があるときの、結果の行の断り書き（基準は音色を使った数字なので、条件が違う）。"""
    return "、音がないので音色を使わずに測った：" + "、".join(silent) if silent else ""


def files_hash(d: Path) -> str:
    """使うファイルの中身のハッシュ（改行の形の違いは無視する）。"""
    h = hashlib.sha1()
    for name in FILES:
        h.update((d / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def analyze_video(d: Path, truth: Any, windows: list[list[float]], frame_size: tuple[int, int]) -> dict[str, int]:
    """打球を見つけて打った側を決め、正解のある区間の数を足し合わせる（``n_true`` は画面の外も含む正解の打球の数）。"""
    import numpy as np
    import pandas as pd

    from smash_speed.drill import assign_drill_sides, drill_hits, score_drill_hits

    det = pd.read_csv(d / "detections.csv")
    on = pd.read_csv(d / "onsets.csv")
    fps = 1.0 / float(np.median(np.diff(np.unique(det.timestamp.to_numpy(float)))))
    hits = drill_hits(det, fps, list(zip(on.t.astype(float), on.strength.astype(float))), frame_size,
                      sound=saved_sound(d))
    assign_drill_sides(hits, det, pd.read_csv(d / "people.csv"), *frame_size)
    total = dict.fromkeys(COUNTS, 0)
    for w in windows:
        r = score_drill_hits(hits, truth, [w])
        total["n_true"] += r["n_true"] + r["off_true"]
        total["side_n"] += r["side_n"]
        total["side_correct"] += r["side_correct"]
    return total


def rates(counts: list[dict[str, int]]) -> dict[str, float]:
    s = {k: sum(c[k] for c in counts) for k in COUNTS}
    return {"correct": s["side_correct"] / max(s["side_n"], 1), "covered": s["side_n"] / max(s["n_true"], 1)}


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
            skipped.append(f"{name}（保存した検出と人の枠がない）")
            continue
        digest = files_hash(d)
        if not make_baseline and name in base and base[name]["files"] != digest:
            skipped.append(f"{name}（検出が基準を作ったときと違う）")
            continue
        if sound_path(d) is None:
            silent.append(name)
        size = base.get(name, {}).get("frame_size", [3840, 2160])    # 練習の動画は 4K
        cur[name] = {"files": digest, "frame_size": size,
                     "expected": analyze_video(d, truth, windows, tuple(size))}
    if make_baseline:
        BASELINE.write_text(json.dumps({**base, **cur}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    names = [n for n in cur if n in base or make_baseline]
    if not names:
        return {"ok": True, "skipped": True, "summary": "基礎打ちの打った側：比べられる動画がないので飛ばしました（"
                + "、".join(skipped or ["基準がない"]) + "）"}
    now = rates([cur[n]["expected"] for n in names])
    ref = rates([(cur if make_baseline else base)[n]["expected"] for n in names])
    ok = all(now[k] >= ref[k] - MARGIN for k in ref)
    labels = {"correct": "正しさ", "covered": "側が付いた打球の割合"}
    summary = (f"基礎打ちの打った側（{len(names)} 本）：" + "・".join(f"{v} {now[k]:.3f}（基準 {ref[k]:.3f}）" for k, v in labels.items())
               + ("、飛ばした：" + "、".join(skipped) if skipped else "")
               + silent_note([n for n in silent if n in names]))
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
