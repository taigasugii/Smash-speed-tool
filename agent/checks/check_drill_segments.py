"""基礎打ちの続いた打ち合いの区切りのチェック：練習の動画の打球の正解（``rally`` の列）と、区切った結果を比べる（G4）。

打った側のチェック（``check_drill_sides.py``）と同じ保存した検出と人の枠から、打球を見つけ直して打った側を決め、区切る。
正解の打球の時刻と打った側で区切った数字（区切り方だけ）も出す。確かめるのは打球の見つけ方・側の決め方・区切り方で、
シャトル・人の検出の変更はここには現れない。

基準（``drill_segments_baseline.json``）より、打ち合い（始まりと終わりが ±1 秒）かとぎれの位置の、再現率か適合率が
0.03 より下がったら失敗にする。保存したファイルがない動画・基準を作ったときと違う動画は飛ばす。数十秒で終わる。

使い方::

    .venv\\Scripts\\python.exe agent\\checks\\check_drill_segments.py                   # チェックだけ
    .venv\\Scripts\\python.exe agent\\checks\\check_drill_segments.py --make-baseline   # 今の結果を基準にする（人が決めたときだけ）
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path(__file__).with_name("drill_segments_baseline.json")
MARGIN = 0.03           # 基準からこれより下がったら失敗
KEYS = ("found/segments", "found/breaks", "truth_hits/segments", "truth_hits/breaks")
LABELS = {"found/segments": "打ち合い", "found/breaks": "とぎれ", "truth_hits/segments": "正解の打球で打ち合い",
          "truth_hits/breaks": "正解の打球でとぎれ"}


def _sides_check():
    """保存したファイルの探し方は打った側のチェックと同じ。"""
    spec = importlib.util.spec_from_file_location("check_drill_sides", Path(__file__).with_name("check_drill_sides.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def analyze_video(d: Path, truth: Any, windows: list[list[float]], frame_size: tuple[int, int],
                  detections: Path | None = None) -> dict[str, dict[str, int]]:
    """打球を見つけて打った側を決め、区切って、正解のある区間の数を返す。``detections`` は別のシャトルの検出を使うとき。"""
    import numpy as np
    import pandas as pd

    from smash_speed.drill import assign_drill_sides, drill_hits, score_drill_segments

    det = pd.read_csv(detections or d / "detections.csv")
    on = pd.read_csv(d / "onsets.csv")
    fps = 1.0 / float(np.median(np.diff(np.unique(det.timestamp.to_numpy(float)))))
    hits = drill_hits(det, fps, list(zip(on.t.astype(float), on.strength.astype(float))), frame_size,
                      sound=_sides_check().saved_sound(d))
    assign_drill_sides(hits, det, pd.read_csv(d / "people.csv"), *frame_size)
    return score_drill_segments(hits, det, truth, windows, *frame_size)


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
    from smash_speed.drill import load_drill_truth

    files = _sides_check()
    base = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
    cur: dict[str, dict[str, Any]] = {}
    skipped: list[str] = []
    silent: list[str] = []
    for name, (truth, windows) in load_drill_truth().items():
        d = files.find_drill_dir(name, ctx.get("config", {}), root)
        if d is None:
            skipped.append(f"{name}（保存した検出と人の枠がない）")
            continue
        digest = files.files_hash(d)
        if not make_baseline and name in base and base[name]["files"] != digest:
            skipped.append(f"{name}（検出が基準を作ったときと違う）")
            continue
        if files.sound_path(d) is None:
            silent.append(name)
        size = base.get(name, {}).get("frame_size", [3840, 2160])    # 練習の動画は 4K
        cur[name] = {"files": digest, "frame_size": size,
                     "expected": analyze_video(d, truth, windows, tuple(size))}
    if make_baseline:
        BASELINE.write_text(json.dumps({**base, **cur}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    names = [n for n in cur if n in base or make_baseline]
    if not names:
        return {"ok": True, "skipped": True, "summary": "基礎打ちの区切り：比べられる動画がないので飛ばしました（"
                + "、".join(skipped or ["基準がない"]) + "）"}
    now = rates([cur[n]["expected"] for n in names])
    ref = rates([(cur if make_baseline else base)[n]["expected"] for n in names])
    ok = all(now[k] >= ref[k] - MARGIN for k in ref)
    summary = (f"基礎打ちの区切り（{len(names)} 本。再現率 / 適合率）："
               + "・".join(f"{LABELS[k]} {now[k + '/recall']:.3f} / {now[k + '/precision']:.3f}"
                          f"（基準 {ref[k + '/recall']:.3f} / {ref[k + '/precision']:.3f}）" for k in KEYS)
               + ("、飛ばした：" + "、".join(skipped) if skipped else "")
               + files.silent_note([n for n in silent if n in names]))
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
