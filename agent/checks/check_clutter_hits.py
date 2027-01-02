"""実動画に近い条件での打球の見つけ方のチェック：雑音・人・隣のコートを足した合成ラリーで、軌道の絞り込みと打球を測る。

``synth_clutter.hits_benchmark``：コートの角の後ろの低いカメラ（``corner_low``）を 30 fps で、検出の抜け（まとめて抜ける区間・
打つ瞬間に隠れる）、振ったラケット・走る選手の頭、隣のコートのシャトルと打球音、足音などを足した観測から、
``shot_list.shuttle_tracks`` → ``hits.find_hits`` を通す。当てはめはしない（時間がかかるので、初速・種類・ラリーの区切りは
``python -m smash_speed.synth_clutter --bench`` で測って JOURNAL に書く）。

雑音のない横の合成ラリー（``check_hits``）より低い所に基準を置く。今の値より悪くなったことを見つけるためのもので、
良くなったら基準を上げてよい。

使い方::

    .venv\\Scripts\\python.exe agent\\checks\\check_clutter_hits.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CAMERA = "corner_low"
N_SESSIONS, N_RALLIES = 3, 5
SEED = 0
# N5 で軌道の選び方を直した時点の値（再現率 0.781・適合率 0.637・打った側 0.890。3 本の動画・15 ラリー。前は 0.594・0.463・0.868）から、たまたまの数本の違いでは
# 落ちないように余裕をとった基準
# S43 で隣のコートの軌道を選ばなくなり、適合率 0.669 → 0.757 になったので、適合率の基準だけ同じくらいの余裕で上げた
# S45 で重なった軌道の前の終わりを切るようにして 0.805・0.757 → 0.820・0.772 になったので、再現率・適合率の基準を同じくらいの余裕で上げた
# S54 で弱い音と小さな揺れの組を除き、0.820・0.772 → 0.828・0.828 になったので、適合率の基準を同じくらいの余裕で上げた
# S57 でなめらかな飛行の途中の変化と音の組を除き、0.828・0.835 になった（基準は変えていない）
# S63 で軌道に紛れ込んだ離れたラケットの点を除き、0.828・0.835 → 0.875・0.889 になったので、再現率・適合率の基準を同じくらいの余裕で上げた
MIN = {"recall": 0.78, "precision": 0.79, "side_accuracy": 0.80}


def run(ctx: dict[str, Any] | None = None) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT))
    from smash_speed.synth_clutter import hits_benchmark

    r = hits_benchmark(CAMERA, N_SESSIONS, N_RALLIES, 30.0, SEED)
    metrics = {k: round(r[k], 4) for k in ("recall", "precision", "side_accuracy", "shuttle_kept")}
    bad = [f"{k} {r[k]:.3f}（基準 {v}）" for k, v in MIN.items() if r[k] < v]
    ok = not bad
    summary = ("雑音を足した合成ラリーの打球（角の低いカメラ・30fps）：" + (
        f"再現率 {r['recall']:.3f}・適合率 {r['precision']:.3f}・打った側 {r['side_accuracy']:.3f}"
        f"（シャトルの検出が残った割合 {r['shuttle_kept']:.2f}）" if ok else "基準を下回った：" + "、".join(bad)))
    return {"ok": ok, "summary": summary, "metrics": metrics}


if __name__ == "__main__":
    if (sys.stdout.encoding or "").lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    res = run()
    print(("OK " if res["ok"] else "NG ") + res["summary"])
    sys.exit(0 if res["ok"] else 1)
