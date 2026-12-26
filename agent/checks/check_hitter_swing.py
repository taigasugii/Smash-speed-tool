"""打つ人の足元のチェック（腕で枠が広がる合成）：打つときに腕の側の辺だけが出て枠の幅も広がる合成で、
足元の推定と本当の足元の距離を測る（S17。``hitter.HitterOptions.swing_fix``）。

``check_hitter`` の合成は枠が幅を変えずに丸ごと横へずれるので、広がった分を戻す直しは効かない（数字は同じ）。
こちらは実動画のように枠が広がる場合で、戻しが効いているかを見る。
手前・奥のどちらかで、距離の中央値か 90% 点が基準を超えたら、または出せなかった打球があったら失敗にする。

使い方::

    .venv\\Scripts\\python.exe agent\\checks\\check_hitter_swing.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SEED, N_SEEDS, FPS = 0, 4, 30.0
# 作った時点の値（30 fps、3 カメラ × 4 本 × 20 秒）：中央値 手前 0.08 m・奥 0.11 m、90% 点 0.16 m・0.17 m
# （戻す前は 0.18 m・0.19 m、0.23 m・0.23 m）。たまたまの違いでは落ちず、戻しが外れたら落ちる基準
MAX_MEDIAN_M = 0.15
MAX_P90_M = 0.22


def run(ctx: dict[str, Any] | None = None) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT))
    from smash_speed.hitter import synthetic_benchmark

    r = synthetic_benchmark(N_SEEDS, FPS, SEED, swing_widen=True)
    bad, parts = [], []
    for side, name in (("h", "手前"), ("o", "奥")):
        m = r[side]
        parts.append(f"{name} 中央値 {m['median_m']:.2f} m・90% 点 {m['p90_m']:.2f} m（{m['n']} 本）")
        if m["median_m"] > MAX_MEDIAN_M:
            bad.append(f"{name}の中央値 {m['median_m']:.2f} m（基準 {MAX_MEDIAN_M} m）")
        if m["p90_m"] > MAX_P90_M:
            bad.append(f"{name}の 90% 点 {m['p90_m']:.2f} m（基準 {MAX_P90_M} m）")
        if m["missed"]:
            bad.append(f"{name}で足元を出せなかった打球 {m['missed']} 本")
    ok = not bad
    summary = ("打つ人の足元（腕で枠が広がる合成、本当の足元との距離）："
               + ("、".join(parts) if ok else "基準を超えた：" + "、".join(bad)))
    return {"ok": ok, "summary": summary, "metrics": r}


if __name__ == "__main__":
    if (sys.stdout.encoding or "").lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    res = run()
    print(("OK " if res["ok"] else "NG ") + res["summary"])
    sys.exit(0 if res["ok"] else 1)
