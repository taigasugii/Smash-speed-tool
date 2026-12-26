"""コートの 2 つの側の呼び名。計算の中の h（x < 0）・o（x > 0）を、カメラから見た「手前・奥」か「左・右」に直す。

レポートの中では「h の側」「o の側」と書いておき、書き出すときに ``rename`` で置きかえる。1 つのレポートは 1 つの動画（1 つのカメラ位置）
なので、呼び名は 1 通りに決まる。コート合わせが読めないときは、そのままにする。画面の呼び名（``shots.js`` の ``side``）と同じ決まり。
"""

from __future__ import annotations

from pathlib import Path


def side_names(camera_xy: tuple[float, float]) -> dict[str, str]:
    """カメラの位置 (x, y) [m]（コートの中心が原点）から、h・o の呼び名。"""
    cx, cy = camera_xy
    if abs(cx) < 2 and abs(cy) > 3:      # コートの真横から撮っている
        h, o = ("左", "右") if cy < 0 else ("右", "左")
    else:
        h, o = ("手前", "奥") if cx < 0 else ("奥", "手前")
    return {"h": h, "o": o}


def rename(html: str, calib: str | Path | None) -> str:
    """HTML の中の h・o の側の呼び名を、コート合わせのカメラ位置から決めた言葉に直す。"""
    from smash_speed.calibration.io import load_calibration

    if not calib:
        return html
    try:
        camera, _ = load_calibration(calib)
        names = side_names(tuple(float(v) for v in camera.center[:2]))
    except (OSError, ValueError, KeyError, TypeError):
        return html
    for s, name in names.items():
        for a, b in ((f"{s} の側", f"{name}の側"), (f">{s} 本数<", f">{name} 本数<"), (f">{s} 初速<", f">{name} 初速<")):
            html = html.replace(a, b)
    return html
