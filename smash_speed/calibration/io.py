"""``calibration.json`` の保存と読み込み。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from smash_speed.calibration.solve import CalibrationResult
from smash_speed.camera import Camera
from smash_speed.errors import AnalysisError
from smash_speed.repro import run_metadata
from smash_speed.safe_file import write_text


class CalibrationFileError(AnalysisError, ValueError):
    """コート合わせのファイルが読めないときの例外。"""


def save_calibration(result: CalibrationResult, path: str | Path, video: str | None = None,
                     frame_time_s: float | None = None, extra: dict[str, Any] | None = None,
                     fields: dict[str, Any] | None = None, time_scale: float = 1.0) -> None:
    """推定結果を JSON に保存する。カメラを固定した撮影なら次の動画でも再利用できる。

    ``fields`` は、いちばん外側に足す項目（点のほかに使った手がかりなど。``calib_hints`` が読む）。
    ``frame_time_s`` は合わせたコマの時刻、``time_scale`` はそのときの ``VideoMeta.time_scale``（``frame_time_for`` が読む）。
    """
    data = {
        "camera": result.camera.to_dict(),
        "method": result.method,
        "rmse_px": result.rmse_px,
        "points": [
            {"name": n, "world_m": w.tolist(), "image_px": i.tolist(), "error_px": float(e),
             **({"excluded": True} if n in result.excluded else {}),
             **({"band": True} if n in result.band_names else {})}   # error_px は帯の線からの距離
            for n, w, i, e in zip(result.names, result.world, result.image, result.errors_px)
        ],
        "excluded": list(result.excluded),
        "warnings": result.warnings,
        "video": video,
        "frame_time_s": frame_time_s,
        "time_scale": time_scale,
        "meta": run_metadata(extra),
        **(fields or {}),
    }
    write_text(path, json.dumps(data, ensure_ascii=False, indent=1))


def frame_time_for(data: dict[str, Any], meta: Any) -> float | None:
    """合わせたコマの時刻を、今の動画の時刻で返す。分からなければ None。

    スロー動画の撮影 fps を、合わせた後で入れる（直す）と、同じコマの時刻が変わる。前の版の合わせには、そのときの倍率が
    書かれていないので、スロー動画では使わない。
    """
    t, scale = data.get("frame_time_s"), data.get("time_scale")
    if t is None or (scale is None and meta.time_scale != 1.0):
        return None
    return float(t) if scale is None else float(t) * meta.time_scale / float(scale)


# モデル（エージェント）が作った「仮の合わせ」。人の合わせ（``<保存先>/<動画>_calibration.json``）がないときだけ使う
# （ROADMAP v2 の H3。2026-12-23 に「仮の合わせで進める」と決まった）
AGENT_CALIB_FILE = "calibration_agent.json"
PROVISIONAL_LABEL = "仮の合わせ"


def human_calibration_path(out_root: str | Path, stem: str) -> Path:
    """人が GUI の手順 2 で保存するコート合わせの場所。"""
    return Path(out_root) / f"{stem}_calibration.json"


def agent_calibration_path(out_root: str | Path, stem: str) -> Path:
    """仮の合わせの場所（基礎打ちの解析の出力先 ``<保存先>/drills/<動画>/`` の中）。"""
    return Path(out_root) / "drills" / stem / AGENT_CALIB_FILE


def find_calibration(out_root: str | Path, stem: str) -> tuple[Path | None, bool]:
    """動画のコート合わせを探す。人の合わせを先に使い、なければ仮の合わせを使う。

    Returns:
        (場所, 仮の合わせか)。どちらもなければ (None, False)
    """
    human = human_calibration_path(out_root, stem)
    if human.exists():
        return human, False
    agent = agent_calibration_path(out_root, stem)
    if agent.exists():
        return agent, True
    return None, False


def is_provisional(data: dict[str, Any]) -> bool:
    """保存したコート合わせが仮の合わせか（``provisional`` が真）。"""
    return bool(data.get("provisional"))


def calib_hints(data: dict[str, Any], scale: float = 1.0) -> dict[str, Any]:
    """保存したコート合わせが、点のほかに使った手がかり（点を直して合わせ直すときにも使う）。

    - ``net_band``：ネットの上の帯の上の画像の点 [px]
    - ``principal_point``：画像の中央ではない主点 [px]（画面の端を切ってある動画）

    ``scale`` は、保存した画像の大きさから動画の大きさへの倍率。
    """
    out: dict[str, Any] = {}
    band = (data.get("net_band") or {}).get("image_px")
    if band:
        out["net_band"] = [[float(u) * scale, float(v) * scale] for u, v in band]
    c = data.get("camera") or {}
    if {"cx_px", "cy_px", "width", "height"} <= set(c):
        cx, cy = float(c["cx_px"]), float(c["cy_px"])
        if abs(cx - c["width"] / 2) > 1.0 or abs(cy - c["height"] / 2) > 1.0:
            out["principal_point"] = [cx * scale, cy * scale]
    return out


def accept_provisional(agent: str | Path, human: str | Path, video: str | None = None, overwrite: bool = False) -> Path:
    """仮の合わせを、人が確かめた合わせとして ``human`` に写す（カメラは仮の合わせのまま。元のファイルは残す）。

    人の合わせがもうあるときは、``overwrite`` が真でなければ ``FileExistsError``。
    """
    human = Path(human)
    if human.exists() and not overwrite:
        raise FileExistsError(str(human))
    data = json.loads(Path(agent).read_text(encoding="utf-8"))
    data.pop("label", None)
    data.update(provisional=False, source="agent_accepted", accepted_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    if video:
        data["video"] = video
    write_text(human, json.dumps(data, ensure_ascii=False, indent=1))
    return human


def provisional_fields(calib: str | Path) -> dict[str, Any]:
    """解析の結果（``shot_list.json``・``players.json``）に足す、コート合わせが仮かどうかの項目。"""
    try:
        data = json.loads(Path(calib).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    prov = is_provisional(data) or Path(calib).name == AGENT_CALIB_FILE
    return {"calib_provisional": prov,
            "calib_note": (f"{PROVISIONAL_LABEL}（プログラムが作ったコート合わせ。速さと位置は目安。画面で確かめるか、自分で合わせてから解析し直すと、確かになる）"
                           if prov else None)}


def load_calibration(path: str | Path) -> tuple[Camera, dict[str, Any]]:
    """JSON からカメラと保存内容全体を読み込む。"""
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
        return Camera.from_dict(data["camera"]), data
    except (ValueError, KeyError, TypeError) as e:
        raise CalibrationFileError(f"コート合わせのファイル {Path(path).name} を読めません。",
                                   ["コート合わせ（calibrate）で保存した JSON のファイルかを確かめてください。",
                                    "壊れているときは、コートを合わせ直して保存してください。"]) from e


def load_points(path: str | Path) -> dict[str, tuple[float, float]]:
    """ランドマークの画像座標を JSON（``{"名前": [u, v], ...}``）から読み込む（GUI を使わない場合）。

    ``calibration.json`` を渡した場合は、その ``points`` を読む。
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "points" in data and isinstance(data["points"], list):
        return {p["name"]: tuple(p["image_px"]) for p in data["points"]}
    return {k: (float(v[0]), float(v[1])) for k, v in data.items() if v is not None}


def landmark_table(cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """設定ファイルのランドマーク名 → 実寸座標 [m]。"""
    return {lm["name"]: np.array(lm["xyz"], float) for lm in cfg["landmarks"]}
