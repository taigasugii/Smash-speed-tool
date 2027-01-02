"""動画 1 本のすべてのショットを、種類・初速つきで一覧にする（ROADMAP B5 の解析の部分）。

1. 動画全体を 1 回だけ縮小して読み、シャトルを検出する（``detection.baseline``。1 コマ 1 点）。
   学習したモデル（``tracknet``）か、外の検出 CSV（``detections``）を代わりに使うこともできる（F1b）。
   コマンドでは、設定の ``detection.shot_list_model`` が置いてあればそれを使う（F1c。``choose_tracknet``）。
2. 打球音（音声があれば）と軌道の向きの変化から、すべての打球の時刻と打った側を出す（``hits.find_hits``）。
   向きの変化がなく捨てた打球音は、3 の当てはめが合わないショットの中にあれば確かめ直す（``_hidden_hits``）。
   音のある動画で、打球音のない向きの変化だけの打球は、前後が 1 本の飛行として合えば外す（``_quiet_breaks``）。
3. 打球の間隔で組に分け、組ごとに軌道と初速を当てはめる（``shot_fit.fit_shots``）。ほかの組の検出が
   混ざらないよう、組の前後で検出を切り分ける。``joint_fit=True`` なら、その後に組の中のショットをつないで
   まとめて当てはめ直し、長いショットからシャトルの終端速度も求める（``rally_fit.fit_rallies``）。
   打った後のシャトルが見えず初速の出ないショットは、前後のショットからつないで推定する（``bridge_unseen``。確かさは低め）。
4. 打球の間隔・シャトルの着地・シャトルが飛んでいるかから、ラリーに区切る（``rallies.split_rallies``）。
5. 軌道から種類を決める（``shot_types.classify_shots``。ラリーの最初のショットは、サーブらしければサーブ）。
6. 選手の位置も出すとき（``players=True``）は、選手の動きで短いラリーを確かめ、ラリーの間に拾って返した・
   となりのコートのシャトルをラリーから外す（``rallies_with_players``）。

結果は ``<出力先>/`` に書き出す。

- ``shots.csv``・``rallies.csv``：ショットとラリー（``shots`` の形）
- ``detections.csv``：全コマのシャトルの検出（GUI で場面に軌道を重ねる・解析し直すのに使う）
- ``shot_list.json``：動画・キャリブレーション・打球の見つけ方・種類ごとの本数と速さなど（GUI が読む）
- ``stats.json``・``landing.svg``：ラリーの統計と、着地点の分布図（``rally_stats``）
- ``report.html``：統計をまとめた 1 枚のページ（``rally_report``。スマホでも見られる）
- ``players.csv``・``people.csv``・``players_preview.jpg``・``players.json``：選手の位置（``players=True`` のときだけ。``players``）。
  このときは ``shots.csv`` の ``hitter_x_m``・``hitter_y_m`` に打つ人の足元も入れ（``hitter.attach_hitters``）、
  当てはめの前に出して打点の手がかりにもする（``hitter_prior``。``shot_fit.fit_shots`` の ``hitter_xy``）
- ``movement.json``・``movement.csv``・``movement.svg``：選手の移動距離・速さ・いた場所（同じく ``players=True`` のとき。``movement``）
- ``footwork.csv``・``footwork.json``：ショットごとのフットワーク（スプリットステップ・反応・移動・準備・戻り・ジャンプ）と
  出来の目安の点数（``footwork=True`` のとき。選手の位置も出す。``footwork``）
- ``doubles.json``・``formation.csv``：ダブルスのまとめ（誰が打ったか・陣形・ローテーション・2 人の間）と、コマごとの陣形
  （``players=True`` で、1 側に 2 人の選手がいたときだけ。``doubles``）。このときは ``shots.csv`` の ``hitter_id``（P1〜P4）・
  ``hitter_conf``・``formation``・``opp_formation`` も入れる

``python -m smash_speed.shot_list <動画> --calib <calibration.json> --out <出力先>`` で動かす。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import pandas as pd

from smash_speed import events
from smash_speed.calibration.io import load_calibration, provisional_fields
from smash_speed.camera import Camera
from smash_speed.camera_shift import check_camera
from smash_speed.detection.baseline import BaselineParams, detect_frames
from smash_speed.errors import AnalysisError
from smash_speed.doubles import assign_doubles, doubles_brief, pair_sides, prefit_feet, write_doubles
from smash_speed.hitter import attach_hitters, hitter_at
from smash_speed.hits import Hit, assign_sides, find_hits, player_reach, unused_onsets
from smash_speed.physics import MPS_TO_KMH, FitOptions, PhysicsParams
from smash_speed.players import PLAYERS_FILE, PLAYERS_INFO_FILE, PlayerOptions, analyze_players
from smash_speed.rallies import RallyOptions, split_rallies
from smash_speed.rally_report import write_report
from smash_speed.rally_stats import write_stats
from smash_speed.repro import run_metadata
from smash_speed.rally_fit import JointOptions, fit_rallies
from smash_speed.fit_batch import fit_memo, gate_session
from smash_speed.shot_fit import (PoolStalled, ShotFit, ShotPriors, _parallel_map, _state_at, abandon_pool, fit_shots,
                                  iter_done, joint_job, pool_active, pool_executor, resolve_backend, shot_fits_to_shots,
                                  worker_env, worker_pool)
from smash_speed.speed_range import is_reliable, possible_hit, reliable
from smash_speed.shot_types import classify_shots
from smash_speed.shots import (RALLIES_FILE, SHOT_TYPE_LABELS, SHOT_TYPES, SHOTS_FILE, Rally, Shot, write_rallies,
                               side_of, write_shots)
from smash_speed.slow_motion import camera_px_per_m, camera_px_per_m_up, warn_if_slow
from smash_speed.video_io import VideoMeta, check_video, extract_audio, load_wav, probe

SHOT_LIST_FILE = "shot_list.json"
DETECTIONS_FILE = "detections.csv"
# 学習したモデルで探して、シャトルがほとんど見つからなかったときに、すること（今の検出なら見つかることがある）
TRY_BASELINE_HINT = "「練習させた見つけ方でシャトルを探す」の印を外して、もう一度解析してください（見つかることがあります）。"
TRACKNET_DIR = "tracknet"         # 学習したモデルの検出の作業場所（``<出力先>/tracknet/detections.csv``）
TRACKNET_THRESHOLD = 0.25         # 学習したモデルの熱の地図の閾値（F1b：打球の見つけ方で 0.25 が良い）
BATCH_RALLIES = 8                 # 当てはめをまとめて解くとき（``fit_backend="batch"``）に、1 つのプロセスで同時に進めるラリーの数
BATCH_PROCESSES = 4               # 同・ラリーを分けて進めるプロセスの数


@dataclass
class ShotListOptions:
    video: Path
    calib: Path
    out_dir: Path
    capture_fps: float | None = None
    start_s: float | None = None
    end_s: float | None = None
    roi: list[float] | None = None    # 検出する範囲 [x0, y0, x1, y1]（元解像度 px）
    audio: Path | None = None         # 別の音声ファイル（動画の時刻と同じ時刻の WAV）
    use_audio: bool = True            # 偽なら打球音を使わない（軌道だけで打球を見つける）
    rally_gap_s: float = 3.0          # 打球の間がこれより空き、シャトルが飛んでいなければ別のラリー [s]
    n_tracks: int | None = None       # 検出で残す軌道の数の上限（None なら全部。実動画では 20 秒で 1000 本ほど）
    filter_tracks: bool = True        # シャトルらしい軌道だけを残す（``shuttle_tracks``）
    workers: int | None = None        # 当てはめを並べて動かすプロセスの数（None なら CPU の数 − 1、16 まで）
    players: bool = False             # 選手の位置も出す（``players.analyze_players``。人の検出のモデルを使うので遅くなる）
    player_options: PlayerOptions | None = None
    doubles: str = "auto"             # auto：両側とも 2 人の選手がいるときだけダブルス（そうでなければ今までどおり 1 側 1 人）
                                      # on：2 人いる側は 2 人とも追う（片側だけ 2 人の練習もこれ）| off：いつも 1 側 1 人
    hitter_prior: bool = True         # 選手の位置があれば、打つ人の足元を打点の手がかりにする（``fit_shots`` の ``hitter_xy``）
    hit_players: bool = True          # 選手の位置があれば、打球を見つけるのにも使う（``find_hits`` の ``players``。
                                      # どちらの選手にも届かない所の打球を捨て、近い方を打った側にする）
    drill_hits: str = "auto"          # 打球を基礎打ちの見つけ方（``drill.drill_hits``）で探すか。auto：練習の種類が分かっている動画
                                      # だけ（``drill.drill_kind_for``）| on | off。打球音がない・手がかりが少ないときは今までどおり
    detections: Path | None = None    # 自前の検出の代わりに使う検出 CSV（``tracknet_train detect`` の出力など。
                                      # 列 frame, x_px, y_px, visible[, track_id]。時刻はコマの番号から付け直す）
    tracknet: Path | None = None      # 学習したモデル（``tracknet_train`` の model.pt）。あればこれで全コマを検出し
                                      # （``tracknet_train.detect_video``。torch は ``.venv-train``）、自前の検出の代わりに使う
    tracknet_threshold: float = TRACKNET_THRESHOLD
    tracknet_fallback: bool = False   # 真なら、学習したモデルで検出できなかったとき（torch が動かないなど）今の検出に戻す
                                      # （設定の既定のモデルを使うとき。``default_tracknet``）
    joint_fit: bool = False           # ラリーの中のショットをつないでまとめて当てはめ直す（``rally_fit``。打点・打った時刻を
                                      # となりのショットと合わせ、長いショットからシャトルの終端速度も求める）
    joint_options: JointOptions | None = None
    footwork: bool = False            # ショットごとのフットワークと出来の目安も出す（``footwork``。選手の位置も出す）
    priors: ShotPriors | None = None  # 打点・飛行の目安の選び方（``shot_fit.ShotPriors``。None なら既定：サーブの打点の高さの
                                      # 上限だけ。サーブの深さ・次の打つ人の足元は選べる機能）
    fit_backend: str = "auto"         # 当てはめの計算の仕方（``shot_fit.run_fits``）："cpu"（1 つずつプロセスで並べる）、
                                      # "batch"（段階ごとにまとめて解く。ROADMAP F3e）、"auto"（batch が使えれば batch）


# =============================================================================
# 検出と打球音
# =============================================================================
def _with_progress(frames: Iterator[tuple[int, float, np.ndarray]], n_total: int,
                   progress: Callable[[str], None], every: float = 0.1) -> Iterator[tuple[int, float, np.ndarray]]:
    """コマを読みながら、1 割ごとに進み具合を知らせる。"""
    step = max(1, int(n_total * every))
    for k, item in enumerate(frames, 1):
        if k % step == 0:
            progress(f"[進行] シャトルを検出中 {min(100, round(100 * k / n_total))}%")
        yield item


def detect_all(meta: VideoMeta, cfg: dict[str, Any], start_s: float | None = None, end_s: float | None = None,
               roi: list[float] | None = None, n_tracks: int | None = None, exclusive: bool = True,
               progress: Callable[[str], None] = print) -> pd.DataFrame:
    """動画の区間の全コマでシャトルを検出する（座標は元の解像度）。

    ``exclusive`` が真なら 1 コマ 1 点（スコアの高い軌道を優先）。偽なら重なった軌道もすべて残す
    （``shuttle_tracks`` で絞り込んでから 1 コマ 1 点にする）。
    """
    from smash_speed.batch import stream_gray

    p = BaselineParams.from_config(cfg)
    if roi:
        p.roi = list(roi)
    scale = min(1.0, p.process_width / meta.width)
    ts = meta.timestamps
    lo = 0.0 if start_s is None else start_s
    hi = float(ts[-1]) if end_s is None else end_s
    n_total = max(1, int(np.sum((ts >= lo) & (ts <= hi))))
    frames = stream_gray(meta, int(round(meta.width * scale)), cfg, start_s, end_s)
    return detect_frames(_with_progress(frames, n_total, progress), scale, p, n_tracks=n_tracks, exclusive=exclusive)


def load_detections(path: Path, meta: VideoMeta, start_s: float | None = None, end_s: float | None = None
                    ) -> pd.DataFrame:
    """外の検出 CSV を、``detect_all(exclusive=False)`` と同じ形（列 ``frame, timestamp, x_px, y_px, visible,
    confidence, track_id``）にして、区間で切る。

    時刻はコマの番号から付け直す（``tracknet_train`` は撮影の fps を知らないので、スロー動画では時刻が違う）。
    ``track_id`` がなければ、見えている点を 1 本の軌道にする。
    """
    det = pd.read_csv(path)
    missing = {"frame", "x_px", "y_px", "visible"} - set(det.columns)
    if missing:
        raise AnalysisError(f"検出のファイル {Path(path).name} に列 {', '.join(sorted(missing))} がありません。",
                            ["学習したモデルの検出（tracknet_train detect）の detections.csv を選んでください。"])
    ts = meta.timestamps
    det = det[(det.frame >= 0) & (det.frame < len(ts))].copy()
    det["frame"] = det.frame.astype(int)
    det["timestamp"] = ts[det.frame.to_numpy()]
    det["visible"] = det.visible.fillna(0).astype(int)
    if "confidence" not in det:
        det["confidence"] = det.visible.astype(float)
    if "track_id" not in det:
        det["track_id"] = np.where(det.visible > 0, 0, -1)
    det["track_id"] = det.track_id.fillna(-1).astype(int)
    lo = -np.inf if start_s is None else start_s
    hi = np.inf if end_s is None else end_s
    det = det[(det.timestamp >= lo - 1e-6) & (det.timestamp <= hi + 1e-6)]
    cols = ["frame", "timestamp", "x_px", "y_px", "visible", "confidence", "track_id"]
    return det[cols + [c for c in det.columns if c not in cols]].sort_values("frame", kind="stable"
                                                                             ).reset_index(drop=True)


def default_tracknet(cfg: dict[str, Any]) -> Path | None:
    """設定の ``detection.shot_list_model``（F1c。相対パスはこのリポジトリから）が置いてあり、熱の地図を作れれば
    （torch の入った Python（``.venv-train``）か、隣の ``.onnx`` と onnxruntime。``tracknet_train.predict_backend``）
    そのパス。どちらかがなければ None（今の検出で探す）。"""
    from smash_speed.config import PROJECT_ROOT
    from smash_speed.train.tracknet_train import can_predict

    p = (cfg.get("detection") or {}).get("shot_list_model")
    if not p:
        return None
    p = Path(p) if Path(p).is_absolute() else PROJECT_ROOT / p
    return p if p.exists() and can_predict(p) else None


def tracknet_hint(cfg: dict[str, Any]) -> str | None:
    """設定の既定のモデル（``detection.shot_list_model``）のファイルはあるのに、この PC では熱の地図を作れないとき
    （torch も ``.venv-train`` も隣の ``.onnx`` もない。K1）、ONNX に書き出して使えるようにする手順の文。ほかは None。"""
    from smash_speed.config import PROJECT_ROOT
    from smash_speed.train.tracknet_train import can_predict, onnx_for

    p = (cfg.get("detection") or {}).get("shot_list_model")
    if not p:
        return None
    p = Path(p) if Path(p).is_absolute() else PROJECT_ROOT / p
    if not p.exists() or can_predict(p):
        return None
    try:
        rel = p.relative_to(PROJECT_ROOT)
    except ValueError:
        rel = p
    onnx = onnx_for(rel)
    return (f"練習させた見つけ方（{p.name}）は、この PC ではまだ使えません。{onnx.name} を作ると使えるようになります："
            f"torch の入った .venv-train で「.venv-train\\Scripts\\python.exe -m smash_speed.train.onnx_export {rel}」を"
            f"一度だけ動かすか、ほかの PC で作った {onnx.name} を {onnx.parent} に置いてください（docs/gpu.md）。")


def choose_tracknet(tracknet: Path | None, detections: Path | None, baseline: bool, cfg: dict[str, Any]
                    ) -> tuple[Path | None, bool]:
    """コマンドの引数から、使う学習したモデルと、失敗したら今の検出に戻すか（``tracknet_fallback``）を決める。

    モデルか検出 CSV を指定したらそれ、``baseline``（``--baseline-detector``）なら今の検出、どちらでもなければ
    設定の既定のモデル（``default_tracknet``。失敗したら今の検出に戻す）。
    """
    if tracknet is not None or detections is not None or baseline:
        return tracknet, False
    p = default_tracknet(cfg)
    return p, p is not None


def _tracknet_backend(tracknet: Path | None) -> str | None:
    """学習したモデルの熱の地図を作ったもの（torch / onnx / train-env。``tracknet_train.predict_backend``）。"""
    if tracknet is None:
        return None
    from smash_speed.train.tracknet_train import predict_backend

    return predict_backend(tracknet)


def tracknet_detections(o: ShotListOptions, out: Path, progress: Callable[[str], None] = print) -> Path:
    """学習したモデル（``o.tracknet``）で区間の全コマを検出し、``<出力先>/tracknet/detections.csv`` のパスを返す。"""
    from smash_speed.train.tracknet_train import detect_video

    if not Path(o.tracknet).exists():
        raise AnalysisError(f"学習したモデル {o.tracknet} が見つかりません。",
                            ["docs/gpu.md の「エージェントの正解での学習」の手順で作った model.pt を選んでください。"])
    progress("[進行] 学習したモデルでシャトルを検出しています")
    d = out / TRACKNET_DIR
    detect_video(o.video, o.tracknet, d, o.start_s, o.end_s, o.tracknet_threshold,
                 progress=lambda m: progress(f"[進行] {m}"))
    return d / "detections.csv"


# =============================================================================
# シャトルらしい軌道の絞り込み
# =============================================================================
@dataclass
class TrackFilter:
    """シャトルらしい軌道を残す条件（実動画では、選手・ラケット・ほかのコートの人の動きも軌道になる）。

    速さ・広がりは画像の幅を単位にする（解像度によらない）。「コートの空間」は、コートの外側の線から
    ``margin_m`` だけ広げた範囲の、床から ``max_height_m`` までの箱。
    """

    min_points: int = 5               # 軌道の点の数
    min_duration_s: float = 0.13      # 軌道の長さ [s]
    max_image_speed: float = 1.2      # 画像の上の速さ（1 コマごとの移動の中央値）の上限 [画像の幅/s]。
                                      # 超えるものは、別々の物の間を飛び移った軌道（実動画で 1.5〜6）
    min_extent: float = 0.03          # 軌道の点の広がり（外接する四角の対角線）[画像の幅]。止まっている物を落とす
    min_image_speed: float = 0.1      # 画像の上の速さ（1 コマごとの移動の中央値）の下限 [画像の幅/s]。ゆっくり動く物
                                      # （手に持って歩くシャトル・人の動き。IMG_4397 の 97〜99.5 s で 0.07〜0.08）を落とす。
                                      # 飛んでいるシャトルは、ゆっくり落ちる軌道でも 0.15 ほど以上（練習の動画 3 本と IMG_4397）
    min_image_speed_sound: float = 0.085  # 打球音のすぐ後に始まる軌道の下限（``track_pick.pick_tracks`` だけで使う）。
                                      # 遠くから横に撮ったネット前のショットは 0.093〜0.098（合成の横のカメラ。S35）
    # ``max_image_speed`` を超えても、なめらかに動き（1 コマごとの速度の変わり方の中央値が速さの中央値の ``max_jerk`` 倍以下）、
    # コートの空間のいちばん奥にあるとしたときの速さが ``max_fast_speed_mps`` 以下の軌道は、``track_pick.pick_tracks`` の候補にする（S48）。
    # 近くから横に撮るとスマッシュ・その返球は 1.2〜2.3 になる（合成の横の近く 30 fps。なめらかさ 0.1〜0.4、速さ 25〜53 m/s）。
    # 実動画で飛び移った軌道（IMG_4397）もなめらかなことがあるが、速さは 100〜230 m/s。点が ``min_fast_points`` より少ないと
    # なめらかさがあてにならない（実動画の 5 点の軌道 2 本が打球のない所で選ばれ、見つけすぎが増えた）
    max_jerk: float = 0.5
    max_fast_speed_mps: float = 60.0
    min_fast_points: int = 6
    min_fast_duration_s: float = 0.13  # 速い軌道の長さの下限 [s]
    # 30 fps で 0.13 秒未満しか写らない速いスマッシュ（4〜5 点）も、選んだ軌道のすぐ後に続くときだけ使う
    # （``keep_if_short_fast``。``track_pick.pick_tracks`` で前の軌道とのつながりを見る。S52）。
    # 実動画の 4〜5 点の速い軌道はほとんどがシャトルでなく、1 本ずつ候補にすると見つけすぎが増えた（適合率 0.928 → 0.767）
    min_short_fast_points: int = 4
    max_short_jerk: float = 0.3
    # 遅さ（画像の上の速さ・広がり・速さの上限）だけで落ちた軌道のうち、この下限までのものは、``track_pick.pick_tracks`` で
    # シャトルらしさが高いときだけ候補にする（遠くの奥へ高く上げた球。雑音を足した合成の角の低いカメラで 0.075〜0.084・
    # 2.9〜3.4 m/s・広がり 0.03 前後。S74）
    slow_image_speed: float = 0.065
    slow_speed_mps: float = 2.2
    slow_extent: float = 0.025
    min_inside: float = 0.8           # 視線がコートの空間を通る点の割合
    min_speed_mps: float = 3.0        # コートの空間のいちばん奥にあるとしたときの速さの上限 [m/s] がこれより遅い
                                      # 軌道を落とす（人の歩き・手足の動き。飛んでいるシャトルは頂点の近くでも 3 m/s 以上）
    margin_m: tuple[float, float] = (2.0, 1.5)  # コートの空間の、長さ方向・幅方向の広げ幅 [m]
    max_height_m: float = 12.0
    # 残った軌道どうしが同じ時間に重なったら（隣のコートのシャトルなど）、重ならない組で点の数の合計が
    # 最も多いものを選ぶ（``select_tracks``）
    max_overlap_s: float = 0.07       # これまでの重なりは、同じシャトルの続きとして許す [s]
    edge_margin: float = 0.02         # 画面の左右の端とみなす幅 [画像の幅]
    edge_start_weight: float = 0.5    # 画面の左右の端から始まった軌道の点の重み（ラリーのシャトルは打点か画面の上から
                                      # 入ってくる。左右の端から入ってくるのは、ほとんど隣のコートのシャトル）


def court_depth_range(camera: Camera, uv: np.ndarray, cfg: dict[str, Any], flt: TrackFilter
                      ) -> tuple[np.ndarray, np.ndarray]:
    """画像の点の視線がコートの空間を通る区間（カメラからの距離 [m] の始まりと終わり）。通らなければ 始まり ≥ 終わり。"""
    c = cfg.get("court", {})
    half = (c.get("half_length_m", 6.7) + flt.margin_m[0], c.get("half_width_doubles_m", 3.05) + flt.margin_m[1])
    o, d = camera.rays(np.asarray(uv, float).reshape(-1, 2))
    lo, hi = np.zeros(len(d)), np.full(len(d), 1e3)
    for ax, a, b in ((0, -half[0], half[0]), (1, -half[1], half[1]), (2, 0.0, flt.max_height_m)):
        dd = np.where(np.abs(d[:, ax]) < 1e-12, 1e-12, d[:, ax])
        s1, s2 = (a - o[ax]) / dd, (b - o[ax]) / dd
        lo, hi = np.maximum(lo, np.minimum(s1, s2)), np.minimum(hi, np.maximum(s1, s2))
    return lo, hi


def track_table(det: pd.DataFrame, camera: Camera, cfg: dict[str, Any], flt: TrackFilter | None = None
                ) -> pd.DataFrame:
    """軌道ごとの手がかり（点の数・長さ・画像の上の速さと広がり・コートの空間を通る割合・速さの上限）。"""
    flt = flt or TrackFilter()
    W, f = float(camera.width), float(camera.K[0, 0])
    rows = []
    vis = det[(det.visible > 0) & det.x_px.notna()]
    for tid, g in vis.groupby("track_id"):
        g = g.sort_values("timestamp")
        t, uv = g.timestamp.to_numpy(float), g[["x_px", "y_px"]].to_numpy(float)
        lo, hi = court_depth_range(camera, uv, cfg, flt)
        inside = hi > lo
        speed = v_max = 0.0
        jerk = np.inf
        if len(t) >= 2:
            vel = np.diff(uv, axis=0) / np.maximum(np.diff(t), 1e-9)[:, None]
            step = np.linalg.norm(vel, axis=1)
            speed = float(np.median(step)) / W
            if len(t) >= 3 and speed > 0:
                jerk = float(np.median(np.linalg.norm(np.diff(vel, axis=0), axis=1)) / np.median(step))
            far = np.where(inside, hi, np.nan)
            if inside.any():
                # 隣り合う 2 点のどちらかがコートの空間にあれば、その奥の端までの距離で角速度を速さにする
                v_max = float(np.nanmedian(step / f * np.fmax(far[1:], far[:-1])))
        u0 = float(uv[0, 0]) / W
        rows.append({"track_id": int(tid), "n": len(t), "t_start": float(t[0]), "t_end": float(t[-1]),
                     "duration_s": float(t[-1] - t[0]), "image_speed": speed,
                     "extent": float(np.linalg.norm(uv.max(0) - uv.min(0))) / W, "inside": float(inside.mean()),
                     "speed_max_mps": v_max, "edge_start": bool(min(u0, 1.0 - u0) < flt.edge_margin), "jerk": jerk})
    tab = pd.DataFrame(rows, columns=["track_id", "n", "t_start", "t_end", "duration_s", "image_speed", "extent",
                                      "inside", "speed_max_mps", "edge_start", "jerk"])
    space = (tab.extent >= flt.min_extent) & (tab.inside >= flt.min_inside) & (tab.speed_max_mps >= flt.min_speed_mps)
    base = (tab.n >= flt.min_points) & (tab.duration_s >= flt.min_duration_s) & space
    other = base & (tab.image_speed <= flt.max_image_speed)
    tab["keep"] = other & (tab.image_speed >= flt.min_image_speed)
    # 遅いだけで落ちた軌道のうち、打球音の後に始まれば残してよいもの（``track_pick.pick_tracks`` で音を見て決める）
    tab["keep_if_sound"] = other & ~tab.keep & (tab.image_speed >= flt.min_image_speed_sound)
    # 遅さだけで落ちた軌道（``track_pick.pick_tracks`` で、らしさが高いときだけ候補にする）
    slow = ((tab.n >= flt.min_points) & (tab.duration_s >= flt.min_duration_s) & (tab.inside >= flt.min_inside)
            & (tab.image_speed <= flt.max_image_speed) & (tab.image_speed >= flt.slow_image_speed)
            & (tab.speed_max_mps >= flt.slow_speed_mps) & (tab.extent >= flt.slow_extent))
    tab["keep_if_slow"] = slow & ~tab.keep & ~tab.keep_if_sound
    # 画面の上で速いだけで落ちた軌道のうち、なめらかで、シャトルの出せる速さのもの（``track_pick.pick_tracks`` の候補）
    fast = (space & (tab.image_speed > flt.max_image_speed) & (tab.jerk <= flt.max_jerk)
            & (tab.speed_max_mps <= flt.max_fast_speed_mps))
    tab["keep_if_fast"] = fast & (tab.n >= flt.min_fast_points) & (tab.duration_s >= flt.min_fast_duration_s)
    # 点の少ない速い軌道（前の軌道のすぐ後に続くときだけ ``track_pick.pick_tracks`` の候補にする）
    tab["keep_if_short_fast"] = (fast & ~tab.keep_if_fast & (tab.n >= flt.min_short_fast_points)
                                 & (tab.jerk <= flt.max_short_jerk))
    return tab


def select_tracks(tab: pd.DataFrame, flt: TrackFilter | None = None) -> pd.Series:
    """``keep`` の軌道から、同じ時間に重ならない組で、点の数（左右の端から始まった軌道は軽くする）の合計が
    最も多いものを選ぶ（重み付きの区間スケジューリング）。``tab`` と同じ並びの真偽の列を返す。

    確からしさの高い方を 1 コマずつ選ぶと、隣のコートのシャトルの軌道が、打球の前後のラリーのシャトルの点を
    数コマだけ奪い、打球の時刻と打った側を間違える（IMG_4397 の 82.1・94.9 s のスマッシュ）。
    """
    flt = flt or TrackFilter()
    out = pd.Series(False, index=tab.index)
    k = tab[tab.keep].sort_values(["t_end", "t_start"], kind="stable")
    if k.empty:
        return out
    t0, t1 = k.t_start.to_numpy(float), k.t_end.to_numpy(float)
    w = k.n.to_numpy(float) * np.where(k.edge_start.to_numpy(bool), flt.edge_start_weight, 1.0)
    # prev[j]：j の前に置ける（終わりが j の始まり + 許す重なり 以下の）最後の軌道の番号 + 1
    prev = np.searchsorted(t1, t0 + flt.max_overlap_s + 1e-9, side="right")
    best = np.zeros(len(k) + 1)
    for j in range(len(k)):
        best[j + 1] = max(best[j], w[j] + best[min(prev[j], j)])
    j = len(k)
    while j > 0:
        if best[j] == best[j - 1]:
            j -= 1
            continue
        out[k.index[j - 1]] = True
        j = min(prev[j - 1], j - 1)
    return out


def one_per_frame(det: pd.DataFrame, keep: pd.Series | None = None) -> pd.DataFrame:
    """1 コマ 1 点にする（確からしさ ``confidence`` の高い軌道を優先）。

    ``keep`` があれば、その行の点だけを使う。点のないコマは見えないコマとして残す。
    """
    frames = det[["frame", "timestamp"]].drop_duplicates("frame")
    vis = det[(det.visible > 0) & (True if keep is None else keep)].sort_values(["frame", "confidence"], ascending=[True, False], kind="stable")
    vis = vis.drop_duplicates("frame").drop(columns="timestamp")
    out = frames.merge(vis, on="frame", how="left")
    out["visible"] = out["visible"].fillna(0).astype(int)
    out["confidence"] = out["confidence"].fillna(0.0)
    out["track_id"] = out["track_id"].fillna(-1).astype(int)
    return out.sort_values("frame", kind="stable").reset_index(drop=True)[det.columns]


def shuttle_tracks(det: pd.DataFrame, camera: Camera, cfg: dict[str, Any], flt: TrackFilter | None = None,
                   pick: bool = False, onsets: list[tuple[float, float]] | None = None
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """重なった軌道を含む検出から、シャトルらしい軌道だけを残し（``track_table``）、同じ時間に重なったものから
    選んで（``select_tracks``）1 コマ 1 点にする。

    ``pick`` なら、点の数でなく「このコートのシャトルらしさ」で選ぶ（``track_pick.pick_tracks``。``onsets`` は打球音の候補）。
    人・ラケット・隣のコートも軌道になる、学習していない検出（``detect_all``）で使う。

    Returns:
        (絞り込んだ検出, ``track_table`` の表。列 ``selected`` は選んだ軌道)
    """
    tab = track_table(det, camera, cfg, flt)
    if pick:
        from smash_speed.track_pick import join_fragments, pick_tracks, used_points

        # 速いコマの動画でゆっくり飛ぶシャトルの、細切れの軌道をつないでから絞り込み直す（S37）
        joined = join_fragments(det, tab)
        if joined is not det:
            det, tab = joined, track_table(joined, camera, cfg, flt)
        tab = pick_tracks(det, tab, camera, cfg, onsets)
        return one_per_frame(det, used_points(det, tab)), tab
    tab["selected"] = select_tracks(tab, flt)
    return one_per_frame(det, det.track_id.isin(tab.track_id[tab.selected])), tab


def hit_onsets(meta: VideoMeta, cfg: dict[str, Any], out_dir: Path, audio: Path | None = None,
               start_s: float | None = None, end_s: float | None = None) -> list[tuple[float, float]] | None:
    """打球音の候補（映像の時刻 [s]、強さ）。音声がなければ None。"""
    if audio is not None:
        x, rate = load_wav(audio)
    elif meta.has_audio:
        wav = out_dir / "audio.wav"
        extract_audio(meta.path, wav, cfg=cfg)
        x, rate = load_wav(wav)
    else:
        return None
    ev = cfg.get("events", {})
    ons = [(t * meta.time_scale, s) for t, s in events.audio_onsets(
        x, rate, ev.get("audio_highpass_hz", 2000.0), k_mad=ev.get("audio_k_mad", 10.0))]
    lo = -np.inf if start_s is None else start_s
    hi = np.inf if end_s is None else end_s
    return [(t, s) for t, s in ons if lo <= t <= hi]


def onset_sound(meta: VideoMeta, out_dir: Path, audio: Path | None = None) -> tuple[np.ndarray, int] | None:
    """``hit_onsets`` が打球音を探した波形とサンプリング周波数（基礎打ちの打球の音色に使う。``drill_tone``）。

    スローモーションにした動画は、音も伸びて音色が変わるので None。
    """
    path = Path(audio) if audio is not None else Path(out_dir) / "audio.wav"
    if abs(meta.time_scale - 1.0) > 0.01 or not path.exists():
        return None
    return load_wav(path)


# =============================================================================
# ラリーごとの当てはめと種類
# =============================================================================
def rally_groups(hits: list[Hit], gap_s: float) -> list[list[int]]:
    """打球の間隔が ``gap_s`` を超えた所で分けた、打球の番号の組。"""
    groups: list[list[int]] = []
    for i, h in enumerate(hits):
        if not groups or h.t - hits[i - 1].t > gap_s:
            groups.append([])
        groups[-1].append(i)
    return groups


def _redecide_sides(hits: list[Hit], idx: list[int], det: pd.DataFrame, camera: Camera,
                    players: pd.DataFrame | None = None) -> None:
    """1 つのラリーの打球（``hits`` の番号 ``idx``）の打った側を、この打球だけで決め直して ``hits`` に入れる（元の ``Hit`` は変えない）。

    打った側は「ふつう交互」を手がかりに決めているので、間の打球を外すと、残った打球の側がそこから先（または前）でずれたままになる。
    """
    part = [replace(hits[i]) for i in idx]
    reach = None
    if players is not None and len(players) and {"t", "side", "x0", "y0", "x1", "y1"} <= set(players.columns):
        reach = player_reach(part, det, players)
    assign_sides(part, det, camera, np.inf, reach=reach)
    for i, h in zip(idx, part):
        hits[i] = replace(h, side=h.side or hits[i].side)


def _same_groups(hits: list[Hit], owner: dict[int, int], n: int) -> list[list[int]]:
    """打球を足した・外した後の ``hits`` の、今のラリー（``owner``：打球の id → ラリーの番号、``n`` 個）のままの番号の組。
    間隔から分け直すと、間の打球を外して間が空いた所でラリーが割れ、当てはめ済みの番号とずれる。"""
    groups: list[list[int]] = [[] for _ in range(n)]
    for i, h in enumerate(hits):
        groups[owner[id(h)]].append(i)
    return groups


def analyze_hits(det: pd.DataFrame, hits: list[Hit], camera: Camera, phys: PhysicsParams, cfg: dict[str, Any],
                 rally_gap_s: float = 3.0, tail_s: float = 4.0, ci: bool = True, max_kmh: float = 600.0,
                 max_rms_frac: float = 0.01, workers: int = 1, progress: Callable[[str], None] = print,
                 players: pd.DataFrame | None = None, rally_threads: int | None = None, joint: JointOptions | None = None,
                 joint_info: dict[str, Any] | None = None, fit_backend: str = "cpu",
                 batch_processes: int | None = None, priors: ShotPriors | None = None,
                 hidden: list[Hit] | None = None, bridge: bool = True, merge_quiet: bool = False,
                 drop_landing: bool = False, landing_kmh: float = 12.0) -> list[Shot]:
    """打球ごとに軌道と初速を当てはめ、種類を決めた ``Shot`` の列（時刻の順。ラリーの番号つき）。

    Args:
        det: 動画全体の検出結果
        hits: ``find_hits`` の結果（時刻の順）
        tail_s: ラリーの最後の打球の後、これだけの間の検出までを最後のショットに使う [s]
        ci: 初速の信頼区間を出す（遅くなるが、信頼度に使う）
        max_kmh: これより速い初速は、当てはめに失敗したとみなす（最速のスマッシュは 565 km/h）[km/h]
        max_rms_frac: 画像の上のずれ（RMS）が画像の幅のこの割合を超えたら、当てはめに失敗したとみなす
            （4K で 38 px。合成ラリーでは 1〜2 px、実動画の正しい当てはめも数 px）
        workers: 当てはめを並べて動かすプロセスの数（``fit_shots``）
        players: 選手の位置（``players.csv``）。あれば打球ごとの打つ人の足元（``hitter_at``）を打点の手がかりにする
        rally_threads: 同時に当てはめを進めるラリーの数（``workers`` が 2 以上のとき。結果は 1 つずつと同じ）。
            None なら 4（``fit_backend`` が "batch" なら ``BATCH_RALLIES``）
        joint: 与えると、ショットごとの当てはめの後に、打球の組ごとにショットをつないでまとめて当てはめ直す
            （``rally_fit.fit_rallies``。終端速度は動画全体で 1 つ）
        joint_info: 辞書を渡すと、まとめた当てはめの記録（つないだショットの数・終端速度・かかった時間）を入れる
        fit_backend: 当てはめの計算の仕方（``shot_fit.resolve_backend``）。"batch" では、ラリーを打球の数がなるべく
            同じ ``batch_processes`` 組に分けてプロセスごとに進め、それぞれの中でラリーを ``rally_threads`` 個ずつ
            同時に進めて、段階ごとの当てはめをほかのラリーの分とまとめて解く（``_fit_groups``・``fit_batch.BatchGate``）。
            結果はラリーの組み方・プロセスの数によらない
        batch_processes: "batch" で使うプロセスの数（None なら ``BATCH_PROCESSES``。``workers`` まで）
        priors: 打点・飛行の目安の選び方（``shot_fit.ShotPriors``。None なら既定）
        hidden: 打球にしなかった打球音（``hits.unused_onsets``）。ショットごとの当てはめの後、当てはめが合わないショットの中にあり、
            その音で 2 つに分けるとずれが減って速さが跳ね上がるなら、打球として ``hits`` に足して、そのラリーを当てはめ直す
            （``_hidden_hits``）
        bridge: シャトルが見えず初速の出ないショットに、前後のショットからつないだ初速を入れる（``bridge_unseen``）
        merge_quiet: 打球音のない向きの変化だけで決めた打球の前後を 1 本の飛行として当てはめ直し、ずれがほとんど増えなければ
            その打球を ``hits`` から外して、そのラリーを当てはめ直す（``_quiet_breaks``。音のある動画で使う）
        drop_landing: 打球音のない向きの変化だけで決めた打球のうち、その後のショットの初速が ``landing_kmh`` より遅いもの
            （シャトルが床に落ちて跳ねた・止まりかけた所）を ``hits`` から外し、その後の点を ``det`` の中で見えなかったことにして
            （``det`` を書きかえる）、そのラリーを当てはめ直す（``_landing_breaks``。音のある動画で使う）
    """
    opts =FitOptions.from_config(cfg, **({} if ci else {"ci_method": "none"}))
    backend = resolve_backend(fit_backend)
    vis_t = det.timestamp.to_numpy(float)
    groups = rally_groups(hits, rally_gap_s)
    shots: list[Shot] = []

    if rally_threads is None:
        rally_threads = BATCH_RALLIES if backend == "batch" else 4
    priors = priors or ShotPriors()
    fit_args = (det, hits, groups, vis_t, camera, phys, opts, cfg, tail_s, max_kmh, max_rms_frac, workers, players,
                priors)

    def one(g: int) -> tuple[list[ShotFit], dict[str, Any]]:
        return _fit_rally(det, hits, groups, g, vis_t, camera, phys, opts, cfg, tail_s, max_kmh, max_rms_frac,
                          workers, players, backend, priors)

    n_obs: dict[int, list[int]] = {}    # ラリーごとの、ショットの当てはめに使えたコマの数（``bridge_unseen``）

    def to_shots(g: int, fits: list[ShotFit]) -> list[Shot]:
        n_obs[g] = [sf.n_obs for sf in fits]
        return _rally_shots([hits[i] for i in groups[g]], fits, camera, phys, max_kmh, max_rms_frac)

    # 当てはめのプロセスはラリーをまたいで使い回す（起動に 1 回 4〜5 秒かかる。ROADMAP F3）。
    # ラリーどうしは関係しないので、``rally_threads`` 個のラリーを同時に進めて同じプロセスの組に仕事を渡す
    # （1 つのラリーの中では段階ごとに全部の当てはめの終わりを待つので、その間ほかのプロセスが空いていた。F3b）
    # まとめて解くときは、ラリーを ``batch_processes`` 組に分けてプロセスごとに進め、それぞれの中で
    # ``rally_threads`` 個ずつ同時に進めて当てはめをまとめる（``_fit_groups``）
    n_proc = max(1, min(batch_processes or BATCH_PROCESSES, workers, len(groups))) if backend == "batch" else 1
    pool_workers = workers if backend == "cpu" else (max(n_proc, workers) if joint is not None else n_proc)
    known: dict[bytes, Any] = {}    # 解いた当てはめの答え。打球を足した・外したラリーの当てはめ直しで、同じ当てはめに使う
    with worker_pool(pool_workers), fit_memo(known):
        n_threads = min(rally_threads, len(groups)) if workers > 1 and pool_active() else 1
        fitted: dict[int, tuple[list[ShotFit], dict[str, Any]]] = {}
        by_group: dict[int, list[Shot]] = {}
        if backend == "batch":
            chunks = _balanced_chunks([len(g) for g in groups], n_proc if pool_active() else 1)

            def done(got: tuple[dict[int, tuple[list[ShotFit], dict[str, Any]]], dict[bytes, Any]]) -> None:
                part, solved = got
                known.update(solved)
                for g in sorted(part):
                    fitted[g] = part[g]
                    by_group[g] = to_shots(g, part[g][0])
                    _rally_progress(progress, g, len(groups), by_group[g], len(by_group))

            _fit_chunks(fit_args, chunks, rally_threads, done, progress, _fit_groups_memo)
        elif n_threads > 1:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            with ThreadPoolExecutor(n_threads) as ex:
                futs = {ex.submit(one, g): g for g in range(len(groups))}
                for fut in as_completed(futs):
                    g = futs[fut]
                    fitted[g] = fut.result()
                    by_group[g] = to_shots(g, fitted[g][0])
                    _rally_progress(progress, g, len(groups), by_group[g], len(by_group))
        else:
            for g in range(len(groups)):
                fitted[g] = one(g)
                by_group[g] = to_shots(g, fitted[g][0])
                _rally_progress(progress, g, len(groups), by_group[g], g + 1)
        if hidden:
            add = _hidden_hits(fitted, hits, groups, hidden, det, camera, phys, opts, rally_gap_s, max_kmh,
                               max_rms_frac * camera.width, workers, backend=backend)
            if add:
                owner = {id(hits[i]): g for g, idx in enumerate(groups) for i in idx} | {id(h): g for g, h in add}
                hits[:] = sorted(hits + [h for _, h in add], key=lambda h: h.t)
                groups = _same_groups(hits, owner, len(groups))
                for g in sorted({g for g, _ in add}):
                    fitted[g] = _fit_rally(det, hits, groups, g, vis_t, camera, phys, opts, cfg, tail_s, max_kmh,
                                           max_rms_frac, workers, players, backend, priors)
                    by_group[g] = to_shots(g, fitted[g][0])
                progress(f"[進行] 打球音の所で軌道が別の飛行に変わっていたので、打球を {len(add)} 本足しました")
        if merge_quiet:
            drop = _quiet_breaks(fitted, hits, groups, det, camera, phys, opts, max_kmh, max_rms_frac * camera.width,
                                 workers, cfg.get("events", {}).get("speed_of_sound_mps", 343.0), backend=backend)
            if drop:
                gone = {i for _, i, _ in drop}
                for g in sorted({g for g, _, _ in drop}):   # 残った打球の側は、外した打球も数えて交互に決めたものなので決め直す
                    _redecide_sides(hits, [i for i in groups[g] if i not in gone], det, camera, players)
                for _, i, side in drop:   # 前の打球の当てはめがなかったときは、つないだ飛行の打点の側にする
                    if side:
                        hits[i - 1] = replace(hits[i - 1], side=side)
                owner = {id(hits[i]): g for g, idx in enumerate(groups) for i in idx}
                hits[:] = [h for i, h in enumerate(hits) if i not in gone]
                groups = _same_groups(hits, owner, len(groups))
                for g in sorted({g for g, _, _ in drop}):
                    fitted[g] = _fit_rally(det, hits, groups, g, vis_t, camera, phys, opts, cfg, tail_s, max_kmh,
                                           max_rms_frac, workers, players, backend, priors)
                    by_group[g] = to_shots(g, fitted[g][0])
                progress(f"[進行] 打球音のない向きの変化が 1 本の飛行の中だったので、打球を {len(drop)} 本外しました")
        if drop_landing:
            gone = _landing_breaks(fitted, hits, groups, landing_kmh)
            if gone:
                # 落ちた後の点は飛んでいるシャトルではないので、見えなかったことにする（残すと前のショットの飛行が次のサーブまで
                # 延び、次のラリーとつながった。合成の低いカメラ）
                for _, _, t0, t1 in gone:
                    m = (vis_t > t0) & (vis_t <= t1)
                    det.loc[m, "visible"] = 0
                    det.loc[m, ["x_px", "y_px"]] = np.nan
                owner = {id(hits[i]): g for g, idx in enumerate(groups) for i in idx}
                hits[:] = [h for i, h in enumerate(hits) if i not in {i for _, i, _, _ in gone}]
                groups = _same_groups(hits, owner, len(groups))
                for g in sorted({g for g, _, _, _ in gone}):
                    fitted[g] = _fit_rally(det, hits, groups, g, vis_t, camera, phys, opts, cfg, tail_s, max_kmh,
                                           max_rms_frac, workers, players, backend, priors)
                    by_group[g] = to_shots(g, fitted[g][0])
                progress(f"[進行] シャトルが床に落ちて跳ねた所を打球にしていたので、{len(gone)} 本外しました")
        if joint is not None and groups:
            t0 = time.time()
            n_before = sum(s.speed_kmh is not None for g in by_group for s in by_group[g])
            res, vt = fit_rallies([fitted[g][1] for g in range(len(groups))], phys, opts, joint,
                                  mapper=lambda fn, args: _parallel_map(fn, args, workers))
            for g, r in enumerate(res):
                by_group[g] = to_shots(g, r.fits)
            rec = {"n_joint": int(sum(sum(r.joint) for r in res)),
                   "n_links": int(sum(sum(r.links) for r in res)),
                   "n_cut": int(sum(len(r.cut) for r in res)), "terminal_velocity": vt,
                   "n_speed_before": n_before,
                   "n_speed": sum(s.speed_kmh is not None for g in by_group for s in by_group[g]),
                   "elapsed_s": round(time.time() - t0, 1)}
            if joint_info is not None:
                joint_info.update(rec)
            progress(f"[進行] ラリーの中のショットをつないで当てはめ直しました：{rec['n_joint']} 本"
                     f"（{rec['elapsed_s']:.0f} 秒）")
            if vt["value_mps"] is not None:
                # 長く飛んだショットが 1 本だけだと、不確かさは出ない（None）
                pm = "" if vt["sigma_mps"] is None else f" ± {vt['sigma_mps']:.2f}"
                progress(f"[進行] シャトルの終端速度：{vt['value_mps']:.2f}{pm} m/s"
                         + ("（この値で計算しました）" if vt["used"]
                            else f"（{vt['reason']}ので、設定の {vt['default_mps']} m/s のまま）"))
    sound = cfg.get("events", {}).get("speed_of_sound_mps", 343.0)
    net_h = (cfg.get("court") or {}).get("net_height_center_m", 1.524)
    n_bridged = 0
    for g in range(len(groups)):
        if bridge:
            n_bridged += len(bridge_unseen(by_group[g], [hits[i] for i in groups[g]], camera, phys, max_kmh,
                                           net_height_m=net_h, speed_of_sound_mps=sound, n_obs=n_obs.get(g)))
        shots += by_group[g]
    if n_bridged:
        progress(f"[進行] シャトルが見えなかったショット {n_bridged} 本の初速を、前後のショットから推定しました（確かさは低め）")
    split_rallies(shots, det, RallyOptions(max_gap_s=rally_gap_s), cfg.get("court"))
    return _hide_impossible(classify_shots(shots, phys))


def _balanced_chunks(sizes: list[int], n: int) -> list[list[int]]:
    """番号 0..len(sizes)−1 を、大きさ（打球の数）の合計がなるべく同じ ``n`` 組に分ける（大きい順に、いちばん軽い組へ）。
    組の中は番号の順。空の組は返さない。"""
    load = [0] * max(1, n)
    out: list[list[int]] = [[] for _ in load]
    for g in sorted(range(len(sizes)), key=lambda g: (-sizes[g], g)):
        k = int(np.argmin(load))
        out[k].append(g)
        load[k] += sizes[g]
    return [sorted(c) for c in out if c]


def _fit_chunks(fit_args: tuple, chunks: list[list[int]], rally_threads: int,
                done: Callable[[dict[int, tuple[list[ShotFit], dict[str, Any]]]], None],
                progress: Callable[[str], None] = print, fit_groups: Callable[..., Any] | None = None) -> None:
    """ラリーの組 ``chunks`` を、``worker_pool`` のプロセスに 1 組ずつ渡して ``_fit_groups`` で当てはめ、終わった組から
    ``done`` に渡す。プロセスで計算できなかった組は、このプロセスで計算し直す（止まらないように）：

    - 子のプロセスが落ちた・組を使えない（``BrokenProcessPool``・``OSError``）→ 残りの組を全部
    - 子の中で例外が出た → その組だけ（ここでも出たら、その例外で終わる）
    - 子が結果を返さないまま計算していない（``shot_fit.PoolStalled``）→ 子を終わらせ、残りの組を全部（この先は 1 つずつ）
    """
    from concurrent.futures.process import BrokenProcessPool

    fit_groups = fit_groups or _fit_groups
    left = list(range(len(chunks)))
    ex = pool_executor() if len(chunks) > 1 else None
    if ex is not None:
        try:
            with worker_env():
                futs = {ex.submit(fit_groups, fit_args, c, rally_threads): k for k, c in enumerate(chunks)}
            for fut in iter_done(ex, futs):
                k = futs[fut]
                try:
                    part = fut.result()
                except BrokenProcessPool:
                    raise
                except Exception as e:  # noqa: BLE001（このプロセスでやり直す）
                    progress(f"[注意] ラリー {_rally_names(chunks[k])} の当てはめが別のプロセスで失敗しました"
                             f"（{type(e).__name__}: {e}）。このプロセスで計算し直します")
                    continue
                done(part)
                left.remove(k)
        except (BrokenProcessPool, OSError) as e:  # プロセスを使えなければ、残りをこのプロセスで
            if left and isinstance(e, BrokenProcessPool):
                progress(f"[注意] 当てはめのプロセスが途中で終わりました（{e}）。残りのラリー {len(left)} 組を"
                         "このプロセスで計算します")
        except PoolStalled as e:
            abandon_pool(ex)
            progress(f"[注意] {e}。プロセスを止めて、残りのラリー {len(left)} 組をこのプロセスで計算します")
    for k in left:
        done(fit_groups(fit_args, chunks[k], rally_threads))


def _rally_names(gids: list[int]) -> str:
    return "・".join(str(g + 1) for g in gids[:5]) + ("…" if len(gids) > 5 else "")


def _fit_groups(fit_args: tuple, gids: list[int], rally_threads: int
                ) -> dict[int, tuple[list[ShotFit], dict[str, Any]]]:
    """ラリー ``gids`` を、``rally_threads`` 個ずつ同時に進め、当てはめをまとめて解く（``fit_backend="batch"``。
    ``analyze_hits`` の中の 1 組。別のプロセスでも動かす）。結果はラリーの組み方・スレッドの数によらない。"""
    det, hits, groups, vis_t, camera, phys, opts, cfg, tail_s, max_kmh, max_rms_frac, workers, players, priors = fit_args
    n_threads = max(1, min(rally_threads, len(gids)))
    out: dict[int, tuple[list[ShotFit], dict[str, Any]]] = {}
    with gate_session(n_threads, len(gids)) as gate:
        def one(g: int) -> tuple[list[ShotFit], dict[str, Any]]:
            gate.enter()        # 同時に進めているほかのラリーの当てはめとまとめて解く（``fit_batch.BatchGate``）
            try:
                return _fit_rally(det, hits, groups, g, vis_t, camera, phys, opts, cfg, tail_s, max_kmh,
                                  max_rms_frac, workers, players, "batch", priors)
            finally:
                gate.leave()

        if n_threads > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(n_threads) as ex:
                for g, r in zip(gids, ex.map(one, gids)):
                    out[g] = r
        else:
            for g in gids:
                out[g] = one(g)
    return out


def _fit_groups_memo(fit_args: tuple, gids: list[int], rally_threads: int
                     ) -> tuple[dict[int, tuple[list[ShotFit], dict[str, Any]]], dict[bytes, Any]]:
    """``_fit_groups`` の結果と、その中で解いた当てはめの答えの控え（``fit_batch.fit_memo``）。"""
    with fit_memo() as memo:
        return _fit_groups(fit_args, gids, rally_threads), memo


def _fit_rally(det: pd.DataFrame, hits: list[Hit], groups: list[list[int]], g: int, vis_t: np.ndarray,
               camera: Camera, phys: PhysicsParams, opts: FitOptions, cfg: dict[str, Any], tail_s: float,
               max_kmh: float, max_rms_frac: float, workers: int, players: pd.DataFrame | None,
               backend: str = "cpu", priors: ShotPriors | None = None) -> tuple[list[ShotFit], dict[str, Any]]:
    """``analyze_hits`` の 1 ラリー分（打球の組 ``groups[g]``）のショットごとの当てはめと、まとめて当てはめ直すときの
    引数（``shot_fit.joint_job``）。"""
    hs = [hits[i] for i in groups[g]]
    lo = hs[0].t - 0.5
    hi = hs[-1].t + tail_s
    if g + 1 < len(groups):
        hi = min(hi, hits[groups[g + 1][0]].t - 0.05)
    part = det[(vis_t >= lo) & (vis_t <= hi)]
    feet = None
    if players is not None and not players.empty:
        if pair_sides(players):
            # ダブルス：打った側の 2 人のうち、打った人が確かに選べた打球だけ、その人の足元を手がかりにする
            feet = prefit_feet([h.t if h.t_track is None else h.t_track for h in hs], [h.side for h in hs],
                               players, part, camera)
        else:
            feet = [None if e is None else np.array([e.x, e.y])
                    for e in (hitter_at(players, h.t, h.side) for h in hs)]
    sound = cfg.get("events", {}).get("speed_of_sound_mps", 343.0)
    fits = fit_shots(part, [h.t for h in hs], camera, phys, [h.side for h in hs], opts, workers=workers,
                     max_rms_px=max_rms_frac * camera.width, max_kmh=max_kmh, t_audio=[h.t_audio for h in hs],
                     speed_of_sound_mps=sound, hitter_xy=feet, backend=backend, **(priors or ShotPriors()).fit_kwargs())
    return fits, joint_job(fits, part, camera, feet, [h.t_audio for h in hs], speed_of_sound_mps=sound,
                           max_rms_px=max_rms_frac * camera.width)


def _recheck_fits(calls: list[dict[str, Any]], backend: str, threads: int = BATCH_RALLIES) -> Callable[[int], list[ShotFit]]:
    """当てはめの後の確かめ（``_hidden_hits``・``_quiet_breaks``）の ``fit_shots`` の引数 ``calls`` から、番号を渡すと
    その結果を返す関数を作る。

    まとめて解くとき（"batch"）は、``threads`` か所ずつ同時に進めて、段階ごとの当てはめをほかの所の分とまとめて 1 回で解く
    （``_fit_groups`` と同じ。計算するプロセスは増えない。1 か所ずつ解くと、数本ずつの小さなまとまりを何十回も解いて、
    ふつうの当てはめと同じくらいの時間がかかっていた）。結果は 1 か所ずつ解いたときと同じ。1 つずつ解くとき（"cpu"）は、
    使う所だけを、使うときに計算する。
    """
    if backend != "batch" or len(calls) < 2:
        return lambda i: fit_shots(**calls[i])
    from concurrent.futures import ThreadPoolExecutor

    n_threads = min(threads, len(calls))
    with gate_session(n_threads, len(calls)) as gate:
        def one(kw: dict[str, Any]) -> list[ShotFit]:
            gate.enter()
            try:
                return fit_shots(**kw)
            finally:
                gate.leave()

        with ThreadPoolExecutor(n_threads) as ex:
            return list(ex.map(one, calls)).__getitem__


def _hidden_hits(fitted: dict[int, tuple[list[ShotFit], dict[str, Any]]], hits: list[Hit], groups: list[list[int]],
                 hidden: list[Hit], det: pd.DataFrame, camera: Camera, phys: PhysicsParams, opts: FitOptions,
                 rally_gap_s: float, max_kmh: float, max_rms_px: float, workers: int = 1, ratio: float = 1.5,
                 jump: float = 4.0, min_px: float = 1.0, min_sep_s: float = 0.2, backend: str = "cpu"
                 ) -> list[tuple[int, Hit]]:
    """当てはめが合わないショットの中にある、打球にしなかった打球音 ``hidden`` を、打球として足すか決める
    （``analyze_hits`` の ``hidden``。足す打球と、そのラリーの番号の組）。

    角のカメラで奥からカメラへ向かうスマッシュは、前の球の落ちる軌道と画面の上でほとんど同じ向きに動くので、軌道の向きの変化で
    見つからず、前の球の当てはめが 2 本の飛行をまたいで合わなくなる（合成の S33：ずれ 2.4 px 分が足される）。
    ずれが動画の中央値の ``ratio`` 倍（``min_px`` 以上）より大きいショットの中（打った時刻・次の打球から ``min_sep_s`` 以上離れた所）
    の打球音で、同じ観測を 2 本の飛行として当てはめ直し、ずれ（まとめた RMS）が ``ratio`` 分の 1 以下になり、
    しかも後の飛行の初速が、前の飛行のその時刻の速さの ``jump`` 倍以上なら足す（打ったのに画面の上で向きが変わらないのは、
    遅いシャトルを速く打ち返したときだけ）。実動画では、分けるとずれが 6 分の 1 まで減る所（頂点の近くのロブ）もあるが、
    速さは 2.6 倍までしか変わらない（S33 の 5 本・43 か所）。打った側は、決めずに当てはめた打点の側。
    """
    rms = [sf.fit.rms_px for g in fitted for sf in fitted[g][0] if sf.fit is not None and sf.fit.rms_px <= max_rms_px]
    if not rms:
        return []
    gate = max(min_px, ratio * float(np.median(rms)))
    vis_t = det.timestamp.to_numpy(float)
    out: list[tuple[int, Hit]] = []
    spots: list[tuple[int, ShotFit, list[tuple[int, Hit]]]] = []    # 確かめるショットと、分ける打球音（``calls`` の番号と組）
    calls: list[dict[str, Any]] = []
    for g, (fits, _) in sorted(fitted.items()):
        nxt_rally = hits[groups[g + 1][0]].t if g + 1 < len(groups) else np.inf
        for k, sf in enumerate(fits):
            if sf.fit is None or not (gate <= sf.fit.rms_px <= max_rms_px):
                continue
            last = k + 1 == len(fits)
            cands = [h for h in hidden if sf.t_hit + min_sep_s < h.t < sf.t_end - min_sep_s
                     and h.t - sf.t_hit <= rally_gap_s and (not last or nxt_rally - h.t > rally_gap_s)]
            # 前と同じ観測（打った時刻から飛行の終わりまで）を 2 本に分ける
            part = det[(vis_t >= sf.t_hit - 0.5) & (vis_t <= sf.t_end)]
            tries = []
            for h in sorted(cands, key=lambda h: -h.audio_strength):
                # 足す打球の側は決めずに当てはめ、打点の側にする（前の打球の側が間違っていることもある）
                tries.append((len(calls), h))
                calls.append(dict(det=part, t_hits=[sf.t_hit, h.t], camera=camera, phys=phys, sides=[sf.side, ""],
                                  opts=opts, workers=workers, max_rms_px=max_rms_px, max_kmh=max_kmh, t_last=sf.t_end,
                                  backend=backend))
            spots.append((g, sf, tries))
    fit_of = _recheck_fits(calls, backend)
    for g, sf, tries in spots:
        for i, h in tries:
            two = fit_of(i)
            if any(s.fit is None or s.speed_kmh > max_kmh for s in two):
                continue
            n = np.array([s.n_obs for s in two], float)
            r2 = float(np.sqrt(np.sum(n * np.array([s.fit.rms_px for s in two]) ** 2) / n.sum()))
            st = _state_at(two[0].fit, two[1].t_hit, phys)
            if st is None or r2 * ratio > sf.fit.rms_px:
                continue
            if two[1].speed_kmh >= jump * float(np.linalg.norm(st[1])) * MPS_TO_KMH:
                out.append((g, replace(h, side=side_of(float(two[1].fit.p0[0])))))
                break
    return out


def _quiet_breaks(fitted: dict[int, tuple[list[ShotFit], dict[str, Any]]], hits: list[Hit], groups: list[list[int]],
                  det: pd.DataFrame, camera: Camera, phys: PhysicsParams, opts: FitOptions, max_kmh: float,
                  max_rms_px: float, workers: int = 1, speed_of_sound_mps: float = 343.0, ratio: float = 1.3,
                  min_px: float = 0.5, min_kept: float = 0.9, min_obs: int = 5, backend: str = "cpu"
                  ) -> list[tuple[int, int, str | None]]:
    """音のある動画で、打球音のない向きの変化（``method`` が "track"）だけで決めた打球のうち、前後の 2 本のショットを
    1 本の飛行として当てはめ直しても、ずれ（RMS）が 2 本のまとめたずれの ``ratio`` 倍（``min_px`` 以上）以下で、
    使えたコマが ``min_kept`` 以上残るものを返す（``analyze_hits`` の ``merge_quiet``。そのラリーの番号・外す打球の ``hits`` の番号・
    前の打球の打った側を直すときはその側（直さなければ None）の組）。

    30 fps の角のカメラでは、頂点の近くで遅くなったシャトルの画面の上の向きの揺れを打球にしてしまう（合成ラリー 28 本の見つけすぎ
    20 本のうち 18 本。S39）。本当の打球は、1 本の飛行では合わずずれが何倍にもなる（実動画の音のない打球の正解で 52〜90 倍、
    外さなかったもので 1.7 倍から）。画像の上の軌道だけで外すと、実動画で当てはめが次の物までまたいだ（S35）ので、当てはめで確かめる。

    前のショットが、打った後のコマが ``min_obs`` 未満で当てはめられていなかったときも確かめる（ずれは後のショットだけと比べる）。
    打球音のすぐ後で減速するサーブの向きの揺れを打球にすると、サーブの飛行が後の打球に取られ、サーブの初速が出ない
    （合成の角 30 fps 乱数 0：0.29 秒の打球音のサーブに 2 コマ、0.41 秒の音のない打球に 54 コマ。S40）。
    このときの前の打球の側は、打球の数を 1 本多く数えて決めたものなので、つないだ飛行の打点の側に直す（側は決めずに当てはめる）。
    """
    vis_t = det.timestamp.to_numpy(float)
    out: list[tuple[int, int, str | None]] = []
    spots: dict[tuple[int, int], tuple[int, bool]] = {}   # 確かめる打球（ラリーの番号・何本目）→ ``calls`` の番号、前のショットが当てはめなし
    calls: list[dict[str, Any]] = []
    for g, (fits, _) in sorted(fitted.items()):
        idx = groups[g]
        for k in range(1, len(fits)):
            h = hits[idx[k]]
            a, b = fits[k - 1], fits[k]
            unseen = a.fit is None and a.n_obs < min_obs   # 前のショットはコマが足りず当てはめていない
            if (h.method != "track" or h.audio_strength > 0 or (a.fit is None and not unseen) or b.fit is None
                    or a.t_cut is not None or (a.fit is not None and a.fit.rms_px > max_rms_px)
                    or b.fit.rms_px > max_rms_px):
                continue
            part = det[(vis_t >= a.t_hit - 0.5) & (vis_t <= b.t_end)]
            spots[g, k] = len(calls), unseen
            calls.append(dict(det=part, t_hits=[a.t_hit], camera=camera, phys=phys, sides=["" if unseen else a.side],
                              opts=opts, workers=workers, max_rms_px=max_rms_px, max_kmh=max_kmh, t_last=b.t_end,
                              t_audio=[hits[idx[k - 1]].t_audio], speed_of_sound_mps=speed_of_sound_mps, backend=backend))
    fit_of = _recheck_fits(calls, backend)
    for g, (fits, _) in sorted(fitted.items()):
        idx = groups[g]
        k = 1
        while k < len(fits):
            if (g, k) not in spots:
                k += 1
                continue
            i, unseen = spots[g, k]
            a, b, one = fits[k - 1], fits[k], fit_of(i)[0]
            if unseen:
                n = np.array([a.n_obs + b.n_obs], float)
                r2 = b.fit.rms_px
            else:
                n = np.array([a.n_obs, b.n_obs], float)
                r2 = float(np.sqrt(np.sum(n * np.array([a.fit.rms_px, b.fit.rms_px]) ** 2) / n.sum()))
            ok = (one.fit is not None and one.speed_kmh <= max_kmh and one.n_obs >= min_kept * n.sum()
                  and one.fit.rms_px <= max(min_px, ratio * r2))
            if ok:
                out.append((g, idx[k], side_of(float(one.fit.p0[0])) if unseen else None))
                k += 2      # 続けて外すと、2 本先までまたぐので 1 つおき
            else:
                k += 1
    return out


def _landing_breaks(fitted: dict[int, tuple[list[ShotFit], dict[str, Any]]], hits: list[Hit], groups: list[list[int]],
                    max_kmh: float = 12.0) -> list[tuple[int, int, float, float]]:
    """シャトルが床に落ちて跳ねた・止まりかけた所の向きの変化を打球にしたものを選び、そのラリーの番号・``hits`` の番号・
    落ちた後の点の時刻の範囲（打球の時刻から後のショットの終わりまで）の組を返す（``analyze_hits`` の ``drop_landing``）。

    ラリーの 2 本目から後の、打球音がなく向きの変化だけで決めた打球（``method`` が "track"・音の強さ 0）で、後のショットが当てはめられ、
    初速が ``max_kmh`` より遅いもの。実動画 IMG_5109_1 の 18.41 秒（正解は 18.5 秒に落ちてラリーの終わり）は、落ちてきたシャトルが
    向きを変えた所が打球になり、後のショットは 4.6 km/h で、前のショットの飛行がそこで切られてラリーの終わり方が「ネット」と
    出ていた。実動画 4 区間の正しい打球の後のショットは 16 km/h から。打点と選手の足元の距離は、合成では落ちた所が受け損ねた人の
    近く（1.4〜1.8 m）になるので使わない（S58）。
    """
    out: list[tuple[int, int, float, float]] = []
    for g, (fits, _) in sorted(fitted.items()):
        idx = groups[g]
        for k in range(1, min(len(idx), len(fits))):
            h, b = hits[idx[k]], fits[k]
            if (h.method != "track" or h.audio_strength > 0 or b.fit is None or b.speed_kmh is None
                    or b.speed_kmh >= max_kmh):
                continue
            out.append((g, idx[k], h.t, b.t_end))
    return out


BRIDGE_CONFIDENCE = 0.2    # 前後のショットからつないだ初速の確かさ（``MIN_CONFIDENCE`` より低く、平均・最高に入れない）


def bridge_unseen(shots: list[Shot], hs: list[Hit], camera: Camera, phys: PhysicsParams, max_kmh: float = 600.0,
                  net_height_m: float = 1.524, speed_of_sound_mps: float = 343.0, min_jump_m: float = 1.0,
                  max_flight_s: float = 2.5, net_margin_m: float = 0.15, max_miss_m: float = 0.05,
                  n_obs: list[int] | None = None, min_obs: int = 5) -> list[int]:
    """打球は見つけたが、打った後のシャトルが 1 コマも見えず初速の出ないショットに、前後のショットから初速を推定して入れる
    （1 ラリー分 ``shots``・打球 ``hs`` は同じ順。書き換えたショットの番号を返す）。

    カメラへまっすぐ飛ぶプッシュなどは、画面の上でほとんど動かず検出されない（合成の S34：240 fps で 1 コマ 0.4 px）。
    前のショットの当てはめをその打球の時刻まで延ばした所を打点、次のショットの打点を行き先とし、その間を空気の抵抗つきの
    飛行の 2 点と時間で決める（打球音があれば、打点からカメラ（マイク）までの音の遅れを引いた時刻を使う。``audio_hit_times`` と同じ）。
    次の条件をすべて満たすときだけ入れる（確かさは ``BRIDGE_CONFIDENCE``、メモに「前後のショットから推定」）：

    - 当てはめに使えたコマが ``min_obs`` 未満（``n_obs``。ショットごと。``fit_shots`` が当てはめない数）。
      見えていて当てはめが合わなかった・ありえない速さだったショットには入れない（実動画では、前後の当てはめも外れていて
      打点がずれ、つないだ初速が 200 km/h を超えるドロップなどになった）
    - 前後のショットに初速があり、前のショットのまま次の打点の時刻まで飛ぶと、次の打点から ``min_jump_m`` 以上離れる
      （打ったと言える。打球の見つけすぎなら、前の飛行がそのまま次の打点に着く）
    - 打点と次の打点がコートの中・高さ 0.3〜3.5 m、打点が打った側、飛ぶ時間が ``max_flight_s`` 以内
    - 打点と次の打点がネットの反対側にあり、つないだ飛行がネットの上（``net_height_m`` − ``net_margin_m`` 以上）を越え、
      ``max_kmh`` より遅い（解いた飛行が次の打点から ``max_miss_m`` 以内に着く）
    """
    from scipy.optimize import least_squares

    from smash_speed.physics import simulate, simulate_until_ground

    def phys_of(s: Shot) -> PhysicsParams:
        vt = s.terminal_velocity_mps or phys.terminal_velocity
        return PhysicsParams(phys.g, vt, phys.method, phys.rtol, phys.atol)

    def in_court(p: np.ndarray) -> bool:   # コートの上（外へ少し出た所まで）・打てる高さ
        return bool(np.isfinite(p).all() and abs(p[0]) <= 7.5 and abs(p[1]) <= 3.5 and 0.3 <= p[2] <= 3.5)

    done: list[int] = []
    for i in range(1, len(shots) - 1):
        s, a, b = shots[i], shots[i - 1], shots[i + 1]
        if s.speed_kmh is not None or a.speed_kmh is None or b.speed_kmh is None:
            continue
        if n_obs is not None and n_obs[i] >= min_obs:
            continue
        pa, va, p1 = a.hit_point, a.v0, b.hit_point
        if pa is None or va is None or p1 is None:
            continue
        t0 = s.t_hit_s
        p0 = None
        for _ in range(3):   # 打点が決まると音の遅れが決まり、打った時刻が決まる
            if not a.t_hit_s < t0 < b.t_hit_s:
                break
            p, _v = simulate(pa, va, a.t_hit_s, np.array([t0]), phys_of(a))
            p0 = p[0]
            if hs[i].t_audio is None or not np.isfinite(p0).all():
                break
            t0 = float(hs[i].t_audio) - float(np.linalg.norm(camera.center - p0)) / speed_of_sound_mps
        dt = b.t_hit_s - t0
        if p0 is None or not np.isfinite(p0).all() or not 0.05 < dt <= max_flight_s or not a.t_hit_s < t0:
            continue
        if not (in_court(p0) and in_court(p1)) or (s.side and side_of(p0[0]) != s.side):
            continue
        pn, _v = simulate(pa, va, a.t_hit_s, np.array([b.t_hit_s]), phys_of(a))
        if np.isfinite(pn).all() and np.linalg.norm(pn[0] - p1) < min_jump_m:
            continue

        def miss(v0: np.ndarray) -> np.ndarray:
            q, _ = simulate(p0, v0, t0, np.array([b.t_hit_s]), phys)
            d = q[0] - p1
            return d if np.isfinite(d).all() else np.full(3, 1e3)   # 計算できない速さ（ありえない速さ）は大きく外れたとする

        vmax = max_kmh / MPS_TO_KMH
        sol = least_squares(miss, np.clip((p1 - p0) / dt, -0.9 * vmax, 0.9 * vmax), x_scale=10.0,
                            bounds=(-vmax, vmax))
        v0 = sol.x
        if not np.isfinite(sol.fun).all() or np.abs(sol.fun).max() > max_miss_m:
            continue
        kmh = float(np.linalg.norm(v0)) * MPS_TO_KMH
        if kmh > max_kmh:
            continue
        if np.sign(p0[0]) == np.sign(p1[0]):   # ネットを越えない
            continue
        q, _ = simulate(p0, v0, t0, np.linspace(t0, b.t_hit_s, 60), phys)
        k = int(np.argmax(np.sign(q[:, 0]) != np.sign(p0[0])))
        if not np.isfinite(q).all() or q[k, 2] < net_height_m - net_margin_m:   # ネットを越える所の高さ
            continue
        tr = simulate_until_ground(p0, v0, t0, phys, n_dense=2)
        t_land = float(tr["t_land"]) if np.isfinite(tr["t_land"]) else None
        s.t_hit_s = t0
        s.side = s.side or side_of(float(p0[0]))
        s.speed_kmh = kmh
        s.speed_ci_low_kmh = s.speed_ci_high_kmh = None
        s.hit_x_m, s.hit_y_m, s.hit_z_m = (float(x) for x in p0)
        s.v0_x_mps, s.v0_y_mps, s.v0_z_mps = (float(x) for x in v0)
        s.land_x_m = float(tr["pos"][-1, 0]) if t_land else None
        s.land_y_m = float(tr["pos"][-1, 1]) if t_land else None
        s.t_land_s = t_land
        s.terminal_velocity_mps = phys.terminal_velocity
        s.confidence = BRIDGE_CONFIDENCE
        s.note = f"前後のショットから推定・{s.note}" if s.note else "前後のショットから推定"
        done.append(i)
    return done


def drill_shot_hits(det: pd.DataFrame, fps: float, onsets: list[tuple[float, float]] | None, camera: Camera,
                    players: pd.DataFrame | None = None, rally_gap_s: float = 3.0,
                    sound: tuple[np.ndarray, int] | None = None) -> list[Hit] | None:
    """基礎打ちの見つけ方（``drill.drill_hits``。続いた打ち合いの並びごと選ぶ）で見つけた打球に、コートの上の打った側を付ける。

    ``find_hits`` は 1 本ずつ決めるので、テンポの速い基礎打ちでは見落とし・見つけすぎが多い。並びを選ぶ手がかりが足りないとき
    （短い範囲・手前の人が写らない動画）は、基礎打ちのページと同じく決まりの打球（``drill.drill_rule_hits``）を使う。
    打球音がない・決まりの打球もないときは None（``find_hits`` の打球を使う）。
    """
    from smash_speed.drill import drill_rule_hits, drop_weak_tracks
    from smash_speed.drill_pick import pick_drill_hits

    if not onsets:
        return None
    size = (camera.width, camera.height)
    sure = drop_weak_tracks(det)
    rule = drill_rule_hits(sure, fps, onsets, size)
    hits = pick_drill_hits(sure, fps, onsets, size, rule, sound=sound) or rule
    if not hits:
        return None
    reach = None
    if players is not None and len(players) and {"t", "side", "x0", "y0", "x1", "y1"} <= set(players.columns):
        reach = player_reach(hits, det, players)
    assign_sides(hits, det, camera, rally_gap_s, reach=reach)
    return hits


def _rally_shots(hs: list[Hit], fits: list[ShotFit], camera: Camera, phys: PhysicsParams, max_kmh: float,
                 max_rms_frac: float) -> list[Shot]:
    """1 ラリー分の当てはめ ``fits``（打球 ``hs`` と同じ順）を ``Shot`` の列にする。"""
    rally_shots = shot_fits_to_shots(fits, phys, source="shot_list")
    for s, h, sf in zip(rally_shots, hs, fits):
        # ありえない速さ・画像の上で軌道が検出と合わない（別の物の検出が混ざった軌道など）ものは、
        # 速さが出なかったものとして扱う
        why = None
        if s.speed_kmh is not None and s.speed_kmh > max_kmh:
            why = f"ありえない速さ {s.speed_kmh:.0f} km/h"
        elif sf.fit is not None and sf.fit.rms_px > max_rms_frac * camera.width:
            why = "軌道が検出と合わない"
        if why:
            s.note = f"{why}・{s.note}"
            s.speed_kmh = s.speed_ci_low_kmh = s.speed_ci_high_kmh = s.confidence = None
            s.v0_x_mps = s.v0_y_mps = s.v0_z_mps = None
        if s.speed_ci_high_kmh is not None:
            s.speed_ci_high_kmh = min(s.speed_ci_high_kmh, max(max_kmh, s.speed_kmh))   # ありえない速さまでは広げない
        s.note = f"{h.method}・{s.note}" if s.note else h.method
        if s.confidence is None:
            s.confidence = round(h.confidence, 3)  # 初速の信頼区間がなければ、打球の見つけ方の信頼度
    return rally_shots


def _hide_impossible(shots: list[Shot]) -> list[Shot]:
    """人が打てない所（``speed_range.possible_hit``。コートのはるか外・床の下など）が打点になったショットの初速を「出せず」にし、打点も消す。

    カメラからの奥行きを取り違えた当てはめで、初速も同じだけずれる（合成のラリー 2405 本で、打てない所の 36 本は誤差の中央値 36%・
    20% 以内は 17%、打てる所は 6%・86%。IMG_5109_1 の 6.91 秒は、打点がエンドラインの 2.4 m 後ろで 479 km/h）。
    種類はどちらも 94% 合うので、決めた後に消す。着地は残す：ずれの中央値は打てない所 0.35 m・打てる所 0.27 m でほぼ同じ
    （打点は 1.43 m と 0.41 m）なので、着地点の図・配球・ラリーの区切りに使える。ただし着地も
    同じ範囲の外なら、位置は消す（IMG_4521 の 232.21 秒は、コマが 5 つだけで着地が 34.5 m 先）。
    着地の時刻は、当てはめに成功した印も兼ねていつも残す（``rallies._fitted``）。
    """
    for s in shots:
        if s.speed_kmh is None or s.hit_point is None or possible_hit(s.hit_point):
            continue
        s.note = f"打点が人の打てない所（計算の速さ {s.speed_kmh:.0f} km/h）・{s.note}"
        s.speed_kmh = s.speed_ci_low_kmh = s.speed_ci_high_kmh = None
        s.v0_x_mps = s.v0_y_mps = s.v0_z_mps = None
        s.hit_x_m = s.hit_y_m = s.hit_z_m = None
        if s.land_x_m is None or s.land_y_m is None or not possible_hit((s.land_x_m, s.land_y_m, 0.0)):
            s.land_x_m = s.land_y_m = None
    return shots


def _rally_progress(progress: Callable[[str], None], g: int, n_groups: int, shots: list[Shot], n_done: int) -> None:
    """1 ラリーの当てはめが終わったことを知らせる（並べて動かすと、終わる順はラリーの順と違う）。"""
    n_ok = sum(s.speed_kmh is not None for s in shots)
    progress(f"[進行] ラリー {g + 1}/{n_groups}：{len(shots)} 本（速さが出たもの {n_ok} 本、済み {n_done}/{n_groups}）")


def recorded_at(meta: VideoMeta) -> str | None:
    """動画を撮った日時（ISO 8601。動画のタグ ``creation_time`` など。なければ None）。日付ごとの記録（``history``）に使う。"""
    for k in ("com.apple.quicktime.creationdate", "creation_time"):
        if meta.tags.get(k):
            return str(meta.tags[k])
    return None


def summarize(shots: list[Shot]) -> dict[str, Any]:
    """種類ごとの本数・平均と最高の初速 [km/h]。``n_reliable`` は確かな初速の本数（0 なら、確かさの低いものだけで出した値）。

    画面には整数で出す。0.1 の位でそろえてから整数にすると、1 本ずつの表と 1 ずれることがある（66.51 → 66.5 → 66）ので、0.01 の位まで残す。
    """
    out: dict[str, Any] = {}
    for k in SHOT_TYPES:
        mine = [s for s in shots if s.shot_type == k]
        if not mine:
            continue
        v = [s.speed_kmh for s in reliable(mine)]
        out[k] = {"label": SHOT_TYPE_LABELS[k], "n": len(mine), "n_reliable": sum(is_reliable(s) for s in mine),
                  "mean_kmh": round(float(np.mean(v)), 2) if v else None,
                  "max_kmh": round(float(np.max(v)), 2) if v else None}
    return out


# =============================================================================
# 動画 1 本を解析する
# =============================================================================
def analyze_video(o: ShotListOptions, cfg: dict[str, Any], progress: Callable[[str], None] = print) -> dict[str, Any]:
    """動画 1 本のすべてのショットを解析し、``<出力先>/`` に書き出す。``shot_list.json`` の中身を返す。"""
    from smash_speed.pipeline import _camera_for_video

    t_start = time.time()
    timings: dict[str, float] = {}    # 段階ごとにかかった時間 [s]（F3 の速さの計測。``shot_list.json`` の ``timings_s``）
    t_mark = [t_start]

    def lap(name: str) -> None:
        now = time.time()
        timings[name] = round(timings.get(name, 0.0) + now - t_mark[0], 2)
        t_mark[0] = now

    out = Path(o.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    camera, _ = load_calibration(o.calib)        # まちがいは、時間のかかる動画の読み込みの前に知らせる
    meta = probe(o.video, o.capture_fps, cfg)
    check_video(meta, progress)
    camera = _camera_for_video(camera, meta)
    phys = PhysicsParams.from_config(cfg)
    lap("probe")

    onsets = hit_onsets(meta, cfg, out, o.audio, o.start_s, o.end_s) if o.use_audio else None
    if onsets is not None:
        progress(f"[進行] 打球音の候補 {len(onsets)} 個")
    lap("audio")
    tracknet, detector_note = o.tracknet, None
    try:
        det_path = tracknet_detections(o, out, progress) if tracknet is not None else o.detections
    except (OSError, RuntimeError, ValueError, AnalysisError) as e:
        if not o.tracknet_fallback:
            raise
        detector_note = f"学習したモデルで検出できなかったので、今の検出で探した（{str(e).strip()[-300:]}）"
        progress(f"[進行] {detector_note}")
        tracknet, det_path = None, o.detections
    if det_path is not None:
        det = load_detections(det_path, meta, o.start_s, o.end_s)
        warn_if_slow(det, meta, progress, camera_px_per_m(camera), camera_px_per_m_up(camera))
    else:
        det = detect_all(meta, cfg, o.start_s, o.end_s, o.roi, o.n_tracks, exclusive=False, progress=progress)
    lap("shuttle_detect")
    tracks = None
    if o.filter_tracks:
        det, tracks = shuttle_tracks(det, camera, cfg, pick=det_path is None, onsets=onsets)
        progress(f"[進行] シャトルらしい軌道 {int(tracks.selected.sum())} / {len(tracks)} 本"
                 f"（重なりを除く前 {int(tracks.keep.sum())} 本）")
    else:
        det = one_per_frame(det)
    det.to_csv(out / DETECTIONS_FILE, index=False)
    n_vis = int(det.visible.sum())
    if n_vis < 5:
        raise AnalysisError("シャトルがほとんど見つかりませんでした。",
                            ["コートとシャトルが写っている動画か、検出する範囲が正しいかを確かめてください。"]
                            + ([TRY_BASELINE_HINT] if tracknet is not None else []))
    progress(f"[進行] シャトルが見えたコマ {n_vis} / {len(det)}")
    lap("shuttle_tracks")

    # 選手の位置は打球を見つける前に出し、打った時刻にシャトルに届く選手から打球と打った側を確かめる
    # （``find_hits`` の ``players``）。当てはめでは打つ人の足元を打点の手がかりにする（``fit_shots`` の ``hitter_xy``）
    players_info = players = None
    if o.players or o.footwork:
        players_info = players_step(o, cfg, out, progress)
        if "error" not in players_info and (out / PLAYERS_FILE).exists():
            players = pd.read_csv(out / PLAYERS_FILE)
        lap("players")
    hits = find_hits(det, meta.capture_fps, onsets, camera=camera, rally_gap_s=o.rally_gap_s,
                     players=players if o.hit_players else None)
    from smash_speed.drill import drill_kind_for

    drill_kind = drill_kind_for(o.video, out) if o.drill_hits == "auto" else None
    used_drill_hits = False
    if o.drill_hits == "on" or drill_kind is not None:
        picked = drill_shot_hits(det, meta.capture_fps, onsets, camera, players if o.hit_players else None, o.rally_gap_s,
                                 onset_sound(meta, out, o.audio) if onsets else None)
        if picked is not None:
            hits, used_drill_hits = picked, True
            progress("[進行] 基礎打ちの動画なので、続いた打ち合いの並びから打球を選んだ")
    progress(f"[進行] 打球 {len(hits)} 本")
    lap("hits")
    workers = o.workers or max(1, min(16, (os.cpu_count() or 2) - 1))
    joint_info: dict[str, Any] = {}
    # 前後にシャトルが見えていて向きの変化がなかった打球音は、当てはめが合わないショットの中にあれば確かめ直す（S33）
    hidden = unused_onsets(hits, onsets, det) if onsets and not used_drill_hits else None
    # 打球音のない向きの変化だけの打球は、前後が 1 本の飛行として合えば外す（S39）
    shots = analyze_hits(det, hits, camera, phys, cfg, o.rally_gap_s, workers=workers, progress=progress,
                         players=players if o.hitter_prior else None,
                         joint=(o.joint_options or JointOptions()) if o.joint_fit else None, joint_info=joint_info,
                         fit_backend=o.fit_backend, priors=o.priors, hidden=hidden,
                         merge_quiet=bool(onsets) and not used_drill_hits,
                         drop_landing=bool(onsets) and not used_drill_hits)
    lap("fit")
    rallies = split_rallies(shots, det, RallyOptions(max_gap_s=o.rally_gap_s), cfg.get("court"))
    write_shots(out / SHOTS_FILE, shots)
    write_rallies(out / RALLIES_FILE, rallies)
    moved = check_camera(meta, o.calib, o.start_s, o.end_s)
    if moved is not None:
        progress(f"[注意] {moved['text']}")
    lap("camera")

    info = {
        "video": str(Path(o.video).resolve()), "calib": str(Path(o.calib).resolve()), **provisional_fields(o.calib),
        "capture_fps": o.capture_fps, "fps": meta.capture_fps, "width": meta.width, "height": meta.height,
        "start_s": o.start_s, "end_s": o.end_s, "roi": o.roi, "video_warnings": meta.warnings, "recorded_at": recorded_at(meta),
        "camera_moved": moved,
        "audio": str(Path(o.audio).resolve()) if o.audio else None,
        "detector": "tracknet" if tracknet is not None else ("file" if o.detections is not None else "baseline"),
        "detections": str(Path(det_path).resolve()) if det_path is not None else None,
        "tracknet": str(Path(tracknet).resolve()) if tracknet is not None else None,
        "tracknet_threshold": o.tracknet_threshold if tracknet is not None else None,
        "tracknet_backend": _tracknet_backend(tracknet),
        "detector_note": detector_note,
        "used_audio": onsets is not None, "n_onsets": None if onsets is None else len(onsets),
        "n_frames": len(det), "n_visible": n_vis,
        "n_tracks": None if tracks is None else len(tracks),
        "n_tracks_kept": None if tracks is None else int(tracks.keep.sum()),
        "n_tracks_selected": None if tracks is None else int(tracks.selected.sum()),
        "drill_hits": used_drill_hits, "drill_kind": drill_kind,
        "n_hits": len(hits), "n_rallies": len(rallies),
        "hit_methods": pd.Series([h.method for h in hits], dtype=object).value_counts().to_dict(),
        "by_type": summarize(shots), "elapsed_s": round(time.time() - t_start, 1),
        "joint_fit": joint_info if o.joint_fit else None,
        "fit_backend": resolve_backend(o.fit_backend),   # 当てはめの計算の仕方（cpu・batch。ROADMAP F3e）
        "meta": run_metadata(),
    }
    if players_info is not None:
        info["players"] = players_info
        if players is not None:
            if pair_sides(players):
                n = assign_doubles(shots, players, det, camera, phys)["n"]
            else:
                n = attach_hitters(shots, players)
            write_shots(out / SHOTS_FILE, shots)
            info["players"]["n_hitters"] = n
            info["players"]["hitter_prior"] = o.hitter_prior
            progress(f"[進行] 打つ人の足元：{n} / {len(shots)} 本")
        rallies = rallies_with_players(shots, rallies, det, o, cfg, out, info, progress)
        if players is not None:
            doubles_step(shots, rallies, players, cfg, out, info, progress)
        if o.footwork and players is not None:
            info["footwork"] = footwork_step(shots, players, camera, cfg, out, (meta.width, meta.height), progress)
    info["elapsed_s"] = round(time.time() - t_start, 1)
    # レポートは shot_list.json を読むので先に書き、書き出しの時間を足して書き直す
    (out / SHOT_LIST_FILE).write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    write_stats(out, shots, rallies, cfg.get("court"))
    write_report(out, cfg.get("court"), shots, rallies)
    lap("write")
    info["elapsed_s"] = round(time.time() - t_start, 1)
    info["timings_s"] = timings
    (out / SHOT_LIST_FILE).write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    progress(f"[進行] 完了：{len(shots)} 本（{len(rallies)} ラリー）、{info['elapsed_s']:.0f} 秒")
    return info


def rallies_with_players(shots: list[Shot], rallies: list[Rally], det: pd.DataFrame, o: ShotListOptions,
                         cfg: dict[str, Any], out: Path, info: dict[str, Any],
                         progress: Callable[[str], None] = print) -> list[Rally]:
    """選手の位置（``players.csv``）が出たら、ラリーを区切り直して短いラリーを選手の動きで確かめる
    （``rallies.split_rallies`` の ``players``）。決まったラリーで ``shots.csv``・``rallies.csv`` を書き直し、``info`` の数を直す。
    ラリーごとの移動距離（``movement.json``・``players.json`` など）は、決まったラリーでいつも書き直す。選手の位置がなければ ``rallies`` をそのまま返す。
    """
    from smash_speed.movement import movement_brief, write_movement

    if "error" in info.get("players", {}) or not (out / PLAYERS_FILE).exists():
        return rallies
    players = pd.read_csv(out / PLAYERS_FILE)
    new = split_rallies(shots, det, RallyOptions(max_gap_s=o.rally_gap_s), cfg.get("court"), players=players)
    n_out = sum(s.rally_id is None for s in shots)
    info["players"]["n_shots_outside_rallies"] = n_out
    if n_out:
        progress(f"[進行] 選手の動きから、ラリーではない打球 {n_out} 本をラリーから外しました（{len(rallies)} → {len(new)} ラリー）")
    # 外す打球がなくても、ラリーの途中の構え直しで分かれることがあるので、いつも書き直す（一覧の画面・練習まとめが読む）
    write_shots(out / SHOTS_FILE, shots)
    write_rallies(out / RALLIES_FILE, new)
    info["n_rallies"] = len(new)
    # 選手の位置は当てはめの前（この解析のラリーが出る前）に出すので、ラリーごとの移動距離はここで、決まったラリーで書き直す
    if "movement" in info["players"]:
        info["players"]["movement"] = movement_brief(write_movement(out, players, cfg.get("court"), new))
        # ``players.json`` も、決まったラリーの値にする（書いたときは、まだないか、前の解析のラリーの値）
        path = out / PLAYERS_INFO_FILE
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["movement"] = info["players"]["movement"]
            path.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    return new


def footwork_step(shots: list[Shot], players: pd.DataFrame, camera: Camera, cfg: dict[str, Any], out: Path,
                  image_size: tuple[int, int], progress: Callable[[str], None] = print) -> dict[str, Any]:
    """``footwork.csv``・``footwork.json`` を書き、``shot_list.json`` に入れる短いまとめを返す（選手ごと）。
    失敗しても一覧は止めず、``error`` に理由を残す。"""
    from smash_speed.footwork import footwork_brief, write_footwork

    try:
        summary = write_footwork(out, shots, players, camera, cfg.get("court"), image_size)
    except Exception as e:  # noqa: BLE001
        progress(f"[注意] フットワークは出せませんでした：{e}")
        return {"error": str(e)}
    progress(f"[進行] フットワーク：{summary['n_shots']} 本")
    return {"players": footwork_brief(summary)}


def doubles_step(shots: list[Shot], rallies: list[Rally], players: pd.DataFrame, cfg: dict[str, Any], out: Path,
                 info: dict[str, Any], progress: Callable[[str], None] = print) -> None:
    """1 側に 2 人の選手がいたら、陣形・ローテーション・2 人の間を出して ``doubles.json``・``formation.csv`` を書き、
    ``shots.csv`` を陣形つきで書き直す。いなければ、前の解析の ``doubles.json`` を消す。"""
    movement = None
    if (out / "movement.json").exists() and "movement" in info.get("players", {}):
        movement = json.loads((out / "movement.json").read_text(encoding="utf-8"))
    summary = write_doubles(out, shots, rallies, players, cfg.get("court"), movement)
    if not summary:
        return
    write_shots(out / SHOTS_FILE, shots)
    info["players"]["doubles"] = doubles_brief(summary)
    h = summary["hitters"]
    progress(f"[進行] ダブルス：打った人 {h['n']} / {h['n_shots']} 本（確かでないもの {h['n_low_conf']} 本）")


def players_step(o: ShotListOptions, cfg: dict[str, Any], out: Path, progress: Callable[[str], None] = print
                 ) -> dict[str, Any]:
    """選手の位置を ``players.csv`` に書き、``shot_list.json`` に入れる要約を返す。

    ショットの一覧は選手がいなくても出せるので、モデルが取れない・動かないときは一覧を止めず、``error`` に理由を残す。
    """
    progress("[進行] 選手を検出しています")
    try:
        po = replace(o.player_options or PlayerOptions(), per_side=1 if o.doubles == "off" else 0,
                     auto_each_side=o.doubles == "on")
        p = analyze_players(o.video, o.calib, out, cfg, po, o.start_s, o.end_s, o.capture_fps, progress=progress)
    except Exception as e:  # noqa: BLE001  （モデルの取得の失敗・onnxruntime の失敗など）
        progress(f"[注意] 選手の位置は出せませんでした：{e}")
        return {"error": str(e)}
    progress(f"[進行] 選手の位置：手前 {p['coverage']['h']:.0%}・奥 {p['coverage']['o']:.0%} のコマ"
             + ("（ダブルスとして 2 人を追いました）" if max(p.get("per_side", {}).values(), default=0) >= 2 else ""))
    return {"doubles_mode": o.doubles,
            **{k: p[k] for k in ("n_frames", "coverage", "per_side", "provider", "detect_s", "movement") if k in p}}


def main(argv: list[str] | None = None) -> None:
    import argparse

    from smash_speed.config import load_config

    ap = argparse.ArgumentParser(description="動画 1 本のすべてのショットを、種類・初速つきで一覧にする")
    ap.add_argument("video", type=Path)
    ap.add_argument("--calib", type=Path, required=True, help="calibration.json")
    ap.add_argument("--out", type=Path, required=True, help="出力先のフォルダ")
    ap.add_argument("--capture-fps", type=float, default=None, help="実際の撮影 fps（スロー動画のとき）")
    ap.add_argument("--start", type=float, default=None, help="解析する区間の始まり [s]")
    ap.add_argument("--end", type=float, default=None, help="解析する区間の終わり [s]")
    ap.add_argument("--audio", type=Path, default=None, help="別の音声ファイル（WAV）")
    ap.add_argument("--no-audio", action="store_true", help="打球音を使わない")
    ap.add_argument("--all-tracks", action="store_true", help="シャトルらしい軌道に絞り込まない")
    ap.add_argument("--players", action="store_true", help="選手の位置も出す（players.csv）")
    ap.add_argument("--doubles", choices=["auto", "on", "off"], default="auto",
                    help="--players のとき：auto は両側とも 2 人いればダブルス、on は 2 人いる側を 2 人とも追う、off は 1 側 1 人")
    ap.add_argument("--no-hitter-prior", action="store_true", help="打つ人の足元を打点の手がかりにしない")
    ap.add_argument("--footwork", action="store_true",
                    help="ショットごとのフットワークと出来の目安も出す（footwork.csv。選手の位置も出す）")
    ap.add_argument("--no-hit-players", action="store_true", help="打球を見つけるのに選手の位置を使わない")
    ap.add_argument("--drill-hits", choices=["auto", "on", "off"], default="auto",
                    help="打球を基礎打ちの見つけ方で探す（auto：練習の種類が分かっている動画だけ）")
    ap.add_argument("--detections", type=Path, default=None,
                    help="自前の検出の代わりに使う検出 CSV（tracknet_train detect の detections.csv など）")
    ap.add_argument("--tracknet", type=Path, default=None, help="学習したモデル（model.pt）で全コマを検出して使う")
    ap.add_argument("--tracknet-threshold", type=float, default=TRACKNET_THRESHOLD)
    ap.add_argument("--baseline-detector", action="store_true",
                    help="設定の学習したモデル（detection.shot_list_model）を使わず、今の検出で探す")
    ap.add_argument("--joint-fit", action="store_true",
                    help="ラリーの中のショットをつないでまとめて当てはめ直す（終端速度も長いショットから求める）")
    ap.add_argument("--no-estimate-vt", action="store_true", help="--joint-fit で、終端速度は設定の値のままにする")
    ap.add_argument("--serve-depth", type=float, nargs=2, default=None, metavar=("MEAN", "SD"),
                    help="ラリーの最初の打球をサーブとみなし、打点のネットからの深さの目安（平均・標準偏差 [m]）にする"
                         "（打つ人の足元が分かるショットは足元を使う）")
    ap.add_argument("--receiver-end", type=float, nargs="?", const=1.0, default=None, metavar="SIGMA",
                    help="次に打つ人の足元を、飛行の終わりの目安にする（--players と一緒に。水平の不確かさ [m]、既定 1.0）")
    ap.add_argument("--fit-backend", default="auto", choices=["auto", "cpu", "batch"],
                    help="当てはめの計算の仕方（cpu：1 本ずつプロセスで並べる、batch：まとめて解く、auto：batch が使えれば batch）")
    ap.add_argument("--config", type=Path, default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    tracknet, fallback = choose_tracknet(a.tracknet, a.detections, a.baseline_detector, cfg)
    info = analyze_video(ShotListOptions(a.video, a.calib, a.out, a.capture_fps, a.start, a.end, audio=a.audio,
                                         use_audio=not a.no_audio, filter_tracks=not a.all_tracks,
                                         players=a.players, doubles=a.doubles, hitter_prior=not a.no_hitter_prior,
                                         hit_players=not a.no_hit_players, drill_hits=a.drill_hits, footwork=a.footwork, detections=a.detections,
                                         tracknet=tracknet, tracknet_threshold=a.tracknet_threshold,
                                         tracknet_fallback=fallback, joint_fit=a.joint_fit,
                                         joint_options=JointOptions(estimate_vt=not a.no_estimate_vt),
                                         fit_backend=a.fit_backend,
                                         priors=ShotPriors(serve_depth_m=None if a.serve_depth is None
                                                           else tuple(a.serve_depth), receiver_sigma_m=a.receiver_end)),
                cfg)
    print("、".join(f"{v['label']} {v['n']} 本" + (f"（最高 {v['max_kmh']:.0f} km/h）" if v["max_kmh"] else "")
                   for v in info["by_type"].values()))


if __name__ == "__main__":
    import sys

    if (sys.stdout.encoding or "").lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    main()
