"""ショットごとのフットワーク（スプリットステップ・反応の速さ・移動・戻り・ジャンプ）と、ショットの出来の目安の点数。

入力は、ショットの一覧（``shots.csv``。ラリー・打った側・打点・着地点）と選手の位置（``players.csv``。
``players.ground_jumps`` の後）と、キャリブレーションのカメラ。1 行は「そのショットを打った選手」の、
相手の 1 本前のショット（受けた球）を打たれてから自分が打つまでと、打った後の動き。

- **スプリットステップ**：相手が打つ少し前〜直後（``split_window_s``）に、足が小さく床から浮いたか。
  枠の下の辺（足）・上の辺（頭）が、そのコマの前後 0.15〜0.45 秒の中央値をつないだ基準（短い跳びは基準に入らない）より
  上がった分を、その位置の 1 m の縦の長さ [px] で割って「浮いた高さ」にする（足と頭の小さい方。足だけ・頭だけの
  動きは踏み込み・伸び上がりなので数えない）。``split_min_m``〜``split_max_m`` の山があればスプリットステップ、その時刻と
  相手の打った時刻の差（負なら打つ前）を出す。基準は前後の範囲を半分ずつに分けた 4 つの中央値に当てた 2 次式で、
  動き出し・止まり（加速）の位置の変わりも追う（S10。直線だと浮いた高さに混ざる）。枠の揺れが大きい選手で、山が
  その選手の足の揺れの ``split_noise_k`` 倍以下なら、揺れと分けられないので決めない（空欄。S16）。
- **反応の速さ**：相手が打ってから、打つ所（自分が打った時の足元）へ向かって ``react_mps`` より速く
  ``react_hold_s`` 続けて動き出すまで [s]。打つ所へ向かう向き（速度と打つ所への向きのなす角の cos が
  ``toward_cos`` 以上）だけを数える。負なら相手が打つ前に動き出した（読んでいた）。相手が打つ ``react_lead_s`` 前から
  もう打つ所へ向かって動いていたら、前の動きの続きなので空欄（練習の続けて打つ球に多い）。
  位置の揺れが大きい選手（奥の選手・低いカメラ）は、揺れに合わせた高い速さ（2 倍まで）で動き出しを確かめてから、
  ``react_mps`` を上回り続けていた始めまで戻って時刻にする（``react_factor``。S3）。
- **移動**：相手が打ってから自分が打つまでの移動距離と最高の速さ（``movement`` と同じならし方。足元の揺れが床の上で
  大きい奥の選手（``players.foot_noise_m``）ほど最高の速さを強くならす。K3）。ならしで削れた山の分は
  ``peak_restore`` で戻す（S1）。移動距離は、ならしで窓の両端が内側へ寄った分を ``_end_gain`` で足す（S5）。
- **準備の時間**：打つ所（打った時の足元）から ``arrive_m`` 以内に着いてから打つまで [s]。
- **戻り**：打った時の足元から、そのラリーでいちばん長くいた所（``base``。ラリーの間の足元の中央値）までの距離と、
  次に相手が打つまでに ``recover_m`` 以内へ戻るのにかかった時間 [s]（戻れなければ空欄）。
- **ジャンプ**：打つ前後（``jump_window_s``）の浮いた高さの最大と、``jump_min_m`` を超えたか（跳んで打ったか）。
  ``players.ground_jumps`` が跳んでいるとしたコマがあれば、それも跳んだとする。

浮いた高さは小さい（スプリットステップは 5〜12 cm、4K の奥の選手で数 px）ので、確かでないことがある。
窓の中に、枠が画面の端に付いたコマ（体が切れている）、位置が出ていないコマ・補ったコマ・足元が不確かなコマ
（``players.uncertain_feet``。ネットの帯・ほかの選手の枠）が多いときは
``uncertain`` を真にして、理由を ``uncertain_reason`` に書く。まとめ（``footwork.json``）は確かな行だけで出す。

**ショットの出来の目安**（``quality``、0〜100）は、決まった項目の点（それぞれ 0〜1）の平均。学習はしない。
項目と、その種類で使うかどうかは ``QUALITY_TERMS``・``quality_terms`` に書いた（``docs/footwork.md`` にも）。

``write_footwork`` が ``footwork.csv``（1 ショット 1 行）と ``footwork.json``（選手ごと・ラリーごとのまとめ）を書く。
``python -m smash_speed.footwork <ショットの一覧の出力先>`` で書き直せる（``players.csv`` と ``shot_list.json`` の
キャリブレーションを使う）。
"""

from __future__ import annotations

import json
import math
import pickle
from dataclasses import asdict, astuple, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from smash_speed.camera import Camera
from smash_speed.movement import MovementOptions, _smooth, position_jitter, restored_peak, smooth_track
from smash_speed.shots import Shot

FOOTWORK_CSV = "footwork.csv"
FOOTWORK_FILE = "footwork.json"


@dataclass
class FootworkOptions:
    """フットワークの条件。"""

    # 浮いた高さの基準にする、前後の範囲（そのコマから inner〜outer 秒離れた所の中央値）[s]
    lift_gap_s: tuple[float, float] = (0.15, 0.45)   # スプリットステップ（0.2〜0.3 秒浮く）
    jump_gap_s: tuple[float, float] = (0.3, 0.75)    # ジャンプ（0.5 秒ほど浮く）
    split_window_s: tuple[float, float] = (-0.45, 0.2)  # 相手が打った時刻からの、スプリットステップを探す範囲 [s]
    split_min_m: float = 0.04       # これより高く浮いたらスプリットステップ [m]
    split_max_m: float = 0.25       # これより高いのはスプリットステップではない（ジャンプ）[m]
    split_max_mps: float = 2.5      # 相手が打った時にこれより速く動いていたら、スプリットステップは決めない（空欄）[m/s]
    split_max_depth: float = 0.03   # 枠の高さが前後の基準からこの割合より変わったコマは浮いたとみなさない
    # 動きながらのスプリットステップ（S10）：前後の基準を直線でつなぐと、動き出し・止まりの位置の変わりが浮いた高さに
    # 混ざる（角の低いカメラの見落としの主な原因）。True なら、スプリットステップの浮いた高さ（列 ``lift``）は
    # 2 次式の基準（``_quad_baseline``）で加速を追い、``split_max_depth`` で落とさない（2 次式の基準が動きを追う。
    # 枠の高さはコマごとに 1〜2 % 揺れる（実動画）ので、残すと本当の跳びも落とす）。跳んだコマの足元を補う所は
    # 前のとおり直線の基準と ``split_max_depth`` で見る（2 次式にすると角のカメラの反応の速さが悪くなった）
    split_quadratic: bool = True
    # 跳んだコマの足元の補い（S12）：浮いた高さ 1 m あたりの足元の床の位置のずれ（``lift_sensitivity``）がこれ以下の
    # コマは、直線の基準に加えて 2 次式の基準でも浮いたときだけ補う。ずれにくい（高い・遠い）カメラでは、動き出しの
    # 加速を直線の基準が追えずに出る見かけの浮きが高さに大きく出て、動いている所を補って消していた（合成の横のカメラ
    # 3.1〜3.6 で、移動距離の 90% 点 0.44 → 0.28 m）。ずれやすい低いカメラ（角の合成 3〜7.5、実動画 4〜18）は
    # 跳んだのを補い漏らす方が痛いので、前のとおり直線の基準だけで見る。0 で使わない
    fill_both_max_sens: float = 4.0
    # 頭の揺れの許し（S13）：スプリットステップの浮いた高さは足と頭の小さい方なので、枠の上の辺だけのコマごとの揺れ
    # （実動画で 1.2〜2 cm）がそのまま低めに出て、本当の跳びを見落とす（合成の揺れ 1.2% で角の再現率 0.97 → 0.91）。
    # 頭の浮いた高さに、その選手の頭だけの揺れ（``_head_noise`` から足の揺れを二乗で引いた分）の ``split_head_slack_k`` 倍
    # （``split_head_slack_max_m`` まで）を足してから比べる。足だけが上がったのを通さないよう、``split_head_smooth_s`` で
    # ならした頭 + ``split_head_confirm_m`` を上限にする（前の高さより下げはしない）。``split_head_slack_k`` 0 で前のとおり
    split_head_slack_k: float = 1.5
    split_head_slack_max_m: float = 0.03
    split_head_smooth_s: float = 0.1
    split_head_confirm_m: float = 0.02
    # 揺れの大きい選手のスプリットステップ（S16）：足の枠のゆっくりした揺れは、跳びと同じ形で枠ごと上下するので、
    # 揺れ 2〜3 倍（低いカメラの奥の選手に近い）では跳んでいない窓のいちばん高い浮きも 5〜7 cm 出て、適合率が 0.77〜0.82 に
    # 下がっていた。閾値を上げても、本当の跳び（5〜12 cm）を同じだけ落として F1 は上がらない。そこで、いちばん高い浮きが
    # その選手の足の浮いた高さのコマごとの揺れ（``_frame_noise``）の ``split_noise_k`` 倍以下なら、決めない（空欄）。
    # 揺れが 2 cm より小さい選手（実動画は 0.6〜1.2 cm、合成の 0〜1 倍）では ``split_min_m`` より下なので変わらない。0 で使わない
    split_noise_k: float = 2.0
    react_mps: float = 1.0          # これより速く動いたら動き出したとみなす [m/s]
    react_hold_s: float = 0.1       # その速さが続く長さ [s]
    react_lead_s: float = 0.2       # 相手が打つこれだけ前からの動き出しも数える（読んで動いた）[s]
    react_max_s: float = 1.0        # 相手が打ってからこれより遅い動き出しは探さない [s]
    toward_cos: float = 0.3         # 打つ所へ向かっているとみなす向き（cos）
    arrive_m: float = 0.4           # 打つ所からこれ以内に来たら「着いた」[m]
    recover_m: float = 0.6          # ラリーでいちばんいた所からこれ以内に来たら「戻った」[m]
    recover_max_s: float = 1.5      # 次に相手が打たないときに戻りを探す長さ [s]
    no_prev_s: float = 1.0          # 受けた球がない（サーブ）ときに移動・準備を見る、打つ前の長さ [s]
    jump_window_s: tuple[float, float] = (-0.35, 0.15)  # 打った時刻からの、ジャンプを探す範囲 [s]
    jump_min_m: float = 0.1         # これより高く浮いたらジャンプ [m]（IMG_5109 13.8 s の跳んだスマッシュが 14 cm）
    # いちばん高く浮いたコマの枠の高さが、前後の基準からこの割合より変わっていたら、カメラへ近づいた・離れた動きと
    # 跳んだのとが分けられないので、ジャンプは出さない（空欄）
    jump_max_depth: float = 0.03
    # 跳んで打ったかの 2 次式の基準（S14）：直線の基準は、走ってきて止まりながら跳ぶ所で位置の変わりを追えず、
    # 浮いた高さが大きく外れて（合成の角のカメラで 0.32 m 跳んで −0.3 m）枠の高さも基準から 5〜30% 変わり、
    # スマッシュの 6〜8 割が空欄になっていた。True なら、跳んだか・その高さはスプリットステップと同じ 2 次式の基準
    # （``_quad_baseline``）で見て、枠の高さが ``jump_quad_max_depth`` より変わっていたら空欄、``jump_quad_min_m`` より
    # 高ければ跳んだとする。足元の飛びで最高の速さを戻さない所（``restore_jump_m``）は前のとおり直線の基準
    jump_quadratic: bool = True
    jump_quad_max_depth: float = 0.06
    jump_quad_min_m: float = 0.12
    edge_px: float = 3.0            # 枠が画面の端からこれ以内なら、体が切れているかもしれない [px]
    max_missing: float = 0.3        # 窓の中の、位置が出ていないコマの割合の上限
    max_interpolated: float = 0.3   # 同・補ったコマの割合の上限
    # 足元の確かさ（I5。``players.uncertain_feet``・``foot_noise_m``）を使う（K3）。``foot_noise_m`` のない古い
    # ``players.csv`` でも、カメラと枠があればここで出し、奥の選手ほど最高の速さを強くならす（``movement``）
    use_foot_noise: bool = True
    max_foot_uncertain: float = 0.3  # 窓の中の「足元が不確か」のコマの割合の上限
    max_prev_gap_s: float = 2.5     # ラリーが分からないとき、受けた球とみなす 1 本前のショットまでの間隔の上限 [s]
    # 最高の速さの、ならしで削れた分の戻し（S1。``peak_restore``）。False なら前のとおり、ならした速さの山のまま
    restore_peak: bool = True
    restore_min_ratio: float = 0.6   # 戻す倍率の上限は 1 / これ（ならした山が本当の山のこの割合より小さいとはみなさない）
    restore_min_m: float = 0.3       # 山の前後の位置の差がこれより小さい本は戻さない（止まっていた本の揺れを大きくしない）[m]
    # ただし位置の揺れの大きい選手は、下限を窓の揺れ（``jitter_m``）のこの倍まで（``restore_min_max_m`` を超えない）上げる（S24）。
    # 0.5 m のままだと、0.4〜0.6 m の短く速い踏み込み（動いた本の 3%）を戻さず、揺れ 0 倍でも差の中央値が −1.2 m/s。揺れ 2〜3 倍の
    # 止まっていた本は位置の差が 0.2〜0.3 m 出るので、揺れで下限を上げないと高く出る（横 3 倍の最大 2.04 → 2.94 m/s）。0 で ``restore_min_m`` だけ
    restore_min_jitter_k: float = 5.0
    restore_min_max_m: float = 0.5
    restore_slack: float = 1.2       # 位置の差から出る上限（最小躍度なら 1.875 × 差 ÷ 長さ）の余裕の倍率
    restore_edge_s: float = 0.1      # 山が窓の端からこれ以内なら戻さない（山の形が窓で切れている）[s]
    # ただし山が窓の始め（受けた球を打たれた時刻）の側に近い本は、戻す分をこの倍率で戻す（S23）。こういう本は動いた本の 14% で、
    # 戻さないと揺れ 0 倍でも差の中央値が −0.7 m/s。1 倍だと角のカメラで戻しすぎる（90% 点 1.10 → 1.08、0.75 倍は 1.01）。
    # 打つ直前（窓の終わりの側）の山は、止まっていた本の揺れ・振りの分が混じるので戻さないまま。0 で前のとおり
    restore_edge_start_gain: float = 0.75
    restore_jump_m: float = 0.3      # 打つ前後（``jump_window_s``）にこれより高く浮いた本は戻さない（跳んだ所の足元の飛び）[m]
    # 揺れの大きい選手は、揺れで山の幅が広がって戻しすぎ（角のカメラの 3 倍で戻した本が +0.5 m/s）、揺れで山がもとから高く出るので、
    # 窓の位置の揺れ（``jitter_m``）が 1 つ目から 2 つ目 [m] へ大きくなるにつれて、戻す分を 1 → 0 倍に弱める（S19）。None で弱めない
    restore_jitter_m: tuple[float, float] | None = (0.07, 0.22)
    # 動き出しの確かめ（S3）：位置の揺れ（``movement.position_jitter``）が ``react_jitter_ref_m`` より大きい選手は、
    # 速さ ``react_mps`` × 揺れ / react_jitter_ref_m（``react_max_factor`` 倍まで）を続けて超えた所を
    # 動き出しと確かめ、時刻はそこから ``react_mps`` を上回り続けていた始めまで戻す。0 で使わない。
    # 合成の揺れ 2〜3 倍（0.05〜0.14 m）で、揺れの速さの山を動き出しとして 0.1〜0.15 秒早く出していた
    react_jitter_ref_m: float = 0.04
    react_max_factor: float = 2.0
    # 動き出しの時刻の詰め（S4）：ならした速さ（``peak_smooth_s``）は動き出しの前へ広がり、1 m/s を 1〜2 コマ早く超える。
    # 見つけた時刻から ``react_refine_max_s`` まで後ろへ、弱くならした位置（標準偏差 ``react_refine_sigma_s``）の速さが
    # ``react_mps`` を超えて打つ所へ向かう最初のコマを探す。0 で使わない
    react_refine_sigma_s: float = 0.03
    react_refine_max_s: float = 0.1
    # 移動距離の窓の端の戻し（S5）：ならした位置（標準偏差 σ = ``dist_sigma_s``）は、窓の端（相手が打った所・打つ所）の
    # 曲がり角で内側へ σ²/2 × 加速度ほど寄り、1 本ごとの移動距離が 0.16〜0.24 m 短く出る。端の位置をその
    # ``dist_end_k`` 倍だけ戻した分のうち、動きの向きに沿って道のりを延ばす分を足す。0 で使わない
    dist_end_k: float = 0.8
    dist_end_dir_s: float = 0.15     # 端の動きの向きを見る長さ [s]
    # 揺れの大きい選手は、揺れで道のりが長く出る分が短めを打ち消すので、窓の位置の揺れ（``jitter_m``）が
    # 1 つ目から 2 つ目 [m] へ大きくなるにつれて、端の戻しを 1 → 0 倍に弱める（S18）。None で弱めない
    dist_end_jitter_m: tuple[float, float] | None = (0.07, 0.18)
    # 打つときに枠が横へずれる分（腕・ラケット）も道のりを長くする。床の上の揺れ（``jitter_m``）は奥行きの向きで大きく出るので、
    # 横のカメラではこれが小さく、弱まらない（揺れ 3 倍で +0.06〜+0.10 m）。画面の横の足元の揺れ ÷ 枠の高さ（``jitter_rel``）が
    # 1 つ目から 2 つ目へ大きくなるにつれても 1 → 0 倍に弱め、小さい方を使う（S21）。None で使わない
    dist_end_jitter_rel: tuple[float, float] | None = (0.008, 0.035)
    # 戻りを見る位置のならし（S8）：移動距離用のならした位置（0.2 秒、揺れの大きい選手は 0.4 秒まで）は、ラリーで
    # いちばんいた所へ短く立ち寄った所を丸めて、戻った時刻が遅れる・戻っていないことになる。戻りは中央値の後に
    # 標準偏差 ``recover_sigma_s`` だけならした位置で見る。0 で前のとおり（移動距離用の位置）
    recover_sigma_s: float = 0.03

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# =============================================================================
# 選手ごとの位置・浮いた高さ
# =============================================================================
def _odd(n: float) -> int:
    return max(1, int(round(n)) | 1)


def _window_medians(t: np.ndarray, v: np.ndarray, lo: np.ndarray, hi: np.ndarray, finite_t: bool = False
                    ) -> tuple[np.ndarray, np.ndarray]:
    """各コマの範囲 ``lo[i]:hi[i]`` の、``v`` の中央値と ``t`` の平均。空欄でない ``v`` が 2 つない範囲は NaN。

    ``finite_t`` なら ``t`` の平均も空欄でない所だけでとる。同じ長さの範囲をまとめて計算する（1 コマずつ
    計算したのと同じ値になる）。"""
    med, mid = np.full(len(t), np.nan), np.full(len(t), np.nan)
    n_ok = np.concatenate([[0], np.cumsum(np.isfinite(v))])
    size = hi - lo
    use = np.maximum(n_ok[hi] - n_ok[lo], 0)
    whole = (use == size) & (size >= 2)
    for m in np.unique(size[whole]):
        k = np.flatnonzero(whole & (size == m))
        w = lo[k][:, None] + np.arange(m)
        med[k] = np.median(v[w], axis=1)
        mid[k] = np.mean(t[w], axis=1)
    for i in np.flatnonzero((use >= 2) & ~whole):       # 空欄のまじる範囲
        x, tx = v[lo[i]:hi[i]], t[lo[i]:hi[i]]
        ok = np.isfinite(x)
        med[i] = np.median(x[ok])
        mid[i] = np.mean(tx[ok] if finite_t else tx)
    return med, mid


def _gap_baseline(t: np.ndarray, v: np.ndarray, inner_s: float, outer_s: float) -> np.ndarray:
    """各コマの値の基準：前（``t − outer_s``〜``t − inner_s``）と後（``t + inner_s``〜``t + outer_s``）の中央値を、
    それぞれの時刻の真ん中で直線につないだ所。真ん中（``± inner_s``）は見ないので、短い跳びは基準に入らず、
    一定の速さの動きは基準が追う。片方しかなければその中央値。"""
    ml, tl = _window_medians(t, v, np.searchsorted(t, t - outer_s), np.searchsorted(t, t - inner_s))
    mr, tr = _window_medians(t, v, np.searchsorted(t, t + inner_s, "right"), np.searchsorted(t, t + outer_s, "right"))
    out = np.where(np.isfinite(ml), ml, mr)
    k = np.flatnonzero(np.isfinite(ml) & np.isfinite(mr))
    out[k] = ml[k] + (mr[k] - ml[k]) * (t[k] - tl[k]) / (tr[k] - tl[k])
    return out


def _quad_baseline(t: np.ndarray, v: np.ndarray, inner_s: float, outer_s: float) -> np.ndarray:
    """``_gap_baseline`` の 2 次式の形（S10）：前後の範囲をそれぞれ半分に分けた 4 つの中央値に 2 次式を当てた所。

    動き出し・止まり（加速する動き）で、直線の基準は位置の変わりを追いきれず、浮いた高さに混ざる（角の低いカメラで
    カメラへ向かって動き出しながら跳ぶと、8 cm 跳んでも 0〜1 cm しか出なかった）。4 つそろわないコマは直線の基準。"""
    mid = (inner_s + outer_s) / 2
    pieces = [(-outer_s, -mid), (-mid, -inner_s), (inner_s, mid), (mid, outer_s)]
    n = len(t)
    tau = np.full((n, 4), np.nan)
    med = np.full((n, 4), np.nan)
    for k, (a, b) in enumerate(pieces):
        med[:, k], mid_t = _window_medians(t, v, np.searchsorted(t, t + a), np.searchsorted(t, t + b), finite_t=True)
        tau[:, k] = mid_t - t
    out = _gap_baseline(t, v, inner_s, outer_s)
    full = np.isfinite(tau).all(axis=1) & np.isfinite(med).all(axis=1)
    if full.any():
        T, M = tau[full], med[full]
        A = np.stack([np.ones_like(T), T, T * T], axis=2)            # (m, 4, 3)
        AtA = np.einsum("nki,nkj->nij", A, A)
        Atb = np.einsum("nki,nk->ni", A, M)
        ok = np.abs(np.linalg.det(AtA)) > 1e-12
        coef = np.full((len(T), 3), np.nan)
        if ok.any():
            coef[ok] = np.linalg.solve(AtA[ok], Atb[ok][:, :, None])[:, :, 0]
        idx = np.flatnonzero(full)
        out[idx[ok]] = coef[ok, 0]
    return out


def _lift_parts(g: pd.DataFrame, camera: Camera, inner_s: float, outer_s: float, quadratic: bool = False
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """枠の下の辺（足）と上の辺（頭）が、前後の基準より上がった高さ [m] と、枠の高さの基準からの変わり方（各コマ）。"""
    t = g["t"].to_numpy(float)
    baseline = _quad_baseline if quadratic else _gap_baseline
    base = {c: baseline(t, g[c].to_numpy(float), inner_s, outer_s) for c in ("x", "y", "v", "y0")}
    X0 = np.column_stack([base["x"], base["y"], np.zeros(len(g))])
    ok = np.isfinite(X0).all(axis=1)
    ppm = np.full(len(g), np.nan)
    if ok.any():
        X = X0[ok]
        ppm[ok] = camera.project(X)[:, 1] - camera.project(X + [0.0, 0.0, 1.0])[:, 1]   # 1 m の縦の長さ [px]
    with np.errstate(invalid="ignore", divide="ignore"):
        foot = np.where(ppm > 0, (base["v"] - g["v"].to_numpy(float)) / ppm, np.nan)
        head = np.where(ppm > 0, (base["y0"] - g["y0"].to_numpy(float)) / ppm, np.nan)
        # 枠の高さの、基準からの変わり方。跳んでも枠の高さはほぼ変わらず、カメラへ近づく・離れると変わる
        h = (g["v"] - g["y0"]).to_numpy(float)
        depth = np.abs(h / (base["v"] - base["y0"]) - 1)
    return foot, head, depth


def _lift(g: pd.DataFrame, camera: Camera, inner_s: float, outer_s: float, with_depth: bool = False,
          quadratic: bool = False) -> Any:
    """枠の下の辺（足）と上の辺（頭）が、前後の基準（``_gap_baseline``。``quadratic`` なら ``_quad_baseline``）より
    上がった高さの小さい方 [m]。

    跳ぶと足も頭も同じだけ上がる。足だけ（踏み込み・足を上げる）、頭だけ（伸び上がる）の動きは小さい方で落ちる。
    画像の上の差 [px] を、基準の床の位置での 1 m の縦の長さ [px] で割って高さにする。"""
    foot, head, depth = _lift_parts(g, camera, inner_s, outer_s, quadratic)
    lift = np.fmin(foot, head)
    if with_depth:
        return lift, depth
    # 1 コマだけの外れ（足を開いた・枠の揺れ）を落とす
    return median_filter(np.nan_to_num(lift), 3, mode="nearest") if len(lift) >= 3 else lift


def _split_lift(foot: np.ndarray, head: np.ndarray, fps: float, o: FootworkOptions) -> np.ndarray:
    """スプリットステップの浮いた高さ [m]：足と、揺れの分を許した頭（S13。``split_head_slack_k``）の小さい方。"""
    if o.split_head_slack_k <= 0:
        return np.fmin(foot, head)
    plain = np.fmin(foot, head)
    # 足の揺れが頭の揺れ以上（揺れの大きい選手）なら、見落としより誤りが増えるので許さない
    sig = float(np.sqrt(max(0.0, _head_noise(foot, head) ** 2 - _frame_noise(foot) ** 2)))
    slack = min(o.split_head_slack_max_m, o.split_head_slack_k * sig)
    lift = np.fmin(foot, head + slack)
    if o.split_head_confirm_m > 0:
        # 頭が続けて上がっていないのに足だけ上がったコマは通さない（前の高さより下げはしない）
        n = _odd(o.split_head_smooth_s * fps)
        smooth = pd.Series(head).rolling(n, center=True, min_periods=1).mean().to_numpy(float) if n > 1 else head
        lift = np.fmax(plain, np.fmin(lift, smooth + o.split_head_confirm_m))
    return lift


def _head_noise(foot: np.ndarray, head: np.ndarray) -> float:
    """頭（枠の上の辺）だけのコマごとの揺れの見積もり [m]：頭と足の浮いた高さの差の 2 階差分の MAD から。

    跳んでも、選手が動いても差はなめらかにしか変わらないので、コマごとに揺れるのは頭の向き・腕の上げ下げの分。
    合成の ``height_noise`` 0.012 で 2.2〜2.5 cm、0 で 0.03 cm 以下。実動画は 1.2〜2.0 cm。"""
    return _frame_noise(head - foot)


def _frame_noise(v: np.ndarray) -> float:
    """コマごとの揺れの標準偏差の見積もり：2 階差分の MAD ÷ √6（なめらかな動きは 2 階差分にほとんど残らない）。"""
    dd = np.diff(v[np.isfinite(v)], 2)
    if len(dd) < 10:
        return 0.0
    return 1.4826 * float(np.median(np.abs(dd - np.median(dd)))) / np.sqrt(6)


def lift_sensitivity(g: pd.DataFrame, camera: Camera) -> np.ndarray:
    """足が床から浮いた高さ 1 m あたりの、足元の床の位置のずれ [m/m]（各コマ）。

    高さ h の足を床にあると見ると、カメラから遠ざかる向きへ「カメラからの水平の距離 × h ÷ (カメラの高さ − h)」
    ずれるので、h が小さいときは「水平の距離 ÷ カメラの高さ」。低いカメラ・遠い選手ほど大きい。"""
    C = np.asarray(camera.center, float).ravel()
    if not C[2] > 0:
        return np.full(len(g), np.inf)
    return np.hypot(g["x"].to_numpy(float) - C[0], g["y"].to_numpy(float) - C[1]) / C[2]


def player_tracks(players: pd.DataFrame, camera: Camera | None = None, image_size: tuple[int, int] | None = None,
                  o: FootworkOptions | None = None, mo: MovementOptions | None = None
                  ) -> dict[tuple[str, int], pd.DataFrame]:
    """選手ごとの、ならした位置・速さ・速度・浮いた高さ・画面の端の印（1 コマ 1 行）。

    浮いた所（``split_min_m`` より高い）は、足元の床の位置が浮いた分だけ遠くへずれる（低いカメラでは 10 cm で
    1 m ほど）ので、前後の床にいたコマから補ってからならす。カメラがなければ浮いた高さは空欄。
    """
    o = o or FootworkOptions()
    out: dict[tuple[str, int], pd.DataFrame] = {}
    if players is None or players.empty:
        return out
    if image_size is None and camera is not None:
        image_size = (int(camera.width), int(camera.height))
    for (side, player), g in players.groupby(["side", "player"]):
        g = g.dropna(subset=["x", "y"]).sort_values("t").reset_index(drop=True)
        if len(g) < 3:
            continue
        t = g["t"].to_numpy(float)
        step = np.diff(t)
        fps = 1.0 / float(np.median(step)) if len(step) and np.median(step) > 0 else 30.0
        has_box = all(c in g for c in ("u", "v", "x0", "y0", "x1", "y1"))
        split_unsure = 0.0
        if camera is not None and has_box:
            lift, depth = _lift(g, camera, *o.lift_gap_s, with_depth=True)
            # 枠の高さが変わったコマ（カメラへ近づく・離れる動き）は浮いたとみなさない
            lift = median_filter(np.nan_to_num(np.where(depth <= o.split_max_depth, lift, 0.0)), 3, mode="nearest")
            fill_lift = lift
            if o.split_quadratic or o.fill_both_max_sens > 0:
                qfoot, qhead, qdepth = _lift_parts(g, camera, *o.lift_gap_s, quadratic=True)
                qlift = np.fmin(qfoot, qhead)
                if o.fill_both_max_sens > 0:
                    # ずれにくいコマは、2 次式の基準でも浮いたときだけ補う（S12）
                    qfill = median_filter(np.nan_to_num(np.where(qdepth <= o.split_max_depth, qlift, 0.0)), 3,
                                          mode="nearest")
                    both = lift_sensitivity(g, camera) <= o.fill_both_max_sens
                    fill_lift = np.where(both, np.fmin(lift, qfill), lift)
                if o.split_quadratic:
                    lift = median_filter(np.nan_to_num(_split_lift(qfoot, qhead, fps, o)), 3, mode="nearest")
                    # これ以下の浮きは揺れと分けられない（S16）
                    split_unsure = o.split_noise_k * _frame_noise(qfoot)
            jlift, jdepth = _lift(g, camera, *o.jump_gap_s, with_depth=True)
            jlift = median_filter(np.nan_to_num(jlift), 3, mode="nearest")
            jqlift, jqdepth = jlift, jdepth
            if o.jump_quadratic:
                # 跳んで打ったかは 2 次式の基準で見る（S14）
                jqlift, jqdepth = _lift(g, camera, *o.jump_gap_s, with_depth=True, quadratic=True)
                jqlift = median_filter(np.nan_to_num(jqlift), 3, mode="nearest")
        else:
            lift = fill_lift = jlift = jdepth = jqlift = jqdepth = np.full(len(g), np.nan)
        fixed = g.copy()
        if not o.use_foot_noise:
            fixed = fixed.drop(columns=[c for c in ("foot_noise_m",) if c in fixed])
        elif "foot_noise_m" not in fixed and camera is not None and has_box:
            from smash_speed.players import foot_noise_m

            fixed["foot_noise_m"] = foot_noise_m(fixed, camera)
        hop = np.nan_to_num(fill_lift) > o.split_min_m
        if hop.any() and (~hop).sum() >= 2:
            for c in ("x", "y"):
                fixed.loc[hop, c] = np.interp(t[hop], t[~hop], g[c].to_numpy(float)[~hop])
        s = smooth_track(fixed, mo)
        tr = pd.DataFrame({"t": t, "x": s["x"].to_numpy(float), "y": s["y"].to_numpy(float),
                           "speed": s["speed"].to_numpy(float), "peak_speed": s["peak_speed"].to_numpy(float),
                           "peak_sigma_s": s["peak_sigma_s"].to_numpy(float),
                           "dist_sigma_s": s["dist_sigma_s"].to_numpy(float),
                           "segment": s["segment"].to_numpy(int), "lift": lift, "jump_lift": jlift,
                           "jump_depth": jdepth, "jump_qlift": jqlift, "jump_qdepth": jqdepth,
                           "split_unsure_m": split_unsure})
        # 動き出しは弱くならした位置の速度で見る（強くならすと動き出しが 0.1 秒ほど早く出る）
        mo2 = mo or MovementOptions()
        px = np.empty(len(tr))
        py = np.empty(len(tr))
        for _, idx in tr.groupby("segment").groups.items():
            k = np.asarray(idx)
            px[k] = _smooth(fixed["x"].to_numpy(float)[k], fps, mo2.median_s, mo2.peak_smooth_s)
            py[k] = _smooth(fixed["y"].to_numpy(float)[k], fps, mo2.median_s, mo2.peak_smooth_s)
        tr["vx"], tr["vy"] = _velocity(tr.assign(x=px, y=py))
        # 動き出しの時刻の詰めに使う、弱くならした位置の速度（S4）
        if o.react_refine_sigma_s > 0:
            for _, idx in tr.groupby("segment").groups.items():
                k = np.asarray(idx)
                px[k] = _smooth(fixed["x"].to_numpy(float)[k], fps, mo2.median_s, o.react_refine_sigma_s)
                py[k] = _smooth(fixed["y"].to_numpy(float)[k], fps, mo2.median_s, o.react_refine_sigma_s)
            tr["vx_fine"], tr["vy_fine"] = _velocity(tr.assign(x=px, y=py))
        # 戻りを見る、弱くならした位置（S8）
        if o.recover_sigma_s > 0:
            for _, idx in tr.groupby("segment").groups.items():
                k = np.asarray(idx)
                px[k] = _smooth(fixed["x"].to_numpy(float)[k], fps, mo2.median_s, o.recover_sigma_s)
                py[k] = _smooth(fixed["y"].to_numpy(float)[k], fps, mo2.median_s, o.recover_sigma_s)
            tr["x_rec"], tr["y_rec"] = px.copy(), py.copy()
        # ならした位置の加速度（移動距離の窓の端の戻しに使う。S5）
        vx, vy = _velocity(tr)
        tr["ax"], tr["ay"] = _velocity(tr.assign(x=vx, y=vy))
        # 区間ごとの位置の揺れ（動き出しの確かめに使う。S3）
        tr["jitter_m"] = np.nan
        for _, idx in tr.groupby("segment").groups.items():
            k = np.asarray(idx)
            tr.loc[k, "jitter_m"] = position_jitter(fixed["x"].to_numpy(float)[k], fixed["y"].to_numpy(float)[k], fps)
        # 区間ごとの、画面の横の足元の揺れ ÷ 枠の高さ（移動距離の端の戻しの弱めに使う。S21）
        tr["jitter_rel"] = np.nan
        if has_box:
            u = g["u"].to_numpy(float)
            bh = (g["y1"] - g["y0"]).to_numpy(float)
            for _, idx in tr.groupby("segment").groups.items():
                k = np.asarray(idx)
                hk = float(np.nanmedian(bh[k])) if np.isfinite(bh[k]).any() else float("nan")
                if len(k) >= max(5, int(fps)) and hk > 0:
                    tr.loc[k, "jitter_rel"] = _frame_noise(u[k]) / hk
        tr["airborne"] = g["airborne"].astype(bool).to_numpy() if "airborne" in g else False
        tr["interpolated"] = g["interpolated"].astype(bool).to_numpy() if "interpolated" in g else False
        tr["foot_uncertain"] = (g["foot_uncertain"].astype(bool).to_numpy()
                                if o.use_foot_noise and "foot_uncertain" in g else False)
        if has_box and image_size is not None:
            w, h = image_size
            e = o.edge_px
            tr["edge"] = ((g["x0"] <= e) | (g["y0"] <= e) | (g["x1"] >= w - e) | (g["y1"] >= h - e)).to_numpy()
        else:
            tr["edge"] = False
        tr.attrs["fps"] = fps
        out[(str(side), int(player))] = tr
    return out


def _velocity(tr: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    vx, vy = np.zeros(len(tr)), np.zeros(len(tr))
    t = tr["t"].to_numpy(float)
    for _, idx in tr.groupby("segment").groups.items():
        k = np.asarray(idx)
        if len(k) >= 2:
            vx[k] = np.gradient(tr["x"].to_numpy(float)[k], t[k])
            vy[k] = np.gradient(tr["y"].to_numpy(float)[k], t[k])
    return vx, vy


def truth_track(t: np.ndarray, xy: np.ndarray, lift: np.ndarray | None = None) -> pd.DataFrame:
    """正解の足元（ならさない）を ``player_tracks`` と同じ形にする（合成データの正解に使う）。"""
    lift = np.zeros(len(t)) if lift is None else lift
    tr = pd.DataFrame({"t": t, "x": xy[:, 0], "y": xy[:, 1], "segment": 0, "lift": lift, "jump_lift": lift,
                       "jump_depth": 0.0, "jump_qlift": lift, "jump_qdepth": 0.0})
    tr["vx"], tr["vy"] = _velocity(tr)
    tr["speed"] = tr["peak_speed"] = np.hypot(tr["vx"], tr["vy"])
    tr["airborne"] = tr["interpolated"] = tr["edge"] = False
    tr.attrs["fps"] = 1.0 / float(np.median(np.diff(t)))
    return tr


# =============================================================================
# 1 本ごと
# =============================================================================
def _window(tr: pd.DataFrame, t0: float, t1: float) -> pd.DataFrame:
    return tr[(tr["t"] >= t0) & (tr["t"] <= t1)]


def _at(tr: pd.DataFrame, t: float) -> np.ndarray | None:
    if tr.empty:
        return None
    k = int(np.argmin(np.abs(tr["t"].to_numpy(float) - t)))
    if abs(float(tr["t"].iloc[k]) - t) > 0.2:
        return None
    return tr[["x", "y"]].iloc[k].to_numpy(float)


def _distance(w: pd.DataFrame) -> float:
    total = 0.0
    for _, s in w.groupby("segment"):
        if len(s) > 1:
            total += float(np.hypot(np.diff(s["x"].to_numpy(float)), np.diff(s["y"].to_numpy(float))).sum())
    return total


def _end_gain(tr: pd.DataFrame, w: pd.DataFrame, t1: float, o: FootworkOptions) -> float:
    """窓 ``w``（打つ時刻 ``t1`` まで）の両端で、ならしで内側へ寄った分の道のり [m]（S5）。

    ガウスでならした位置は、もとの位置から σ²/2 × 加速度ほどずれる。端の位置をその ``dist_end_k`` 倍だけ戻し、
    戻した分のうち窓の外へ道のりを延ばす向き（始めは動きと逆、終わりは動きの向き）の成分だけを足す。
    打つ前後に高く浮いた本の終わりの端（跳んだ所で足元が飛ぶ）、ならしていない位置（``truth_track``）は戻さない。
    位置の揺れの大きい選手は ``dist_end_jitter_m`` で弱める（S18）。
    """
    if o.dist_end_k <= 0 or len(w) < 2 or "ax" not in w or "dist_sigma_s" not in w:
        return 0.0
    k = o.dist_end_k
    if o.dist_end_jitter_m is not None and "jitter_m" in w and w["jitter_m"].notna().any():
        j0, j1 = o.dist_end_jitter_m
        k *= float(np.clip((j1 - float(np.nanmedian(w["jitter_m"].to_numpy(float)))) / (j1 - j0), 0.0, 1.0))
        if k <= 0:
            return 0.0
    if o.dist_end_jitter_rel is not None and "jitter_rel" in w and w["jitter_rel"].notna().any():
        r0, r1 = o.dist_end_jitter_rel
        kr = o.dist_end_k * float(np.clip((r1 - float(np.nanmedian(w["jitter_rel"].to_numpy(float)))) / (r1 - r0),
                                          0.0, 1.0))
        k = min(k, kr)
        if k <= 0:
            return 0.0
    t = w["t"].to_numpy(float)
    xy = w[["x", "y"]].to_numpy(float)
    seg = w["segment"].to_numpy(int)
    shift = -k * (w["dist_sigma_s"].to_numpy(float) ** 2 / 2)[:, None] * w[["ax", "ay"]].to_numpy(float)
    jw = _window(tr, t1 + o.jump_window_s[0], t1 + o.jump_window_s[1])["jump_lift"].to_numpy(float)
    jumped = bool(np.isfinite(jw).any() and np.nanmax(jw) > o.restore_jump_m)
    gain = 0.0
    for end in (0, -1):
        if end == -1 and jumped:
            continue
        e = shift[end]
        if end == 0:
            j = min(int(np.searchsorted(t, t[0] + o.dist_end_dir_s)), len(t) - 1)
            u, sgn = xy[j] - xy[0], -1.0
        else:
            j = int(np.searchsorted(t, t[-1] - o.dist_end_dir_s))
            u, sgn = xy[-1] - xy[j], 1.0
        n = float(np.hypot(*u))
        if seg[j] != seg[end] or n <= 1e-6 or not np.isfinite(e).all():
            continue
        gain += max(0.0, sgn * float(e @ u) / n)
    return gain


def _r(v: Any, nd: int = 3) -> float | None:
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def peak_restore(tr: pd.DataFrame, t0: float, t1: float, o: FootworkOptions) -> float | None:
    """``t0``〜``t1`` の最高の速さ。ならし（``peak_sigma_s``）で削れた山の分を戻す（S1）。

    ならした速さの山 ``p`` は、1 回の踏み込み（0.5〜0.9 秒）では本当の山の 7〜8 割になる（M4：動いた本で 1 m/s ほど低い）。
    山の半値幅から、ならしの分（2.355σ）を 2 乗で引いて動きの長さ T を見積もり（最小躍度なら半値幅 = 0.541 T）、
    最小躍度の動きをならしたときの山の比 r(T/σ) で割る（r は ``restore_min_ratio`` より小さくしない）。
    山の前後で位置が動いた差 D からの上限（最小躍度なら 1.875 D / T。``restore_slack`` 倍）も超えない。
    次の本は戻さない（ならした山のまま）：山の前後の差が ``restore_min_m``（揺れの ``restore_min_jitter_k`` 倍の方が大きければそれ。S24）
    より小さい（止まっていた本の揺れ）、
    山が打つ時刻に近い（山の形が切れている）、打つ前後に高く浮いた（跳んだ所で足元が飛ぶ）。
    山が窓の始めに近い本は、戻す分を ``restore_edge_start_gain`` 倍にする（S23）。
    位置の揺れの大きい選手は、戻す分を ``restore_jitter_m`` で弱める（S19）。
    ならしていない位置（``truth_track``。``peak_sigma_s`` の列がない）はそのままの山。
    """
    w = _window(tr, t0, t1)
    if w.empty:
        return None
    s_in = w["peak_speed"].to_numpy(float)
    if not np.isfinite(s_in).any():
        return None
    k_in = int(np.nanargmax(s_in))
    pk = float(s_in[k_in])
    if not o.restore_peak or "peak_sigma_s" not in tr or pk <= 0:
        return pk
    tk = float(w["t"].iloc[k_in])
    gain = 1.0
    min_m = o.restore_min_m
    if t1 - tk < o.restore_edge_s:
        return pk
    if tk - t0 < o.restore_edge_s:
        # 窓の始めの側で切れた山は、少し控えめに戻す（S23）
        gain = o.restore_edge_start_gain
        if gain <= 0:
            return pk
    jw = _window(tr, t1 + o.jump_window_s[0], t1 + o.jump_window_s[1])["jump_lift"].to_numpy(float)
    if np.isfinite(jw).any() and np.nanmax(jw) > o.restore_jump_m:
        return pk
    if "jitter_m" in w and w["jitter_m"].notna().any():
        jit = float(np.nanmedian(w["jitter_m"].to_numpy(float)))
        min_m = max(min_m, min(o.restore_min_max_m, o.restore_min_jitter_k * jit))
        if o.restore_jitter_m is not None:
            j0, j1 = o.restore_jitter_m
            gain *= float(np.clip((j1 - jit) / (j1 - j0), 0.0, 1.0))
            if gain <= 0:
                return pk
    # 山の形は、ならしの広がりの分だけ窓の外も見る
    sig = float(np.nanmedian(w["peak_sigma_s"].to_numpy(float)))
    if not np.isfinite(sig) or sig <= 0:
        return pk
    ww = tr[(tr["t"] >= t0 - 2 * sig) & (tr["t"] <= t1 + 2 * sig)]
    t = ww["t"].to_numpy(float)
    s = np.nan_to_num(ww["peak_speed"].to_numpy(float))
    k = int(np.argmin(np.abs(t - tk)))
    v = max(pk, restored_peak(t, s, ww[["x", "y"]].to_numpy(float), k, pk, sig,
                              o.restore_min_ratio, min_m, o.restore_slack))
    return pk + gain * (v - pk)


def reaction_time(tr: pd.DataFrame, t_prev: float, t_hit: float, target: np.ndarray,
                  o: FootworkOptions) -> float | None:
    """相手が打ってから、打つ所へ向かって動き出すまで [s]。動き出しが見つからなければ None。"""
    w = _window(tr, t_prev - o.react_lead_s, min(t_prev + o.react_max_s, t_hit))
    if len(w) < 2:
        return None
    d = target - w[["x", "y"]].to_numpy(float)
    dist = np.hypot(*d.T)
    v = w[["vx", "vy"]].to_numpy(float)
    sp = np.hypot(*v.T)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (v * d).sum(axis=1) / (sp * dist)
    toward = (np.nan_to_num(cos) >= o.toward_cos) & (dist > o.arrive_m)
    ok = (sp >= o.react_mps) & toward
    # 揺れの大きい選手は、高い速さで動き出しを確かめる（揺れの速さの山を動き出しと取り違えない。S3）
    sure = (sp >= o.react_mps * react_factor(w, o)) & toward
    n = max(1, int(round(o.react_hold_s * tr.attrs.get("fps", 30.0))))
    t = w["t"].to_numpy(float)
    for k in np.flatnonzero(sure):
        if sure[k:k + n].all() and k + n <= len(sure):
            # 時刻は、そこから ``react_mps`` を上回り続けていた始めまで戻す
            while k > 0 and ok[k - 1]:
                k -= 1
            # 探す範囲の始め（相手が打つ ``react_lead_s`` 前）から動いていたら、前の動きの続きで、動き出しは分からない
            if k == 0:
                return None
            return float(_refine_onset(w, k, d, dist, o) - t_prev)
    return None


def _refine_onset(w: pd.DataFrame, k: int, d: np.ndarray, dist: np.ndarray, o: FootworkOptions) -> float:
    """見つけた動き出し（``w`` の k 番目のコマ）を、弱くならした速さが ``react_mps`` を超えて打つ所へ向かう
    最初のコマまで後ろへ詰めた時刻（``react_refine_max_s`` まで。S4）。弱くならした速さがなければそのまま。"""
    t = w["t"].to_numpy(float)
    if o.react_refine_max_s <= 0 or "vx_fine" not in w:
        return float(t[k])
    v = w[["vx_fine", "vy_fine"]].to_numpy(float)
    sp = np.hypot(*v.T)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (v * d).sum(axis=1) / (sp * dist)
    ok = (sp >= o.react_mps) & (np.nan_to_num(cos) >= o.toward_cos)
    j = k
    while j < len(t) - 1 and not ok[j] and t[j + 1] - t[k] <= o.react_refine_max_s + 1e-9:
        j += 1
    return float(t[j]) if ok[j] else float(t[k])


def react_factor(w: pd.DataFrame, o: FootworkOptions) -> float:
    """動き出しを確かめる速さの倍率（1〜``react_max_factor``。S3）。揺れ（``jitter_m``）の中央値から。"""
    if o.react_jitter_ref_m <= 0 or "jitter_m" not in w or w.empty:
        return 1.0
    jit = float(np.nanmedian(w["jitter_m"].to_numpy(float))) if np.isfinite(w["jitter_m"]).any() else float("nan")
    if not np.isfinite(jit) or jit <= o.react_jitter_ref_m:
        return 1.0
    return min(o.react_max_factor, jit / o.react_jitter_ref_m)


def shot_footwork(tr: pd.DataFrame, t_hit: float, t_prev: float | None, t_next: float | None,
                  base: np.ndarray | None, o: FootworkOptions | None = None) -> dict[str, Any]:
    """1 本の、打った選手のフットワーク（列は ``FOOTWORK_COLUMNS`` の数字の所）。

    Args:
        tr: その選手の ``player_tracks``（または ``truth_track``）
        t_prev: 受けた球（相手の 1 本前のショット）を打たれた時刻。サーブなら None
        t_next: 次に相手が打った時刻（なければ None）
        base: そのラリーでいちばんいた所（戻りの基準）
    """
    o = o or FootworkOptions()
    row: dict[str, Any] = {}
    target = _at(tr, t_hit)
    # スプリットステップ
    split = split_dt = split_h = None
    if t_prev is not None:
        w = _window(tr, t_prev + o.split_window_s[0], t_prev + o.split_window_s[1])
        lift = w["lift"].to_numpy(float) if len(w) else np.zeros(0)
        moving = w["speed"].max() > o.split_max_mps if len(w) else False
        if len(lift) and np.isfinite(lift).any() and not moving:
            k = int(np.nanargmax(lift))
            split = bool(o.split_min_m < lift[k] <= o.split_max_m)
            # 揺れの大きい選手で、揺れと分けられない高さなら決めない（S16）
            if split and "split_unsure_m" in w and lift[k] <= float(w["split_unsure_m"].iloc[0]):
                split = None
            elif split:
                split_dt, split_h = float(w["t"].iloc[k]) - t_prev, float(lift[k])
    row.update(split_step=split, split_dt_s=_r(split_dt), split_height_m=_r(split_h))
    # 反応・移動・準備
    t0 = t_prev if t_prev is not None else t_hit - o.no_prev_s
    react = reaction_time(tr, t_prev, t_hit, target, o) if t_prev is not None and target is not None else None
    w = _window(tr, t0, t_hit)
    dist = _distance(w) + _end_gain(tr, w, t_hit, o) if len(w) > 1 else None
    peak = peak_restore(tr, t0, t_hit, o)
    prep = None
    if target is not None and len(w):
        far = np.hypot(*(w[["x", "y"]].to_numpy(float) - target).T) > o.arrive_m
        prep = t_hit - t0 if not far.any() else t_hit - float(w["t"].to_numpy(float)[np.flatnonzero(far)[-1]])
    row.update(reaction_s=_r(react), move_distance_m=_r(dist, 2), move_peak_mps=_r(peak, 2), prep_s=_r(prep))
    # 戻り
    rec_m = rec_s = None
    if base is not None and target is not None:
        rec_m = float(np.hypot(*(target - base)))
        if rec_m <= o.recover_m:
            rec_s = 0.0
        else:
            w = _window(tr, t_hit, t_next if t_next is not None else t_hit + o.recover_max_s)
            cols = ["x_rec", "y_rec"] if "x_rec" in w else ["x", "y"]
            back = np.hypot(*(w[cols].to_numpy(float) - base).T) <= o.recover_m if len(w) else np.zeros(0, bool)
            if back.any():
                rec_s = float(w["t"].to_numpy(float)[np.flatnonzero(back)[0]]) - t_hit
    row.update(base_x_m=_r(base[0] if base is not None else None, 2), base_y_m=_r(base[1] if base is not None else None, 2),
               recovery_m=_r(rec_m, 2), recovery_s=_r(rec_s))
    # ジャンプ
    w = _window(tr, t_hit + o.jump_window_s[0], t_hit + o.jump_window_s[1])
    quad = o.jump_quadratic and "jump_qlift" in w
    lift_c, depth_c = ("jump_qlift", "jump_qdepth") if quad else ("jump_lift", "jump_depth")
    max_depth, min_m = (o.jump_quad_max_depth, o.jump_quad_min_m) if quad else (o.jump_max_depth, o.jump_min_m)
    lift = w[lift_c].to_numpy(float) if len(w) else np.zeros(0)
    jump_h = None
    if len(lift) and np.isfinite(lift).any():
        k = int(np.nanargmax(lift))
        if float(np.nan_to_num(w[depth_c].to_numpy(float)[k])) <= max_depth:
            jump_h = float(lift[k])
    air = bool(w["airborne"].any()) if len(w) else False
    jump = None if jump_h is None and not air else bool(air or (jump_h is not None and jump_h > min_m))
    row.update(jump=jump, jump_height_m=_r(jump_h, 2))
    return row


def _uncertain(tr: pd.DataFrame, t0: float, t1: float, has_lift: bool, o: FootworkOptions) -> list[str]:
    w = _window(tr, t0, t1)
    fps = tr.attrs.get("fps", 30.0)
    expected = max(1.0, (t1 - t0) * fps + 1)
    why = []
    if len(w) < expected * (1 - o.max_missing):
        why.append("位置が出ていないコマが多い")
    elif len(w) and w["interpolated"].mean() > o.max_interpolated:
        why.append("補ったコマが多い")
    if len(w) and w["edge"].any():
        why.append("体が画面の端で切れている")
    elif len(w) and "foot_uncertain" in w and w["foot_uncertain"].mean() > o.max_foot_uncertain:
        why.append("足元が不確か（ネット・ほかの選手に隠れている）")
    if not has_lift:
        why.append("跳んだ高さが測れない（カメラなし）")
    return why


FOOTWORK_COLUMNS = ["shot_index", "rally_id", "index_in_rally", "t_hit_s", "side", "player", "shot_type",
                    "prev_t_hit_s", "split_step", "split_dt_s", "split_height_m", "reaction_s", "move_distance_m",
                    "move_peak_mps", "prep_s", "base_x_m", "base_y_m", "recovery_m", "recovery_s", "jump",
                    "jump_height_m", "uncertain", "uncertain_reason", "quality", "q_height", "q_speed", "q_depth",
                    "q_prep"]


def _player_of(shot: Shot, tracks: dict[tuple[str, int], pd.DataFrame]) -> tuple[str, int] | None:
    """打った選手。1 側に 1 人ならその人、2 人なら打った時の足元（``hitter_x_m``）か打点に近い方。"""
    mine = [k for k in tracks if k[0] == shot.side]
    if len(mine) <= 1:
        return mine[0] if mine else None
    ref = ((shot.hitter_x_m, shot.hitter_y_m) if shot.hitter_x_m is not None and shot.hitter_y_m is not None
           else (shot.hit_x_m, shot.hit_y_m))
    if ref[0] is None or ref[1] is None:
        return None
    best, d_best = None, math.inf
    for k in mine:
        p = _at(tracks[k], shot.t_hit_s)
        if p is not None and float(np.hypot(p[0] - ref[0], p[1] - ref[1])) < d_best:
            best, d_best = k, float(np.hypot(p[0] - ref[0], p[1] - ref[1]))
    return best


def _neighbours(shots: list[Shot], order: list[int], j: int, o: FootworkOptions) -> tuple[float | None, float | None]:
    """``order[j]`` のショットの、受けた球（相手の 1 本前）と次に相手が打った時刻。"""
    s = shots[order[j]]

    def same(k: int) -> bool:
        u = shots[order[k]]
        if s.rally_id is not None or u.rally_id is not None:
            return u.rally_id == s.rally_id
        return abs(u.t_hit_s - s.t_hit_s) <= o.max_prev_gap_s

    prev = nxt = None
    if j > 0 and same(j - 1) and shots[order[j - 1]].side not in ("", s.side):
        prev = shots[order[j - 1]].t_hit_s
    if j + 1 < len(order) and same(j + 1) and shots[order[j + 1]].side not in ("", s.side):
        nxt = shots[order[j + 1]].t_hit_s
    return prev, nxt


def _base(tr: pd.DataFrame, shots: list[Shot], s: Shot) -> np.ndarray | None:
    """そのラリーで、その選手がいちばんいた所（ラリーの最初から最後のショットまでの足元の中央値）。"""
    if s.rally_id is not None:
        ts = [u.t_hit_s for u in shots if u.rally_id == s.rally_id]
        t0, t1 = min(ts) - 0.5, max(ts) + 0.5
    else:
        t0, t1 = s.t_hit_s - 3.0, s.t_hit_s + 3.0
    w = _window(tr, t0, t1)
    return None if w.empty else np.median(w[["x", "y"]].to_numpy(float), axis=0)


def footwork_table(shots: list[Shot], tracks: dict[tuple[str, int], pd.DataFrame], court: dict[str, Any] | None = None,
                   o: FootworkOptions | None = None) -> pd.DataFrame:
    """ショットごとのフットワークと出来の目安（``FOOTWORK_COLUMNS``。``shot_index`` は ``shots`` の中の番号）。"""
    o = o or FootworkOptions()
    order = sorted(range(len(shots)), key=lambda i: shots[i].t_hit_s)
    rows = []
    for j, i in enumerate(order):
        s = shots[i]
        row: dict[str, Any] = {"shot_index": i, "rally_id": s.rally_id, "index_in_rally": s.index_in_rally,
                               "t_hit_s": round(s.t_hit_s, 3), "side": s.side, "shot_type": s.shot_type}
        key = _player_of(s, tracks) if s.side else None
        prev, nxt = _neighbours(shots, order, j, o)
        row["prev_t_hit_s"] = _r(prev)
        if key is None:
            row.update(player=None, uncertain=True,
                       uncertain_reason="打った側が分からない" if not s.side else "選手の位置がない")
        else:
            tr = tracks[key]
            row["player"] = key[1]
            row.update(shot_footwork(tr, s.t_hit_s, prev, nxt, _base(tr, shots, s), o))
            t0 = (prev if prev is not None else s.t_hit_s - o.no_prev_s) + min(0.0, o.split_window_s[0])
            why = _uncertain(tr, t0, s.t_hit_s + o.jump_window_s[1], bool(np.isfinite(tr["lift"]).any()), o)
            row.update(uncertain=bool(why), uncertain_reason="・".join(why))
        q = quality_terms(s, row, court)
        row.update({f"q_{k}": _r(v, 2) for k, v in q.items()})
        row["quality"] = quality_score(q)
        rows.append(row)
    df = pd.DataFrame(rows, columns=FOOTWORK_COLUMNS)
    return df.sort_values("shot_index").reset_index(drop=True) if len(df) else df


# =============================================================================
# ショットの出来の目安
# =============================================================================
# 項目ごとに、点が 0 になる値と 1 になる値（その間は直線。外は 0 か 1）。種類ごとに使う項目だけを書く。
# どれも「練習で目指すこと」の目安で、試合の勝ち負けとは別。値は一般的な目安で、選手のレベルで変わる。
QUALITY_TERMS: dict[str, dict[str, tuple[float, float]]] = {
    # 打点の高さ [m]：上から打つ球は高い所で、低い球（ドライブ・プッシュ・ネット）はネットより下がる前に打つほど良い
    "height": {"smash": (2.0, 2.8), "clear": (1.9, 2.7), "drop": (1.9, 2.7),
               "drive": (0.8, 1.5), "push": (0.8, 1.5), "net": (0.6, 1.4)},
    # 初速 [km/h]：速さで押す種類だけ
    "speed": {"smash": (150.0, 300.0), "drive": (80.0, 160.0), "push": (50.0, 110.0)},
    # 落ちた所のネットからの深さ [m]：奥へ運ぶ球は深いほど、前へ落とす球は浅いほど良い（負の幅は浅いほど良い）
    "depth": {"clear": (4.0, 6.2), "lob": (4.0, 6.2), "drop": (3.0, 1.5), "net": (2.5, 0.8)},
}
PREP_FULL_S = 0.4   # 打つ所に着いてからこれだけ待てたら準備の点は満点 [s]（どの種類でも使う）
MIN_QUALITY_TERMS = 2  # これより少ない項目しか出ないショットは点を出さない


def _ramp(v: float | None, lo: float, hi: float) -> float | None:
    if v is None or not np.isfinite(v):
        return None
    return float(np.clip((v - lo) / (hi - lo), 0.0, 1.0))


def quality_terms(s: Shot, fw: dict[str, Any], court: dict[str, Any] | None = None) -> dict[str, float | None]:
    """ショットの出来の項目（0〜1。使わない・出ない項目は None）：打点の高さ・初速・落ちた所の深さ・準備の時間。"""
    t = s.shot_type
    out: dict[str, float | None] = {}
    r = QUALITY_TERMS["height"].get(t)
    out["height"] = _ramp(s.hit_z_m, *r) if r else None
    r = QUALITY_TERMS["speed"].get(t)
    out["speed"] = _ramp(s.speed_kmh, *r) if r else None
    r = QUALITY_TERMS["depth"].get(t)
    depth = abs(s.land_x_m) if s.land_x_m is not None and s.side and (s.land_x_m < 0) != (s.side == "h") else None
    out["depth"] = _ramp(depth, *r) if r else None
    prep = fw.get("prep_s")
    out["prep"] = None if prep is None or fw.get("uncertain") else _ramp(prep, 0.0, PREP_FULL_S)
    return out


def quality_score(q: dict[str, float | None]) -> float | None:
    """出た項目の点の平均 × 100（``MIN_QUALITY_TERMS`` より少なければ None）。"""
    v = [x for x in q.values() if x is not None]
    return round(100 * float(np.mean(v)), 1) if len(v) >= MIN_QUALITY_TERMS else None


# =============================================================================
# まとめ・書き出し
# =============================================================================
def _med(s: pd.Series, nd: int = 3) -> float | None:
    s = pd.to_numeric(s, errors="coerce").dropna()
    return None if s.empty else round(float(s.median()), nd)


def _mean(s: pd.Series, nd: int = 2) -> float | None:
    s = pd.to_numeric(s, errors="coerce").dropna()
    return None if s.empty else round(float(s.mean()), nd)


def _brief(g: pd.DataFrame) -> dict[str, Any]:
    ok = g[~g["uncertain"].astype(bool)]
    split = ok["split_step"].dropna().astype(bool)
    smash = ok[ok["shot_type"] == "smash"]
    jumps = smash["jump"].dropna().astype(bool)
    return {
        "n_shots": int(len(g)), "n_certain": int(len(ok)),
        "split_rate": None if split.empty else round(float(split.mean()), 3),
        "n_split_checked": int(len(split)),
        "split_dt_median_s": _med(ok["split_dt_s"]),
        "reaction_median_s": _med(ok["reaction_s"]),
        "move_distance_mean_m": _mean(ok["move_distance_m"]),
        "move_peak_max_mps": None if ok["move_peak_mps"].dropna().empty else round(float(ok["move_peak_mps"].max()), 2),
        "prep_median_s": _med(ok["prep_s"]),
        "recovery_median_s": _med(ok["recovery_s"]),
        "n_smash": int(len(smash)), "n_jump_smash": int(jumps.sum()),
        "jump_height_median_m": _med(smash.loc[smash["jump"].fillna(False).astype(bool), "jump_height_m"], 2),
        "quality_mean": _mean(g["quality"], 1),
    }


def footwork_summary(table: pd.DataFrame, o: FootworkOptions | None = None) -> dict[str, Any]:
    """選手ごと（``h0``・``o0`` など）とラリーごとのまとめ。数字は確かな行だけ（出来の目安の平均はすべての行）。"""
    o = o or FootworkOptions()
    res: dict[str, Any] = {"n_shots": int(len(table)), "options": o.to_dict(), "players": {}, "rallies": []}
    if table.empty:
        return res
    t = table.dropna(subset=["player"])
    for (side, player), g in t.groupby(["side", "player"]):
        res["players"][f"{side}{int(player)}"] = {"side": side, "player": int(player), **_brief(g)}
    for rid, g in t.dropna(subset=["rally_id"]).groupby("rally_id"):
        res["rallies"].append({"rally_id": int(rid), "players": {
            f"{side}{int(p)}": _brief(gg) for (side, p), gg in g.groupby(["side", "player"])}})
    return res


def _csv_value(v: Any) -> Any:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return ""
    return v


def write_footwork(out_dir: str | Path, shots: list[Shot], players: pd.DataFrame, camera: Camera | None = None,
                   court: dict[str, Any] | None = None, image_size: tuple[int, int] | None = None,
                   o: FootworkOptions | None = None) -> dict[str, Any]:
    """``footwork.csv``・``footwork.json`` を書き、まとめを返す。"""
    o = o or FootworkOptions()
    out_dir = Path(out_dir)
    table = footwork_table(shots, player_tracks(players, camera, image_size, o), court, o)
    table.astype(object).map(_csv_value).to_csv(out_dir / FOOTWORK_CSV, index=False, encoding="utf-8")
    summary = footwork_summary(table, o)
    (out_dir / FOOTWORK_FILE).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def read_footwork(out_dir: str | Path) -> pd.DataFrame | None:
    p = Path(out_dir) / FOOTWORK_CSV
    return pd.read_csv(p) if p.exists() else None


def footwork_brief(summary: dict[str, Any]) -> dict[str, Any]:
    """``shot_list.json`` に入れる短いまとめ（選手ごと）。"""
    keys = ("n_shots", "n_certain", "split_rate", "reaction_median_s", "prep_median_s", "recovery_median_s",
            "n_smash", "n_jump_smash", "quality_mean")
    return {k: {kk: v.get(kk) for kk in keys} for k, v in summary.get("players", {}).items()}


# =============================================================================
# 合成データでの確かめ
# =============================================================================
# 合成の枠の揺れ（``synth_players.observe_players`` の既定。実動画で測った大きさ）。``noise_scale`` 倍して写す
NOISE_KW = {"jitter": 0.005, "outlier": 0.04, "drift": 0.01, "swing": 0.12}


@lru_cache(maxsize=16)
def _bench_session(seed: int, k: int, n_rallies: int, phys: tuple) -> bytes:
    """``synthetic_benchmark`` の合成ラリーと、その続きの乱数（作るのに時間がかかるので、同じものは使い回す。
    使う側で書きかわっても次に残らないように、固めて持つ）。"""
    from smash_speed.physics import PhysicsParams
    from smash_speed.synth_rally_players import make_player_session

    rng = np.random.default_rng([seed, 31, k])
    session, _ = make_player_session(rng, PhysicsParams(*phys), n_rallies, p_pickup=0.0, p_neighbor=0.0)
    return pickle.dumps((session, rng))


def synthetic_benchmark(n_sessions: int = 3, n_rallies: int = 5, fps: float = 30.0, seed: int = 0,
                        camera: Camera | None = None, o: FootworkOptions | None = None,
                        noise_scale: float = 1.0, height_noise: float = 0.0) -> dict[str, Any]:
    """合成ラリー（``synth_rally_players``）に、スプリットステップ・スマッシュのジャンプ（``session_hops``）を入れて写し、
    正解のショット（打った時刻・打点・着地点は正解）で測った値を、正解の足元で同じ手順で測った値と比べる。
    正解の足元はならさないので、移動距離・最高の速さ・時間はそのまま正しい値になる。

    ``noise_scale`` は枠の揺れ（``NOISE_KW``）の倍率（0 で揺れなし。低いカメラの奥の選手は 2〜3 倍に近い）。
    ``height_noise`` は枠の上の辺だけの揺れ（``observe_players``。0 で高さは揺れない。実動画は 0.009〜0.018 ほど。
    ``noise_scale`` は掛けない）。

    Returns:
        スプリットステップの再現率・適合率、その時刻のずれ、ジャンプの再現率・適合率・空欄の本数（確かなスマッシュのうち）と高さのずれ、
        反応の速さ・移動距離・最高の速さ・準備・戻りの時間の、正解との差の中央値・90% 点・平均（``bias``）、
        確かでないとした行の割合
    """
    from smash_speed.config import load_config
    from smash_speed.physics import PhysicsParams
    from smash_speed.players import ground_jumps
    from smash_speed.synth_players import observe_players
    from smash_speed.synth_rally import rally_camera
    from smash_speed.synth_rally_players import hop_lift, session_feet, session_hops

    o = o or FootworkOptions()
    cfg = load_config()
    phys = PhysicsParams.from_config(cfg)
    camera = camera or rally_camera(cfg)
    pairs: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    n_uncertain = n_rows = 0
    for k in range(n_sessions):
        session, rng = pickle.loads(_bench_session(seed, k, n_rallies, astuple(phys)))
        shots: list[Shot] = []
        for i, r in enumerate(session, start=1):
            shots += r.to_shots(rally_id=i, phys=phys)
        t = np.arange(0.0, session[-1].t_end + 2.0, 1.0 / fps)
        feet = session_feet(session, [], t, rng, cfg["court"])
        hops = session_hops(session, rng)
        lift = hop_lift(hops, t)
        noise = {k: v * noise_scale for k, v in NOISE_KW.items()}
        obs = ground_jumps(observe_players(t, feet, camera, rng, lift=lift, height_noise=height_noise, **noise),
                           camera)
        table = footwork_table(shots, player_tracks(obs, camera, o=o), cfg["court"], o)
        truth = footwork_table(shots, {(s, 0): truth_track(t, feet[s], lift[s]) for s in ("h", "o")}, cfg["court"], o)
        n_rows += len(table)
        n_uncertain += int(table["uncertain"].astype(bool).sum())
        # 正解のスプリットステップ・ジャンプ（ショットの通しの番号 → 跳んだか）
        split_true = {hp.seg_index: hp for hp in hops if hp.kind == "split"}
        jump_true = {hp.seg_index: hp for hp in hops if hp.kind == "jump"}
        order = sorted(range(len(shots)), key=lambda i: shots[i].t_hit_s)
        pos = {i: j for j, i in enumerate(order)}
        for a, b in zip(table.to_dict("records"), truth.to_dict("records")):
            j = pos[a["shot_index"]]
            info = {"split": split_true.get(j - 1) if a["prev_t_hit_s"] is not None else None,
                    "jump": jump_true.get(j), "has_prev": a["prev_t_hit_s"] is not None,
                    "shot_type": a["shot_type"]}
            pairs.append((a, b, info))
    return _score(pairs, n_rows, n_uncertain)


def _score(pairs: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], n_rows: int, n_uncertain: int
           ) -> dict[str, Any]:
    tp = fp = fn = 0
    dt_err, jh_err = [], []
    jtp = jfp = jfn = jtn = jblank = 0
    diffs: dict[str, list[float]] = {"reaction_s": [], "move_distance_m": [], "move_peak_mps": [], "prep_s": [],
                                     "recovery_s": []}
    for a, b, info in pairs:
        if a["uncertain"]:
            continue
        if info["has_prev"] and a["split_step"] is not None:
            hp = info["split"]
            if a["split_step"] and hp is not None:
                tp += 1
                dt_err.append(abs(a["split_dt_s"] - b["split_dt_s"]) if b["split_dt_s"] is not None else np.nan)
            elif a["split_step"]:
                fp += 1
            elif hp is not None:
                fn += 1
        if info["shot_type"] == "smash" and a["jump"] is None:
            jblank += 1
        elif info["shot_type"] == "smash":
            hp = info["jump"]
            if a["jump"] and hp is not None:
                jtp += 1
                if a["jump_height_m"] is not None:
                    jh_err.append(a["jump_height_m"] - hp.height_m)
            elif a["jump"]:
                jfp += 1
            elif hp is not None:
                jfn += 1
            else:
                jtn += 1
        for c in diffs:
            if a[c] is not None and b[c] is not None and np.isfinite([a[c], b[c]]).all():
                diffs[c].append(float(a[c]) - float(b[c]))

    def q(v: list[float]) -> dict[str, Any]:
        x = np.abs(np.asarray(v, float))
        x = x[np.isfinite(x)]
        return {"n": int(len(x)), "median_abs": _r(np.median(x)) if len(x) else None,
                "p90_abs": _r(np.percentile(x, 90)) if len(x) else None,
                "bias": _r(float(np.nanmean(v))) if len(v) else None}

    return {
        "n_rows": n_rows, "uncertain_share": round(n_uncertain / max(1, n_rows), 3),
        "split": {"recall": round(tp / max(1, tp + fn), 3), "precision": round(tp / max(1, tp + fp), 3),
                  "tp": tp, "fp": fp, "fn": fn, "dt": q(dt_err)},
        "jump": {"recall": round(jtp / max(1, jtp + jfn), 3), "precision": round(jtp / max(1, jtp + jfp), 3),
                 "tp": jtp, "fp": jfp, "fn": jfn, "tn": jtn, "blank": jblank, "height": q(jh_err)},
        **{c: q(v) for c, v in diffs.items()},
    }


def main(argv: list[str] | None = None) -> None:
    import argparse

    from smash_speed.calibration.io import load_calibration
    from smash_speed.config import load_config
    from smash_speed.players import PLAYERS_FILE
    from smash_speed.shots import SHOTS_FILE, read_shots

    ap = argparse.ArgumentParser(description="ショットごとのフットワークと出来の目安を footwork.csv・footwork.json に書く")
    ap.add_argument("out_dir", type=Path, nargs="?", help="ショットの一覧の出力先（shots.csv・players.csv があるところ）")
    ap.add_argument("--calib", type=Path, default=None, help="calibration.json（省くと shot_list.json のもの）")
    ap.add_argument("--bench", action="store_true", help="合成データで正解と比べる")
    ap.add_argument("--noise", default="1", help="--bench の枠の揺れの倍率（カンマで区切ると順に。例 0,1,2,3）")
    ap.add_argument("--height-noise", type=float, default=0.0,
                    help="--bench の枠の上の辺だけの揺れ（枠の高さに対する割合。実動画は 0.009〜0.018 ほど）")
    ap.add_argument("--config", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.bench:
        for s in a.noise.split(","):
            print(f"揺れ ×{s}", json.dumps(synthetic_benchmark(noise_scale=float(s), height_noise=a.height_noise), ensure_ascii=False, indent=1))
        return
    if a.out_dir is None:
        ap.error("出力先を指定してください")
    cfg = load_config(a.config)
    info_path = a.out_dir / "shot_list.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    calib = a.calib or (Path(info["calib"]) if info.get("calib") else None)
    camera = load_calibration(calib)[0] if calib is not None and Path(calib).exists() else None
    size = (int(info["width"]), int(info["height"])) if info.get("width") and info.get("height") else None
    summary = write_footwork(a.out_dir, read_shots(a.out_dir / SHOTS_FILE), pd.read_csv(a.out_dir / PLAYERS_FILE),
                             camera, cfg.get("court"), size)
    for k, p in summary["players"].items():
        print(k, json.dumps(p, ensure_ascii=False))


if __name__ == "__main__":
    import sys

    if (sys.stdout.encoding or "").lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    main()
