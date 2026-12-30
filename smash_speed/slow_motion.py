"""印のないスローモーションを、シャトルの画面の上の速さから見分ける（ROADMAP P の P1 の残り）。

240 fps で撮って 30 fps で書き出した動画は、ふつうの 30 fps の動画と同じに見え、そのまま解析すると速さ・テンポが 1/4〜1/8 に出る。
撮影の fps が書かれていれば ``video_io`` が知らせるが、書かれていない（編集アプリを通したものなど）ことがある。

動いているコマの上から 10% の速さ [画面の幅/秒] で決める。手元の実動画 8 本では 0.5〜1.7、合成の練習 4 種類 × カメラ 4 か所では
いちばん遠い角のカメラで 0.33（30〜240 fps）。240 fps を 8 倍に延ばすと、実動画 1 本で 0.09（4 倍で 0.15）、合成で 0.10〜0.29。4 倍（120 → 30 fps）では
0.12〜0.57 で、ふつうの動画と重なる。まちがって言わない方を大事にして線を引いたので、8 倍はほぼ見つかり、4 倍は遠くから撮ったものだけ見つかる。

画面の幅で割った速さは、カメラが近いほど速く出る。画面の上の大きさの目安があれば、それで割った速さでも確かめる（S26）：
- コート合わせがあるとき（ショットの一覧）：コートの中央（片側しか写らなければ写っている所の真ん中）の打点の高さでの 1 m あたりの画素（``camera_px_per_m``）で割り、[m/s] にする。
- 人の枠があるとき（基礎打ちの打った側。``drill.sides_for_dir``）：2 人の枠の高さの中央値の平均で割り、[人の高さ/秒] にする。
  打った側を決めない解析（``drill.detect``）でも、24 コマだけ人を探して、分けていない枠の高さ（``person_height_px``）で割る（S29）。
コート合わせの縮尺があるときは、縮尺だけで決める（S28）。画面の幅で割った速さは、遠い角のカメラのふつうの動画でも線の近くまで
下がり（合成の乱数 0〜15 の 1,024 場面のうち 3 つで線を下回った）、縮尺で割った速さの方が、ふつうと 4 倍の間が広い。
速さの落ち方（0.2 秒後に何倍になるか）も試したが、角のカメラで奥行きの向きに飛ぶと、近づくほど速く写る分と重なって使えなかった。

人の枠があるときは、先に頂点の近くのシャトルの下向きの加速度（重さの分。``apex_gravity``）を人の高さで割って決める（S32）。
速さは 4 倍に延ばすと 1/4 だが、加速度は 1/16 になり、カメラの向き（奥行きの向きの縮み）にもよらない（頂点では縦に曲がる）。
画面の幅の線は、遠い角のカメラのプッシュのふつうの動画（合成 1,024 場面のうち 3 つ）を 4 倍と言っていたが、その 3 つの加速度は 5.4〜5.9 人の高さ/秒²。
頂点が少ない（5 つ未満）・加速度がふつうとスローモーションの間（2.5〜4.0）のときは、前からの速さの線で決める。

コート合わせがあるときも、縮尺で割った速さの線に加えて、頂点の加速度を上向きの縮尺（``camera_px_per_m_up``）で割った [m/s²] で確かめる（S36）。
ふつうの動画ではほぼ 9.8（合成 乱数 0〜15 の頂点 3 つ以上で 5.3 以上・中央値 10.5、実動画 3 本で 11〜15）、4 倍・8 倍は 0.7〜5.2（中央値 2.2）。
速さの線を少しだけ上回る 4 倍（打ち合いの速いスマッシュの練習）を拾う。ふつうと言い切るのには使わない（速さの線だけで、ふつうの誤りは 0）。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

SLOW_P90 = 0.25        # 動いているコマの上から 10% の速さがこれより遅ければ、スローモーションとみなす [画面の幅/秒]
MIN_STEPS = 150        # これより動いているコマが少なければ決めない
MIN_LEN = 5            # つながりの長さの下限 [コマ]
MIN_SPREAD = 0.03      # つながりの広がりの下限 [画面の幅]（止まっている物・検出の揺れを外す）
MAX_STEP = 0.10        # 1 コマにこれより動いたら、別の物へ飛んだとみなして切る [画面の幅]
BASE_S = 0.03          # 速さを測る間隔 [s]（fps が高い動画で、検出の揺れが速さに出ないように）
# 大きさの目安で割った速さの線（S26）。上から 10% の速さ（``SLOW_P90`` と同じ）がこれより遅ければ、スローモーションとみなす
SLOW_MPS = 6.25        # コート合わせの縮尺（``camera_px_per_m``）で割った速さ [m/s]。これがあるときは、これだけで決める（S28）。
                       # 合成（乱数 0〜15）のふつう 7.0 以上・4 倍 7.5 以下（4 倍を知らせる割合 0.96 → 0.97、8 倍 1.00、ふつうの誤り 3 → 0）、
                       # 実動画 3 本のふつう 16.5〜17.3・4 倍 4.1〜4.8
SLOW_HEIGHTS = 2.0     # 人の枠の高さで割った速さ [人の高さ/秒]。合成のふつう 3.0 以上・4 倍 4.8 以下（カメラの向きで重なる。知らせる割合
                       # 0.68 → 0.77）、実動画の基礎打ち 4 本のふつう 3.3〜4.7・4 倍 0.8〜1.2
# 打った側を決めないときの人の枠（``person_height_px``。S29）
PERSON_MIN_SCORE = 0.3     # 枠のスコアの下限（``drill.SideOptions.min_score`` と同じ）
PERSON_MIN_HEIGHT = 0.04   # 枠の高さの下限（画像の高さに対する割合。``drill.SideOptions.min_height`` と同じ）
PERSON_MIN_FRAMES = 5      # 枠のあるコマがこれより少なければ決めない
CENTER_M = (0.0, 0.0, 1.5)    # コート合わせの縮尺を測る点（ネットの下のコートの中央、打点の高さ）[m]。片側のコートしか写らなければ ``seen_center``
COURT_HALF_M = (6.7, 3.05)    # コートの長さ・幅の半分 [m]
HALF_SEEN = 0.25              # 手前・奥どちらかのコートの、画面に写る割合がこれより小さければ、片側だけを撮っているとみなす
# 頂点の近くの下向きの加速度（重さの分。``apex_accels``。S32）。ふつうの動画ではほぼ g で、人の高さ（1.7〜1.8 m）で割ると 約 5.5〜5.8 /秒²、
# 4 倍に延ばすと 1/16 になる（速さは 1/4）。合成（乱数 0〜15、窓 0.3 秒、頂点 5 つ以上）のふつう 3.5 以上（中央値 5.9）・4 倍と 8 倍 3.0 以下（中央値 1.2。検出の揺れの分）
APEX_WIN_S = 0.3       # 2 次式を当てる窓の長さ [s]（動画の上の時間）
APEX_MIN_PTS = 7       # 窓の中の点の数の下限
APEX_MIN_N = 5         # 頂点がこれより少なければ使わない
APEX_V_RATIO = 0.5     # 2 本の直線（「く」の字）の残差の 2 乗和が 2 次式のこれ倍より小さい窓は、打ち返した所として外す
GRAVITY_NORMAL = 4.0   # 人の高さで割った頂点の加速度 [人の高さ/秒²] がこれ以上なら、ふつうの速さとみなす（画面の幅・人の高さの速さの線より先に決める）
GRAVITY_SLOW = 2.5     # これより小さければ、スローモーションとみなす
# コート合わせの上向きの縮尺で割った頂点の加速度（S36）。合成（乱数 0〜15）の 4 倍を知らせる割合 0.969 → 0.980、8 倍 1.000、ふつうの誤り 0 のまま
# （線 3.0〜4.5 で同じ。頂点 2 つ以上なら 0.986 だが、ふつうの最小が 5.0 に下がる）
GRAVITY_SLOW_MPS = 3.5     # [m/s²] これより小さければ、スローモーションとみなす
APEX_MIN_N_COURT = 3       # 頂点がこれより少なければ使わない


def shuttle_speeds(det: pd.DataFrame, width: int) -> np.ndarray:
    """1 コマ 1 点の検出（``frame, timestamp, x_px, y_px, visible``）から、動いているシャトルの画面の上の速さ [画面の幅/秒]。"""
    d = det[det.visible > 0].sort_values("frame")
    if len(d) < MIN_LEN or d.frame.duplicated().any():      # 1 コマに何点もある検出（差分の検出）では測らない
        return np.empty(0)
    f, t, p = d.frame.to_numpy(), d.timestamp.to_numpy(float), d[["x_px", "y_px"]].to_numpy(float) / width
    cut = np.flatnonzero((np.diff(f) > 2) | (np.hypot(*np.diff(p, axis=0).T) > MAX_STEP)) + 1
    out = []
    for k in np.split(np.arange(len(d)), cut):
        if len(k) < MIN_LEN or np.hypot(*np.ptp(p[k], axis=0)) < MIN_SPREAD:
            continue
        n = int(np.clip(round(BASE_S / max(float(np.median(np.diff(t[k]))), 1e-6)), 1, len(k) - 1))
        out.append(np.hypot(*(p[k][n:] - p[k][:-n]).T) / (t[k][n:] - t[k][:-n]))
    return np.concatenate(out) if out else np.empty(0)


def apex_accels(det: pd.DataFrame, width: int) -> np.ndarray:
    """1 コマ 1 点の検出から、頂点（上向きの速さが 0 になる所）を真ん中あたりに持つ窓の下向きの加速度 [px/s²] の並び（S32）。

    つながり（``shuttle_speeds`` と同じ切り方）を ``APEX_WIN_S`` の窓で半分ずつずらしながら、縦の位置に 2 次式を当てる。
    下向きに曲がり（画像の y は下が正）、頂点が窓の真ん中 6 割にある窓だけを数える。頂点の近くでは遅いので、空気の抵抗より重さが効く。
    """
    d = det[det.visible > 0].sort_values("frame")
    if len(d) < APEX_MIN_PTS or d.frame.duplicated().any():
        return np.empty(0)
    f, t, p = d.frame.to_numpy(), d.timestamp.to_numpy(float), d[["x_px", "y_px"]].to_numpy(float)
    cut = np.flatnonzero((np.diff(f) > 2) | (np.hypot(*np.diff(p, axis=0).T) > MAX_STEP * width)) + 1
    out = []
    for k in np.split(np.arange(len(d)), cut):
        if len(k) < APEX_MIN_PTS:
            continue
        tk, yk = t[k], p[k, 1]
        n = max(APEX_MIN_PTS, int(round(APEX_WIN_S / max(float(np.median(np.diff(tk))), 1e-6))))
        for i in range(0, len(k) - n + 1, max(1, n // 2)):
            tc, yy = tk[i:i + n] - tk[i:i + n].mean(), yk[i:i + n]
            c2, c1, c0 = np.polyfit(tc, yy, 2)
            t0 = -c1 / (2 * c2) if c2 > 0 else np.inf
            if not abs(t0) < 0.3 * np.ptp(tc):
                continue
            # 打ち返した所（まっすぐ来てまっすぐ戻る「く」の字）は、2 本の直線の方がずっとよく合うので外す
            rss_par = float(np.sum((yy - np.polyval([c2, c1, c0], tc)) ** 2))
            hinge = np.column_stack([np.ones_like(tc), tc - t0, np.abs(tc - t0)])
            rss_v = float(np.sum((yy - hinge @ np.linalg.lstsq(hinge, yy, rcond=None)[0]) ** 2))
            if rss_v < APEX_V_RATIO * rss_par:
                continue
            out.append(2.0 * c2)
    return np.asarray(out, float)


def apex_gravity(det: pd.DataFrame, width: int, person_px: float) -> float | None:
    """頂点の近くの下向きの加速度の中央値を人の枠の高さで割った値 [人の高さ/秒²]。頂点が ``APEX_MIN_N`` より少なければ None。"""
    a = apex_accels(det, width)
    if len(a) < APEX_MIN_N or not person_px or person_px <= 0:
        return None
    return float(np.median(a)) / person_px


def seen_center(camera: Any) -> np.ndarray:
    """コート合わせの縮尺を測る点 [m]。ふつうはコートの中央。片側のコートしか写っていなければ、写っている所の真ん中。

    ネットのすぐ横から片側のコートを撮ると、コートの中央は画面の端の、カメラにとても近い所になる。そこの縮尺で割ると、
    打ち合いをしている遠い所のシャトルが実際よりずっと遅く見え、ふつうの動画をスローモーションと言ってしまう（IMG_4521）。
    """
    gx, gy = (np.linspace(-h, h, n) for h, n in zip(COURT_HALF_M, (15, 7)))
    g = np.array([(x, y, CENTER_M[2]) for x in gx for y in gy])
    uv = camera.project(g)
    with np.errstate(invalid="ignore"):
        seen = (uv[:, 0] >= 0) & (uv[:, 0] < camera.width) & (uv[:, 1] >= 0) & (uv[:, 1] < camera.height)
    halves = [float(seen[h].mean()) for h in (g[:, 0] < 0, g[:, 0] > 0)]
    if not seen.any() or min(halves) >= HALF_SEEN:
        return np.asarray(CENTER_M, float)
    return g[seen].mean(axis=0)


def camera_px_per_m(camera: Any) -> float:
    """コート合わせのカメラで、コートの中央（片側しか写らなければ写っている所の真ん中。``seen_center``）の打点の高さでの 1 m あたりの画素 [px/m]。

    コートの長い向きと上向きに 1 m 動いたときの画面の上の長さの 2 乗平均。角・後ろから撮ると長い向きの動きは縮んで写るので、
    カメラからの距離だけで決めるより、カメラの置き場所による違いが小さい（合成のふつうの動画の最も遅いものが 5.5 → 7.3 m/s）。
    """
    c = seen_center(camera)
    steps = []
    for e in ((0.5, 0.0, 0.0), (0.0, 0.0, 0.5)):
        uv = camera.project(np.array([c - e, c + e]))
        steps.append(float(np.hypot(*(uv[1] - uv[0]))))
    return float(np.sqrt(np.mean(np.square(steps))))


def camera_px_per_m_up(camera: Any) -> float:
    """コート合わせのカメラで、``camera_px_per_m`` と同じ所で上向きに 1 m 動いたときの画面の上の長さ [px/m]（S36。重さは上下の向きに効く）。"""
    c = seen_center(camera)
    uv = camera.project(np.array([c - (0.0, 0.0, 0.5), c + (0.0, 0.0, 0.5)]))
    return float(np.hypot(*(uv[1] - uv[0])))


def person_height_px(people: pd.DataFrame, height: int | None = None, min_score: float = PERSON_MIN_SCORE,
                     min_height: float = PERSON_MIN_HEIGHT) -> float | None:
    """どちらの人かを分けていない人の枠（``frame, x0, y0, x1, y1``、あれば ``score``）から、人の枠の高さの目安 [px]（S29）。

    コマごとに高い方から 2 つの枠を取り、2 つあるコマでの 1 番目・2 番目の高さの中央値の平均（2 つあるコマが
    ``PERSON_MIN_FRAMES`` より少なければ 1 番目だけ）。1 対 1 の練習では 2 人の高さの平均になり、打った側を決めたときの値
    （``drill.group_people`` の ``median_height_px``）に近い（合成 256 場面の中央値 1.00 倍。手前の人がほとんど写らない場面は奥の人だけになり、低く出る）。
    ``height`` は画像の高さ（これの ``min_height`` 倍より低い枠は、遠くの人・誤検出として落とす）。
    """
    if people is None or len(people) == 0:
        return None
    p = people
    if "score" in p:
        p = p[p.score >= min_score]
    h = (p.y1 - p.y0).astype(float)
    p = p.assign(_h=h)[h >= (min_height * height if height else 1.0)]
    if p.frame.nunique() < PERSON_MIN_FRAMES:
        return None
    p = p.sort_values("_h", ascending=False)
    rank = p.groupby("frame").cumcount()
    first, second = p[rank == 0], p[rank == 1]
    if len(second) < PERSON_MIN_FRAMES:
        return float(first._h.median())
    # 2 人とも写っているコマだけで測る（手前の人が画面の外に出たコマでは、奥の人が 1 番目になって低く出る）
    first = first[first.frame.isin(second.frame)]
    return float(np.mean([first._h.median(), second._h.median()]))


def is_slow(det: pd.DataFrame, width: int, px_per_m: float | None = None, person_px: float | None = None,
            px_per_m_up: float | None = None) -> bool:
    """スローモーションらしいか。``px_per_m`` はコート合わせの縮尺 [px/m]、``person_px`` は人の枠の高さ [px]（なければ画面の幅だけで決める）。
    ``px_per_m_up`` はコート合わせの上向きの縮尺 [px/m]（``camera_px_per_m_up``）。

    縮尺があるときは縮尺だけで決める（画面の幅の線は、遠くから撮ったふつうの動画をまちがって知らせることがあるため）。
    上向きの縮尺もあれば、速さの線を上回っても、頂点の加速度が ``GRAVITY_SLOW_MPS`` より小さければ知らせる（S36）。
    人の枠の高さがあるときは、先に頂点の近くの加速度（``apex_gravity``）で決め、決まらなければ速さの線で決める（S32）。
    """
    v = shuttle_speeds(det, width)
    if len(v) < MIN_STEPS:
        return False
    p90 = float(np.percentile(v, 90)) * width            # [px/s]
    if px_per_m is not None and px_per_m > 0:
        if p90 / px_per_m < SLOW_MPS:
            return True
        if px_per_m_up is None or px_per_m_up <= 0:
            return False
        a = apex_accels(det, width)
        return len(a) >= APEX_MIN_N_COURT and float(np.median(a)) / px_per_m_up < GRAVITY_SLOW_MPS
    if person_px is not None and person_px > 0:
        g = apex_gravity(det, width, person_px)
        if g is not None and g >= GRAVITY_NORMAL:
            return False
        if g is not None and g < GRAVITY_SLOW:
            return True
    return p90 < SLOW_P90 * width or (person_px is not None and person_px > 0 and p90 / person_px < SLOW_HEIGHTS)


def slow_motion_warning(det: pd.DataFrame, width: int, px_per_m: float | None = None,
                        person_px: float | None = None, px_per_m_up: float | None = None) -> str | None:
    """スローモーションらしければ、使う人に出す文を返す。"""
    if not is_slow(det, width, px_per_m, person_px, px_per_m_up):
        return None
    return ("シャトルの動きがとても遅いので、スローモーションの動画かもしれません。そうなら、速さは実際より遅く、打つ間隔は長く出ます。"
            "撮影したときの 1 秒のコマ数（240 など）を、ホームの「スロー動画の場合」（コマンドでは --capture-fps）に入れて、解析し直してください。")


def warn_if_slow(det: pd.DataFrame, meta: Any, progress: Callable[[str], None] = print,
                 px_per_m: float | None = None, px_per_m_up: float | None = None) -> None:
    """撮影の fps が指定されていない動画なら確かめ、らしければ ``[注意]`` を出して ``meta.warnings`` に足す。"""
    if abs(meta.time_scale - 1.0) > 0.01:
        return
    add_warning(slow_motion_warning(det, meta.width, px_per_m, px_per_m_up=px_per_m_up), meta.warnings, progress)


def add_warning(w: str | None, warnings: list[str], progress: Callable[[str], None] = print) -> bool:
    """``w`` がまだなければ ``warnings`` に足して ``[注意]`` を出す。足したら True。"""
    if not w or w in warnings:
        return False
    warnings.append(w)
    progress(f"[注意] {w}")
    return True
