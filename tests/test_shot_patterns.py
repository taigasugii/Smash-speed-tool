"""配球とショットのつながり（``smash_speed/shot_patterns.py``）のテスト。"""

import numpy as np
import pytest

from smash_speed.physics import PhysicsParams
from smash_speed.rally_report import build_report
from smash_speed.rally_stats import write_stats
from smash_speed.shot_patterns import (MIN_MAP, MIN_ROW, answer_pairs, answers, contact, lane_of, placement,
                                       shot_patterns)
from smash_speed.shots import Shot
from smash_speed.synth_rally import make_session

TYPES = ["clear", "smash", "drop", "lob", "net", "drive"]


def match(rng, n_rallies, habit=None, lanes=(-3.0, 3.0)):
    """種類・場所をでたらめに選ぶ 2 人の試合。``habit`` は {相手の種類: 返す種類}（4 回に 3 回）。"""
    out, t = [], 0.0
    for r in range(n_rallies):
        side, prev = "ho"[rng.integers(2)], None
        for i in range(int(rng.integers(3, 14))):
            sg = -1 if side == "h" else 1
            kind = "serve" if i == 0 else TYPES[rng.integers(len(TYPES))]
            if i and habit and prev in habit and rng.random() < 0.75:
                kind = habit[prev]
            t += 1.0
            out.append(Shot(t, side=side, shot_type=kind, hit_x_m=sg * rng.uniform(1, 6.5), hit_y_m=rng.uniform(-3, 3),
                            land_x_m=-sg * rng.uniform(0.5, 6.6), land_y_m=rng.uniform(*lanes), rally_id=r + 1,
                            index_in_rally=i + 1))
            prev, side = kind, "o" if side == "h" else "h"
        t += 9.0
    return out


def test_left_and_right_are_seen_by_the_hitter():
    # h の側は +x を向くので +y が左、o の側はその逆
    assert lane_of(2.5, "h", 3.05) == 0 and lane_of(-2.5, "h", 3.05) == 2
    assert lane_of(2.5, "o", 3.05) == 2 and lane_of(-2.5, "o", 3.05) == 0
    assert lane_of(0.5, "h", 3.05) == lane_of(-0.5, "o", 3.05) == 1
    s = Shot(1.0, side="h", shot_type="clear", hit_x_m=-6.0, hit_y_m=-2.5, land_x_m=6.0, land_y_m=2.5)
    assert placement([s], "h")["grid"] == [[0, 0, 0], [0, 0, 0], [1, 0, 0]]   # 相手のコートの奥・左
    assert contact([s], "h")["grid"] == [[0, 0, 0], [0, 0, 0], [0, 0, 1]]     # 自分のコートの奥・右
    assert placement([s], "o")["n"] == 0


def test_placement_ignores_net_and_failed_fits():
    base = dict(side="h", shot_type="smash")
    shots = [Shot(1.0, land_x_m=-0.5, land_y_m=0.0, **base),   # ネットを越えなかった
             Shot(2.0, land_x_m=12.0, land_y_m=0.0, **base),   # 当てはめの外れ
             Shot(3.0, land_x_m=6.9, land_y_m=0.0, **base),    # 少し長い（アウト）
             Shot(4.0, land_x_m=5.0, land_y_m=0.0, **base), Shot(5.0, **base)]
    p = placement(shots, "h")
    assert (p["n"], p["n_out"]) == (2, 1)


def test_pairs_need_the_same_rally_and_alternating_sides():
    def s(t, side, kind, rally=1):
        return Shot(t, side=side, shot_type=kind, rally_id=rally)

    shots = [s(1, "h", "serve"), s(2, "o", "lob"), s(3, "h", "smash"), s(4, "h", "net"),   # 間の打球を見落とした
             s(5, "o", "unknown"), s(6, "h", "drop"), s(20, "o", "clear", 2), s(30, "h", "drop", 2)]
    assert answer_pairs(shots, "h") == [("lob", "smash")]
    assert answer_pairs(shots, "o") == [("serve", "lob")]


def test_small_samples_are_hidden():
    a = answers([("lob", "smash")] * MIN_ROW + [("net", "lob")] * (MIN_ROW - 1))
    assert list(a["rows"]) == ["lob"] and a["n_hidden"] == MIN_ROW - 1
    few = match(np.random.default_rng(0), 1)[:6]
    assert "配球とつながり" not in build_report(few, [])
    assert all(not s["words"] for s in shot_patterns(few)["sides"].values())


def test_words_only_for_real_habits():
    """癖のない試合では言葉がほとんど出ず、入れた癖は言葉になる。"""
    rng = np.random.default_rng(1)
    empty = [shot_patterns(match(rng, 40))["sides"][s]["words"] for _ in range(40) for s in "ho"]
    assert np.mean([len(w) > 0 for w in empty]) <= 0.05
    found = shot_patterns(match(rng, 40, {"lob": "smash"}))["sides"]
    assert all(any(w["text"].startswith("相手のロブにはスマッシュで返す") for w in found[s]["words"]) for s in "ho")
    one_side = shot_patterns(match(rng, 20, lanes=(1.5, 3.0)))["sides"]
    assert any("自分から見て左側" in w["text"] for w in one_side["h"]["words"])
    assert any("自分から見て右側" in w["text"] for w in one_side["o"]["words"])


@pytest.fixture(scope="module")
def session():
    phys = PhysicsParams()
    rallies = make_session(np.random.default_rng(3), phys, 10, (4, 12))
    return ([s for i, r in enumerate(rallies, 1) for s in r.to_shots(rally_id=i, phys=phys)],
            [r.to_rally(rally_id=i) for i, r in enumerate(rallies, 1)])


def test_counts_match_the_synthetic_rallies(session):
    shots, _ = session
    st = shot_patterns(shots)["sides"]
    assert sum(st[s]["placement"]["n"] for s in "ho") == len(shots)          # どのショットも相手のコートに落ちる
    assert sum(st[s]["answers"]["n"] for s in "ho") == len(shots) - 10       # ラリーの最初の 1 本だけが返球でない
    for s in st.values():
        assert sum(map(sum, s["placement"]["grid"])) == s["placement"]["n"]


def test_report_and_stats_have_the_section(session, tmp_path):
    shots, rallies = session
    html = build_report(shots, rallies)
    assert "配球とつながり" in html and "落とした所（相手のコート）" in html and "次に打ったショット" in html
    assert write_stats(tmp_path, shots, rallies)["patterns"]["sides"]["h"]["placement"]["n"] >= MIN_MAP
