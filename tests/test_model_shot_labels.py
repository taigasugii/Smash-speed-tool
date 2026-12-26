"""モデルが付けた仮のショットの種類（``agent/truth/shot_types_by_model.csv``、B7b）。"""

import importlib.util
from pathlib import Path

import pandas as pd

from smash_speed.shot_labels import LABEL_CHOICES, LABELS_FILE, read_labels

TRUTH = Path(__file__).resolve().parents[1] / "agent" / "truth"


def _tool():
    spec = importlib.util.spec_from_file_location("compare_shot_types", TRUTH / "compare_shot_types.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_labels_are_marked_as_made_by_a_model():
    m = _tool()
    raw = pd.read_csv(m.LABELS)
    assert m.LABELS.name != LABELS_FILE                    # 人のラベルのファイルとは別
    assert set(raw.labeled_by) == {"model"}
    assert set(raw.certainty) <= set(m.CERTAINTY) and set(raw.label) <= set(LABEL_CHOICES)
    assert len(raw) >= 200 and raw.video_name.nunique() >= 3
    assert not raw.duplicated(["video_name", "t_hit_s"]).any()
    assert len(read_labels(m.LABELS)) == len(raw)


def test_compare_and_list_to_check():
    m = _tool()
    r = m.compare(certainty=("sure",), seeds=1)
    assert r["n"] > 60 and 0 < r["rule"]["scores"]["accuracy"] <= 1
    assert r["hit_check"]["n_not_hit"] > 0
    d = m.to_check(n=20, per_video=5)
    assert len(d) == 20 and d.video_name.value_counts().max() <= 5
    assert "sure" not in set(d.certainty)
