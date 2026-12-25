"""ショットの種類の仮のラベル（モデルがコマを見て付けたもの）で、ルールの判定と学習した判定を比べる（ROADMAP B7b）。

``shot_types_by_model.csv`` は **人の正解ではない**。AI のモデルが、種類の判定を見ないで、コマと軌道の図から付けた。人が画面で付けるラベル
（出力の場所の ``shot_labels.csv``）とは別のファイルで、列 ``labeled_by`` は ``model``。人のラベルが付くまでの目安で、
これだけを理由に既定の判定を変えない。

    .venv\\Scripts\\python.exe agent\\truth\\compare_shot_types.py            # 数字と、人に確かめてほしいショットの一覧
    .venv\\Scripts\\python.exe agent\\truth\\compare_shot_types.py --sure     # はっきり分かるラベルだけ
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

LABELS = Path(__file__).with_name("shot_types_by_model.csv")
CERTAINTY = ("sure", "likely", "unsure")          # はっきり・たぶん・迷う


def compare(path: Path = LABELS, certainty: tuple[str, ...] = CERTAINTY[:2], seeds: int = 3) -> dict[str, Any]:
    """ルール・学習（ラリーを外す／動画を外す）の正解率。学習の「ラリーを外す」は分け方の乱数 ``seeds`` 通りの平均。"""
    from smash_speed.shot_labels import read_labels
    from smash_speed.shot_learn import compare_with_rules, hit_check, label_table

    raw = pd.read_csv(path)
    labels = read_labels(path)
    table = label_table([r for r, c in zip(labels, raw.certainty) if c in certainty])
    by_rally = [compare_with_rules(table, seed=s) for s in range(seeds)]
    by_video = compare_with_rules(table, by_video=True)
    rows = by_video["rows"]
    return {"n": len(table), "n_labels": len(labels), "hit_check": hit_check(labels),
            "rule": by_video["rule"], "model_by_video": by_video["model"], "model_by_rally": by_rally[0]["model"],
            "model_by_rally_accuracy": sum(r["model"]["scores"]["accuracy"] for r in by_rally) / seeds,
            "by_video": {v: {"n": len(g), "rule": float((g.true == g.rule).mean()), "model": float((g.true == g.model).mean())}
                         for v, g in rows.groupby("video_name")}}


def to_check(path: Path = LABELS, n: int = 20, per_video: int = 5) -> pd.DataFrame:
    """人に見てほしいショット：ラベルに迷い、ルールとも違うものから。動画ごとに ``per_video`` 本まで。"""
    from smash_speed.shot_labels import read_labels
    from smash_speed.shot_learn import label_table

    raw = pd.read_csv(path)
    d = label_table(read_labels(path)).merge(raw[["video_name", "t_hit_s", "side", "certainty"]], on=["video_name", "t_hit_s"])
    d["order"] = d.certainty.map(CERTAINTY[::-1].index) * 2 + (d.true == d.rule)
    d = d[d.certainty != "sure"].sort_values(["order", "video_name", "t_hit_s"])
    d = d.groupby("video_name").head(per_video).sort_values("order", kind="stable").head(n)
    return d.sort_values(["video_name", "t_hit_s"])[["video_name", "t_hit_s", "side", "true", "certainty", "rule"]]


def main(argv: list[str] | None = None) -> None:
    from smash_speed.shot_types import format_matrix
    from smash_speed.shots import SHOT_TYPE_LABELS

    ap = argparse.ArgumentParser(description="仮のラベルで、ショットの種類の判定を比べる")
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--sure", action="store_true", help="はっきり分かるラベルだけで比べる")
    a = ap.parse_args(argv)
    r = compare(a.labels, CERTAINTY[:1] if a.sure else CERTAINTY[:2])
    h = r["hit_check"]
    print(f"仮のラベル {r['n_labels']} 本（人の正解ではない）。打球ではない {h['n_not_hit']} 本（{100 * h['rate']:.0f}%）。種類を比べたのは {r['n']} 本")
    print(f"正解率：ルール {r['rule']['scores']['accuracy']:.3f}・学習（ラリーを外す）{r['model_by_rally_accuracy']:.3f}"
          f"・学習（動画を外す）{r['model_by_video']['scores']['accuracy']:.3f}")
    for v, x in r["by_video"].items():
        print(f"  {v}：{x['n']} 本、ルール {x['rule']:.2f}・学習（動画を外す）{x['model']:.2f}")
    print("\nルール\n" + format_matrix(r["rule"]["matrix"]))
    print("\n確かめてほしいショット（仮のラベルに迷ったもの）")
    for q in to_check(a.labels).itertuples():
        print(f"| {q.video_name} | {int(q.t_hit_s // 60)}:{q.t_hit_s % 60:04.1f} | {'手前' if q.side == 'h' else '奥'} | "
              f"{SHOT_TYPE_LABELS[q.true]} | {SHOT_TYPE_LABELS[q.rule]} |")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    if (sys.stdout.encoding or "").lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    main()
