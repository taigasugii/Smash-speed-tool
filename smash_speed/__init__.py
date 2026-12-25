"""バドミントンのスマッシュ動画からシャトルの初速・平均速度を推定する研究用ツール。"""

__version__ = "0.0.1"

from smash_speed import errors as _errors  # noqa: F401  どのコマンドでも、入力のまちがいを原因と対処で出す（excepthook）
