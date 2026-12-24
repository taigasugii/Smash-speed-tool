"""書いている途中で落ちても、前のファイルが壊れない保存。"""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path


def write_text(path: str | Path, text: str) -> None:
    """同じフォルダの別の名前に書き終えてから、置きかえる（UTF-8）。

    人が作ったもの（コート合わせ・ラベル・設定）に使う。書き終える前に失敗したら、前のファイルはそのまま残る。

    Raises:
        OSError: 書けない（空きがない・ほかのアプリが開いている）
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")   # 2 つの画面が同時に書いても混ざらない名前
    try:
        with tmp.open("w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())        # 停電でも、名前だけ変わって中身が空にならないように
        for k in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:     # Windows では、ウイルス対策などが開いている一瞬は置きかえられない
                if k == 4:
                    raise
                time.sleep(0.05 * (k + 1))
    finally:
        tmp.unlink(missing_ok=True)
