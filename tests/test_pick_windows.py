"""正解を付ける区間のくじ（``agent/truth/pick_windows.py``）。"""

import importlib.util
import json
from pathlib import Path

TRUTH = Path(__file__).resolve().parents[1] / "agent" / "truth"
spec = importlib.util.spec_from_file_location("pick_windows", TRUTH / "pick_windows.py")
pw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pw)


def _load(name):
    return json.loads((TRUTH / name).read_text(encoding="utf-8"))


def test_drawn_windows_can_be_reproduced_and_do_not_overlap():
    old, extra, new = (_load(f"drill_{k}windows.json") for k in ("", "extra_", "n16_"))
    assert pw.draw() == extra
    assert pw.draw(pw.N16_SEED, pw.N16_COUNT, ("drill_windows.json", "drill_extra_windows.json")) == new
    for name in new:
        for a, b in new[name]:
            assert all(b <= lo or a >= hi for lo, hi in old[name] + extra[name])
