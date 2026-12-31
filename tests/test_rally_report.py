"""1 本の動画のレポート（rally_report.py）のテスト。"""

import json
from html.parser import HTMLParser

from smash_speed.config import load_config
from smash_speed.rally_report import REPORT_FILE, bars_html, build_report, main, write_report
from smash_speed.shots import Rally, Shot, write_rallies, write_shots

COURT = load_config()["court"]


def _shots():
    return [
        Shot(t_hit_s=0.0, side="h", shot_type="serve", speed_kmh=60.0, land_x_m=5.0, land_y_m=0.5, rally_id=1,
             index_in_rally=1),
        Shot(t_hit_s=1.5, side="o", shot_type="clear", speed_kmh=150.0, land_x_m=-6.0, land_y_m=-2.5, rally_id=1,
             index_in_rally=2),
        Shot(t_hit_s=3.0, side="h", shot_type="smash", speed_kmh=312.4, land_x_m=3.0, land_y_m=2.5, rally_id=1,
             index_in_rally=3),
        Shot(t_hit_s=10.0, side="h", shot_type="serve", speed_kmh=40.0, rally_id=2, index_in_rally=1),
        Shot(t_hit_s=11.0, side="o", shot_type="unknown", rally_id=2, index_in_rally=2),
    ]


def _rallies():
    return [Rally(1, 0.0, 4.0, 3, winner_side="h", end_reason="in"), Rally(2, 10.0, 12.0, 2)]


class _Tags(HTMLParser):
    """開いたタグと閉じたタグが釣り合っているか、外のファイルを読んでいないかを調べる。"""

    VOID = {"meta", "br", "img", "input", "link", "hr", "rect", "line", "circle", "path"}

    def __init__(self):
        super().__init__()
        self.stack, self.bad, self.external = [], [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        for k in ("src", "href"):
            if a.get(k):
                self.external.append(a[k])
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            self.bad.append(tag)
        else:
            self.stack.pop()


def test_report_is_a_self_contained_page():
    html = build_report(_shots(), _rallies(), {"video": "C:/videos/IMG_1.MOV", "recorded_at": "2026-10-20T09:30:00Z",
                                               "start_s": 20.0, "end_s": 80.0}, COURT)
    p = _Tags()
    p.feed(html)
    assert not p.bad and not p.stack and not p.external
    assert '<meta name="viewport"' in html and "prefers-color-scheme: dark" in html and "@media print" in html
    # 見出し・大きな数字・区間・撮った日時
    assert "IMG_1.MOV" in html and "2026-10-20 09:30" in html and "20.0〜80.0 秒" in html
    assert "312 km/h" in html and "スマッシュ・3.0 秒" in html
    # 割合は種類の分かった 4 本の中で（サーブ 2 本 = 50%）、分からないものは注記
    assert "2 本（50%）" in html and "種類が分からないショット 1 本" in html
    for section in ("ショットの種類の割合", "種類ごとの初速", "ラリーの長さ", "着地点", "速いショット", "ラリーの一覧"):
        assert f"<h2>{section}</h2>" in html
    assert html.count('class="lm"') == 3  # 着地点のある種類ごとに 1 面


def test_report_without_rallies_or_landings():
    html = build_report([Shot(t_hit_s=1.0, shot_type="unknown")], [], {}, COURT)
    assert "<h2>着地点</h2>" not in html and "<h2>ラリーの長さ</h2>" not in html
    assert "種類の分かったショットがありません" in html


def test_bars_scale_to_the_largest_value():
    html = bars_html([("a", 2.0, "2 本"), ("b", 1.0, "1 本")])
    assert "width:100.0%" in html and "width:50.0%" in html and 'title="b：1 本"' in html
    assert bars_html([]) == ""


def test_write_report_and_cli(tmp_path, capsys):
    write_shots(tmp_path / "shots.csv", _shots())
    write_rallies(tmp_path / "rallies.csv", _rallies())
    (tmp_path / "shot_list.json").write_text(json.dumps({"video": "/v/IMG_2.MOV"}), encoding="utf-8")
    assert write_report(tmp_path, COURT) == tmp_path / REPORT_FILE
    assert "IMG_2.MOV" in (tmp_path / REPORT_FILE).read_text(encoding="utf-8")
    (tmp_path / REPORT_FILE).unlink()
    main([str(tmp_path)])
    assert "書き出しました" in capsys.readouterr().out and (tmp_path / REPORT_FILE).exists()


def test_report_says_provisional_calibration():
    """仮の合わせで解析したときは、レポートの上に「仮の合わせ」と出す（H3）。"""
    html = build_report(_shots(), _rallies(), {"calib_provisional": True,
                                               "calib_note": "仮の合わせ（モデルが作ったコート合わせ）"}, COURT)
    assert "仮の合わせ" in html
    assert "仮の合わせ" not in build_report(_shots(), _rallies(), {}, COURT)


def test_impossible_running_speed_is_not_shown():
    """人が出せない速さ（別の人の位置が混ざった）は数字を出さず、理由を書く。"""
    from smash_speed.rally_report import movement_section

    def p(v):
        return {"side": "h", "player": 0, "seconds": 60.0, "distance_m": 70.0, "distance_per_min_m": 70.0,
                "max_speed_mps": v, "moving_share": 0.4}

    bad, good = (movement_section({"players": {"h0": p(v)}}) for v in (15.95, 4.6))
    assert "15.9" not in bad and "16.0" not in bad and "混ざっている" in bad
    assert "4.6" in good and "混ざっている" not in good


def test_unreliable_speeds_are_marked():
    """確かな初速が 1 本もない種類は「？」付きで出し、棒の図には出さない。平均に使った本数も出す。"""
    from smash_speed.rally_report import build_report
    from smash_speed.shots import Shot

    def shot(t, kind, v, c):
        return Shot(t_hit_s=t, side="h", shot_type=kind, speed_kmh=v, confidence=c)

    html = build_report([shot(1, "smash", 250.0, 0.7), shot(3, "smash", 480.0, 0.1), shot(5, "net", 3.0, 0.1)], [])
    assert "<td class=n>2</td><td class=n>1</td><td class=n>250</td><td class=n>250</td>" in html and "480" not in html
    assert "3？" in html and "確かさの低い初速しかなく" in html and "ネット：最高" not in html
    one = shot(1, "smash", 250.0, 0.7)
    one.speed_ci_low_kmh, one.speed_ci_high_kmh = 210.0, 298.0
    assert "95% の範囲 210〜298" in build_report([one], []) and "95% の範囲" not in html            # 1 本だけの値には範囲を添える
    assert "？" not in build_report([shot(1, "smash", 250.0, 0.7)], []).split("種類ごとの初速")[1].split("</section>")[0]


def test_wide_tables_stack_on_phones():
    """列の多い表は、スマホの幅で縦に並べる（右の列が画面の外に隠れない）。値の前に列の名前を付ける。少ない表は前と同じ形。"""
    import re

    from smash_speed.history import build_history_page
    from smash_speed.rally_report import CSS, STACK_COLS, _table

    head = [f"列{k}" for k in range(STACK_COLS)]
    html = _table(head, [[str(k) for k in range(STACK_COLS)]], {1})
    assert "<table class=cards>" in html and '<td class=n data-l="列1">1</td>' in html and html.count("data-l=") == STACK_COLS
    assert "cards" not in _table(head[:-1], [["1"] * (STACK_COLS - 1)]) and "attr(data-l)" in CSS
    assert "<table class=cards>" in _table(head[:2], [["1", "長い値"]], long=True)
    row = {"date": "2026-12-01", "n_videos": 1, "n_shots": 9, "n_rallies": 2, "smash_n": 3, "smash_mean_kmh": 200.0, "smash_max_kmh": 250.0,
           "max_kmh": 250.0, "max_type": "smash", "rally_mean_shots": 4.5}
    page = build_history_page([row])
    assert "attr(data-l)" in page and re.search(r'<table class="cards">.*data-l="最高 km/h">250</td>', page, re.S)
