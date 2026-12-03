"""303d: the narrow side column grows with the window and its tables fit it."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSS = (ROOT / "src" / "web" / "static" / "jbg.css").read_text(encoding="utf-8")


def test_the_narrow_column_grows_with_the_window():
    assert "minmax(280px, 420px)" not in CSS
    assert CSS.count("clamp(340px, 30%, 540px)") == 2          # left or right narrow column


def test_long_names_wrap_while_dates_and_badges_stay_whole():
    # 303j: names only (bold, links, spans), so that a word like "Träning" never breaks.
    assert ".grid td:not(.num) :is(a, b, span:not(.badge)) { overflow-wrap: anywhere; }" in CSS
    assert ".grid td { overflow-wrap: anywhere; }" not in CSS
    assert ".layout-two .grid td.num, .layout-two .grid .badge { overflow-wrap: normal; white-space: nowrap; }" in CSS


def test_one_column_on_narrow_windows_last_in_the_file():
    tail = CSS[CSS.rindex("@media (max-width: 900px)"):]
    assert ".layout-two:has(.card.wide)" in tail and "grid-template-columns: 1fr;" in tail
