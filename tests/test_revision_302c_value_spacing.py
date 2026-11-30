"""302c (reported 2026-11-28): values such as 116 247 were divided over two
lines, since the thousands separator was an ordinary space. It is a no-break
space now (as the count filter and the charts already had), and the estimates
table keeps a value and its interval on one line."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_values_are_never_divided():
    from JBGWebUIResults import _value_text, with_worth
    assert _value_text(1234567.8, "sv") == "1\u00a0234\u00a0568"
    assert _value_text(12.5, "sv") == "12,50" and _value_text(1234567.8, "en") == "1,234,568"
    summary = [{"points": [{"worth": 116247.3, "worth_sd": 23843.1, "worth_low": 92404.1,
                            "worth_high": 140090.2}],
                "growth_points": []}]
    with_worth(summary, "sv")
    text = summary[0]["points"][0]["worth_text"]
    assert text == "116\u00a0247\u00a0±\u00a023\u00a0843"                       # 302d
    css = (ROOT / "src" / "web" / "static" / "jbg.css").read_text(encoding="utf-8")
    assert "table.dark-range td.num { white-space: nowrap; }" in css


def test_no_number_format_uses_a_plain_space():
    for name in ("JBGWebUI.py", "JBGWebUIResults.py", "JBGWebUICharts.py"):
        source = (ROOT / "src" / name).read_text(encoding="utf-8")
        assert 'replace(",", " ")' not in source, name
