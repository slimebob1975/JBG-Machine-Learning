"""303u (asked 2026-12-10, after the user's second study of claim shares):
documentation only. The guides warn about the share's denominator, with a
worked example, and say that the Dark Number counts cases not yet discovered
as hidden; the BACKLOG adds segments besides the amount."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EN = " ".join((ROOT / "docs" / "user_guide.en.md").read_text(encoding="utf-8").split())
SV = " ".join((ROOT / "docs" / "user_guide.sv.md").read_text(encoding="utf-8").split())


def test_the_example_adds_up():
    shares = (900 / 1000, 1600 / 4000)
    assert round(100 * sum(shares) / 2) == 65
    assert round(100 * 2500 / 5000) == 50
    assert round(100 * 2500 / 7000, 1) == 35.7


def test_the_denominator_warning():
    assert "Mind the denominator." in EN and "Only the 50 % belongs on the slider." in EN
    assert "(2,500 / 5,000)" in EN and "(2,500 / 7,000)" in EN
    assert "Var noga med nämnaren." in SV and "Bara 50 % hör hemma i reglaget." in SV
    assert "(2 500 / 5 000)" in SV and "(2 500 / 7 000)" in SV
    assert "a share of days rather than of money" in EN
    assert "en andel av dagar i stället för av pengar" in SV


def test_not_yet_discovered_is_also_hidden():
    assert "**Not yet discovered is also hidden.**" in EN
    assert "**Ännu inte upptäckt räknas också som dolt.**" in SV
    assert EN.index("**Not yet discovered is also hidden.**") < EN.index("**Undefined**")
    assert SV.index("**Ännu inte upptäckt räknas också som dolt.**") < SV.index("**Odefinierad**")


def test_the_backlog_names_other_segments():
    backlog = " ".join((ROOT / "BACKLOG.md").read_text(encoding="utf-8").split())
    assert "part-time against full-time benefit" in backlog
