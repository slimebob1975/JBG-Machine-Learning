"""303s (asked 2026-12-08): the About tab's guides checked against the
program. The Training checklist, the progress bars, the project details, the
algorithms not installed on a server and Excel workbooks were missing or
incomplete; older revision numbers and dates are removed. These tests tie the
texts to the code, so a new checklist point or marker fails here until both
guides describe it."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EN = (ROOT / "docs" / "user_guide.en.md").read_text(encoding="utf-8")
SV = (ROOT / "docs" / "user_guide.sv.md").read_text(encoding="utf-8")


def _flat(text):
    return " ".join(text.split())


# Each checklist point (JBGWebUIRun.PREFLIGHT) and how each guide names it.
CHECKLIST = {
    "dataset": ("active training dataset", "aktivt träningsdataset"),
    "roles": ("with column roles", "med kolumnroller"),
    "configuration": ("a chosen configuration", "en vald konfiguration"),
    "trains": ("that trains a model", "som tränar en modell"),
    "train_only": ("in CSV projects that the configuration only trains",
                   "i CSV-projekt att konfigurationen bara tränar"),
    "groups": ("a group column when the configuration keeps groups apart",
               "en gruppkolumn när konfigurationen håller grupper isär"),
    "signed_in": ("for SQL, a sign-in", "för SQL, inloggning"),
    "algorithms": ("every chosen algorithm is installed on the server",
                   "alla valda algoritmer finns installerade på servern"),
    "validated": ("that the dataset is validated, only warns",
                  "att datasetet är validerat, är bara en varning"),
}


def test_every_checklist_point_is_in_both_guides():
    from JBGWebUIRun import PREFLIGHT
    assert {code for code, *_ in PREFLIGHT} == set(CHECKLIST)
    for code, (english, swedish) in CHECKLIST.items():
        assert english in _flat(EN), code
        assert swedish in _flat(SV), code


def test_only_validation_is_a_warning():
    from JBGWebUIRun import PREFLIGHT
    assert [code for code, _, _, blocking in PREFLIGHT if not blocking] == ["validated"]
    assert "a run can start without it" in _flat(EN)
    assert "en körning kan startas utan den" in _flat(SV)


def test_the_not_installed_marker_is_quoted_as_shown():
    import JBGWebUI
    english = "not installed on this server"
    assert f'"{english}"' in _flat(EN)
    assert f"”{JBGWebUI.translator('sv')(english)}”" in _flat(SV)


def test_the_correction_factor_example_matches_the_panel():
    import JBGWebUI
    label = "Correction factor, class {cls}, {model} (estimate {n} of {total})"
    count = "folds done {done} of {total} ({folds} folds × {repeats} repetitions)"
    for text, translate, cls, model in ((EN, lambda t: t, "Yes", "Final model"),
                                        (SV, JBGWebUI.translator("sv"), "Ja", "Final model")):
        shown = (translate(label).format(cls=cls, model=translate(model), n=2, total=6) + ": "
                 + translate(count).format(done=5, total=16, folds=4, repeats=4))
        assert shown in _flat(text), shown


def test_the_project_details_and_excel():
    assert "**Project details**" in EN and "**Projektdetaljer**" in SV
    assert "Excel workbook (.xlsx)" in EN and "Excel-arbetsbok (.xlsx)" in SV


def test_no_revision_numbers_or_dates():
    for name, text in (("en", EN), ("sv", SV)):
        assert not re.findall(r"\b\d{3}[a-z]\b", text), name
        assert not re.findall(r"\b20\d\d-\d\d-\d\d\b", text), name
        assert not re.findall(r"\b\d{1,2} (?:December|december|November|november) 20\d\d\b",
                              text), name
        for phrase in ("this version count", "den här versionen räknas", "before version 1.2",
                       "före\nversion 1.2", "since\n1.3", "sedan 1.3", "will be gathered",
                       "kommer att samlas"):
            assert phrase not in text, (name, phrase)


def test_the_current_method_version_stays():
    from JBGDarkNumbers import DarkNumberCalculator
    assert f"(JBG {DarkNumberCalculator.METHOD_VERSION})" in EN
    assert f"(JBG {DarkNumberCalculator.METHOD_VERSION})" in SV
