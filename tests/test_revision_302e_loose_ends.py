"""302e (asked 2026-11-28): the Dark Number values in the export's estimate
sheets, a hint about sampling, the BACKLOG cleanup and version 0.20.4."""
import io
import json
import tempfile
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _export(with_values: bool):
    from openpyxl import load_workbook
    from JBGDarkNumberRecord import build
    from JBGDarkNumberValue import add_values
    from test_revision_299b_csv_reclassification import _client, _setting
    from test_revision_299x_dark_number_record import CONFIG
    from test_revision_301z_dark_number_value import _computed
    ph, y, amount = _computed()

    class Quiet:
        def __getattr__(self, name):
            return lambda *a, **k: None
    ph.handler.logger = Quiet()
    if with_values:
        ph.dark_numbers = add_values(ph.dark_numbers, probabilities=ph.dark_number_class_probabilities,
                                     labels=y, values=amount)
    folder = Path(tempfile.mkdtemp())
    ph.evaluate_dark_numbers(str(folder / "dn.csv"), str(folder / "cm.csv"))
    tmp = Path(tempfile.mkdtemp())
    with _client(tmp) as client:
        s = _setting(client, tmp)
        csvs = s.folder / "output" / "csvs"
        (csvs / "dark_numbers_r__train.csv").write_text((folder / "dn.csv").read_text(encoding="utf-8"),
                                                        encoding="utf-8")
        (csvs / "dark_numbers_r__train.json").write_text(
            json.dumps(build(CONFIG, pd.DataFrame(), {"random_state": 42})), encoding="utf-8")
        response = client.get(f"/ui/results?run={s.run}&view=dark_numbers&export=xlsx")
    return load_workbook(io.BytesIO(response.content)), amount[y != 1].sum()


def test_the_estimates_sheet_has_the_values():
    pytest.importorskip("fastapi")
    book, total = _export(True)
    sheet = book["Skattningar"]
    header = [c.value for c in sheet[1]]
    assert header[-2:] == ["Värde", "Värde, standardavvikelse"]
    for row in sheet.iter_rows(min_row=2, values_only=True):
        share, value = row[2], row[-2]
        if share is not None and value is not None:
            assert value == pytest.approx(share * total)               # 302d: the whole register


def test_without_values_no_value_columns():
    pytest.importorskip("fastapi")
    book, _ = _export(False)
    header = [c.value for c in book["Skattningar"][1]]
    assert "Värde" not in header


def test_the_hint_the_version_and_the_backlog():
    from JBGConfigSchema import configuration_schema
    from JBGConfigurationService import _server_template
    from JBGVersion import APP_VERSION
    from JBGWebUI import translator
    fields = {f["key"]: f for f in configuration_schema("csv", translator("sv"), _server_template())["fields"]}
    assert "ger ett exakt värde för en summa" in fields["mode.dark_number_value_sample_rows"]["help"]
    assert tuple(map(int, APP_VERSION.split("."))) >= (0, 20, 4)     # 303c: later releases too
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert changelog.index("## Version 0.20.4") < changelog.index("## Version 0.20.3")
    backlog = (ROOT / "BACKLOG.md").read_text(encoding="utf-8").split("## Standing rules")[0]
    assert "- [x] " not in backlog
    assert "Ticked items of revisions 300r to 302b were moved out in 301n, 301v and 302e" in backlog
    sv = " ".join((ROOT / "docs" / "user_guide.sv.md").read_text(encoding="utf-8").split())
    assert "så för en summa bör **Rader att sampla** lämnas tom" in sv
