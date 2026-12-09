"""302a (asked 2026-11-27): the Dark Number value settings come last in the
configuration's Dark Numbers section, after the equation, not between the
correction settings; and each estimate's value (mean, -/+ one sd) is shown on
the far right of the presentation table above the calculations too."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_the_value_settings_follow_the_equation(tmp_path):
    pytest.importorskip("fastapi")
    from test_revision_288a_project_runs import _client, _setup
    with _client(tmp_path) as client:
        project, _, configuration = _setup(client)
        client.post(f"/ui/projects/{project}/open")
        page = client.get(f"/ui/configuration?configuration={configuration}").text
    formula = page.index("data-dark-formula")
    heading = page.index("<h4>Mörkertalets värde</h4>")
    value = page.index('name="f:mode.dark_number_value_column"')
    sampling = page.index('name="f:mode.dark_number_sampling_policy"')
    upper = page.index('name="f:mode.dark_number_c_max"')
    assert upper < sampling < formula < heading < value          # correction settings stay together
    for key in ("method", "selection", "sample_rows", "iterations"):
        assert page.index(f'name="f:mode.dark_number_value_{key}"') > heading


def test_the_schema_marks_them():
    from JBGConfigSchema import configuration_schema
    from JBGConfigurationService import _server_template
    from JBGWebUI import translator
    fields = configuration_schema("csv", translator("sv"), _server_template())["fields"]
    marked = [f["key"] for f in fields if f.get("after_formula")]
    assert marked == ["mode.dark_number_value_column", "mode.dark_number_value_method",
                      "mode.dark_number_value_selection", "mode.dark_number_value_sample_rows",
                      "mode.dark_number_value_iterations",
                      "mode.dark_number_value_counted"]                          # 303t


def test_the_presentation_table_shows_the_value():
    from JBGWebUIResults import with_worth
    summary = [{"points": [{"label": "D_cv", "worth": 294945.9, "worth_sd": 66104.7,
                            "worth_low": 228841.2, "worth_high": 361050.6},
                           {"label": "D_test", "worth": None}],
                "growth_points": []},
               {"points": [{"label": "D_cv", "worth": None}], "growth_points": []}]
    with_worth(summary, "sv")
    assert summary[0]["has_worth"] and summary[0]["points"][0]["worth_text"] == \
        "294\u00a0946\u00a0±\u00a066\u00a0105"                                        # 302d
    assert summary[0]["points"][1]["worth_text"] == ""
    assert summary[1]["has_worth"] is False                      # no column without values
    template = (ROOT / "src" / "web" / "templates" / "results.html").read_text(encoding="utf-8")
    assert template.count('{% if interval.has_worth %}<td class="num">{{ p.worth_text or "–" }}</td>{% endif %}') == 2


def test_the_reporting_carries_the_value():
    source = (ROOT / "src" / "JBGDarkNumberReporting.py").read_text(encoding="utf-8")
    assert '("worth", "value"), ("worth_sd", "value_sd")' in source              # 302d
