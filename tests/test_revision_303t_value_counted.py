"""303t (agreed 2026-12-09): a share of each Dark Number's value counted,
0-100 % with a slider, default 100 %, such as the share of an amount found to
be paid in error. A hidden case's share can never be seen, so it is one assumed
constant, best the known cases' amount-weighted share. A constant scales every
sample alike, so the value, its standard deviation and both bounds are
multiplied by it afterwards, with the same result as scaling each value first
(asked 2026-12-09). No spread of the share is modelled: the user's study showed
shares far from any simple distribution and linked to the amount (agreed
2026-12-09; empirical sampling is in the BACKLOG). Below 100 % "Value found as"
says so; at 100 % everything is as before."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from JBGDarkNumberValue import COLUMNS, add_values
from test_revision_301z_dark_number_value import _computed

ROOT = Path(__file__).resolve().parents[1]
NUMBERS = ["value", "value_sd", "value_low", "value_high"]


@pytest.fixture(scope="module")
def computed():
    return _computed()


def _table(computed, values, **settings):
    ph, y, _ = computed
    return add_values(ph.dark_numbers, probabilities=ph.dark_number_class_probabilities,
                      labels=y, values=values, **settings)


# --- The mathematics ----------------------------------------------------------------------

@pytest.mark.parametrize("settings", [
    {"method": "sum"},                                                   # exact
    {"method": "sum", "selection": "weighted"},
    {"method": "sum", "sample_rows": 50, "iterations": 300},            # sampled
    {"method": "average", "iterations": 300},
    {"method": "average", "selection": "weighted", "iterations": 300},
])
def test_scaling_afterwards_equals_scaling_each_value(computed, settings):
    _, _, amount = computed
    for counted in (72.9362, 0.0, 38.8786):
        after = _table(computed, amount, counted=counted, **settings)
        before = _table(computed, amount * (counted / 100.0), **settings)
        for column in NUMBERS:
            assert np.allclose(after[column].astype(float), before[column].astype(float),
                               rtol=1e-9, atol=1e-6, equal_nan=True), (column, counted)


def test_the_bounds_stay_mean_minus_and_plus_the_sd(computed):
    table = _table(computed, computed[2], counted=60.0)
    assert np.allclose(table["value_low"], table["value"] - table["value_sd"])
    assert np.allclose(table["value_high"], table["value"] + table["value_sd"])


def test_100_percent_is_as_before(computed):
    _, _, amount = computed
    pd.testing.assert_frame_equal(_table(computed, amount), _table(computed, amount, counted=100.0))
    assert not _table(computed, amount)["value_how"].str.contains("counted").any()


def test_below_100_percent_the_way_says_so(computed):
    how = _table(computed, computed[2], counted=60.0)["value_how"]
    assert how.str.endswith(", counted:60").all()
    assert _table(computed, computed[2], counted=72.9362)["value_how"].iloc[0].endswith(
        ", counted:72.9362")


def test_an_undefined_dark_number_stays_empty(computed):
    ph, y, amount = computed
    undefined = ph.dark_numbers.copy()
    undefined["dark_number"] = np.nan
    table = add_values(undefined, probabilities=ph.dark_number_class_probabilities, labels=y,
                       values=amount, counted=60.0)
    assert table["value"].isna().all() and (table["value_how"] == "").all()


@pytest.mark.parametrize("counted", [-1.0, 100.5])
def test_out_of_range_is_refused(computed, counted):
    with pytest.raises(ValueError):
        _table(computed, computed[2], counted=counted)


def test_the_columns_are_unchanged():
    assert COLUMNS == ("value", "value_sd", "value_low", "value_high", "value_how")


def test_no_spread_of_the_share_is_modelled():
    import inspect
    from Config import Config
    assert "counted_sd" not in inspect.signature(add_values).parameters
    assert not hasattr(Config.Mode(), "dark_number_value_counted_sd")


# --- The setting --------------------------------------------------------------------------

def test_the_setting_and_its_checks():
    from Config import Config
    assert Config.Mode().dark_number_value_counted == 100.0
    assert Config.LATER_KEYS["mode"]["dark_number_value_counted"] == 100.0
    for bad in (-0.1, 100.1):
        with pytest.raises(ValueError):
            Config.Mode(dark_number_value_counted=bad).validate()
    Config.Mode(dark_number_value_counted=0.0).validate()


def test_the_run_passes_it_on():
    from types import SimpleNamespace
    from JBGTaskRunner import TaskRunner
    ph, y, amount = _computed()
    runner = SimpleNamespace(
        config=SimpleNamespace(mode=SimpleNamespace(
            dark_number_value_column="belopp", dark_number_value_method="sum",
            dark_number_value_selection="uniform", dark_number_value_sample_rows=None,
            dark_number_value_iterations=100, dark_number_value_counted=60.0,
            random_state=42)),
        ph=ph, dh=SimpleNamespace(dataset=pd.DataFrame({"belopp": amount}), Y=y),
        logger=SimpleNamespace(print_warning=lambda *a: None, print_info=lambda *a: None))
    TaskRunner._add_dark_number_values(runner)
    assert ph.dark_numbers["value_how"].str.endswith(", counted:60").all()
    full = add_values(ph.dark_numbers.drop(columns=list(COLUMNS)),
                      probabilities=ph.dark_number_class_probabilities, labels=y, values=amount)
    assert np.allclose(ph.dark_numbers["value"], 0.6 * full["value"])


def test_the_method_record_keeps_it():
    from Config import Config
    from JBGDarkNumberRecord import parameters
    config = Config()
    config.mode.dark_number_value_counted = 60.0
    assert parameters(config, {})["value_counted"] == 60.0


def test_a_portable_configuration_carries_it():
    from JBGPortableConfiguration import PORTABLE_FIELDS
    assert "dark_number_value_counted" in PORTABLE_FIELDS["mode"]


def test_saving_checks_it(tmp_path):
    pytest.importorskip("fastapi")
    from test_revision_288a_project_runs import _client, _setup
    with _client(tmp_path) as client:
        project, _, configuration = _setup(client)
        settings = client.get(f"/api/projects/{project}/configurations/{configuration}").json()[
            "settings"]
        settings["mode"]["dark_number_value_counted"] = 72.9362
        good = client.post(f"/api/projects/{project}/configurations",
                           json={"name": "ALF97", "settings": settings})
        settings["mode"]["dark_number_value_counted"] = 120.0
        bad = client.post(f"/api/projects/{project}/configurations",
                          json={"name": "Too much", "settings": settings})
    assert good.status_code == 201 and bad.status_code == 422


# --- The form and the view ----------------------------------------------------------------

def test_the_schema_has_a_percent_slider():
    from JBGConfigSchema import configuration_schema
    from JBGConfigurationService import _server_template
    from JBGWebUI import translator
    fields = {f["key"]: f for f in configuration_schema("csv", translator("sv"),
                                                         _server_template())["fields"]}
    field = fields["mode.dark_number_value_counted"]
    assert (field["kind"], field["minimum"], field["maximum"], field["label"]) == (
        "percent", 0.0, 100.0, "Andel av värdet som räknas")
    assert field.get("after_formula") and "beloppsvägda andel" in field["help"]


def test_the_form_shows_the_slider(tmp_path):
    pytest.importorskip("fastapi")
    from test_revision_288a_project_runs import _client, _setup
    with _client(tmp_path) as client:
        project, _, configuration = _setup(client)
        client.post(f"/ui/projects/{project}/open")
        page = client.get(f"/ui/configuration?configuration={configuration}").text
    assert 'name="f:mode.dark_number_value_counted" min="0" max="100" step="0.1"' in page   # 304a: steps of 0.1
    assert 'value="100" data-percent-slider>' in page
    assert 'data-percent-output>100 %</output>' in page
    assert page.index("<h4>Mörkertalets värde</h4>") < page.index(
        'name="f:mode.dark_number_value_counted"')


def test_the_form_reads_the_slider():
    from JBGConfigSchema import configuration_schema
    from JBGConfigurationService import _server_template
    from JBGWebUI import translator
    from JBGWebUIConfigurations import convert_form
    schema = configuration_schema("csv", translator("sv"), _server_template())
    field = next(f for f in schema["fields"] if f["key"] == "mode.dark_number_value_counted")
    only = {**schema, "fields": [field]}

    class Form(dict):
        def getlist(self, key):
            return [self[key]] if key in self else []
    settings, errors = convert_form(only, Form({"f:mode.dark_number_value_counted": "73"}))
    assert errors == {} and settings["mode"]["dark_number_value_counted"] == 73.0
    _, errors = convert_form(only, Form({"f:mode.dark_number_value_counted": "120"}))
    assert errors


def test_the_script_follows_the_slider():
    script = (ROOT / "src" / "web" / "static" / "jbg.js").read_text(encoding="utf-8")
    assert 'document.querySelectorAll("[data-percent-slider]")' in script
    assert 'output.textContent = slider.value + " %";' in script


def test_the_view_says_what_share_counts():
    from JBGWebUI import translator
    from JBGWebUIResults import readable_dark_table
    for language, expected in (("sv", "Summa, likformigt, exakt, 60 % räknas"),
                               ("en", "Sum, uniformly, exact, 60 % counted")):
        detail = {"columns": ["value", "value_sd", "value_how"],
                  "rows": [[600.0, 60.0, "sum, uniform, exact, counted:60"]]}
        readable_dark_table(detail, translator(language), language)
        assert detail["rows"][0][-1] == expected
    detail = {"columns": ["value", "value_sd", "value_how"],
              "rows": [[600.0, 60.0, "sum, uniform, exact, counted:72.9362"]]}
    readable_dark_table(detail, translator("sv"), "sv")
    assert detail["rows"][0][-1].endswith("72,9362 % räknas")


def test_the_texts_are_swedish():
    from JBGWebUI import translator
    catalog = translator("sv")
    for text in ("Share of the value counted", "{share} % counted"):
        assert catalog(text) != text, text


# --- The guides and the BACKLOG -----------------------------------------------------------

def test_the_guides():
    en = " ".join((ROOT / "docs" / "user_guide.en.md").read_text(encoding="utf-8").split())
    sv = " ".join((ROOT / "docs" / "user_guide.sv.md").read_text(encoding="utf-8").split())
    # The Configuration section points to the setting...
    assert "slider **Share of the value counted** (100 % by default)" in en
    assert "reglaget **Andel av värdet som räknas** (100 % som standard)" in sv
    # ...and the Results section explains it.
    assert "**Share of the value counted.**" in en and '"60 % counted"' in en
    assert "**Andel av värdet som räknas.**" in sv and "”60 % räknas”" in sv
    assert "amount-weighted share" in en and "beloppsvägda andel" in sv
    assert "Give it the role Ignored." in en and "Ge den rollen Ignoreras." in sv


def test_the_backlog_has_empirical_sampling():
    backlog = (ROOT / "BACKLOG.md").read_text(encoding="utf-8")
    assert "Empirical sampling of the Dark Number value's share" in backlog
    assert "same amount band" in backlog
