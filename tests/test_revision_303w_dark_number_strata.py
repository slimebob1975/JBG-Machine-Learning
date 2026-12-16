"""303w (asked 2026-12-12): Dark Numbers per category, weighted together.

"Compute a weighted average by stratifying over" a categorical column (such as
a fund): for each category, temporary models of the same pipeline with the
common run's hyperparameters are trained on its rows, and the four estimates
are computed as for the common model. Each category is weighted by its share
of the rows; a category whose estimate is undefined is left out of that
estimate's average. A summed value is the categories' sum. The common result
is kept unchanged; the Results tab shows the weighted average first, each
category in a folded section, and then the common model's result. Default:
no stratification. Category names stay in the run's files, never in the log."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import JBGDarkNumberStrata as strata

ROOT = Path(__file__).resolve().parent.parent


# --- The weighted average ----------------------------------------------------------------------

def _stratum(weight, values, worths=None, sds=None, status="ok"):
    labels = ("D_cv_test", "D_cv_full", "D_re_full", "D_comb")
    points = []
    for index, label in enumerate(labels):
        value = values[index]
        points.append({"label": label, "value": value, "reason": "" if value is not None else "undefined rate",
                       "worth": None if worths is None else worths[index],
                       "worth_sd": None if sds is None else sds[index]})
    return {"weight": weight, "status": status,
            "summary": [{"formula": "single_alpha", "target": "1", "points": points}]}


def test_each_category_is_weighted_by_its_rows():
    result = strata.weighted([_stratum(0.75, [0.1, 0.2, 0.3, 0.4]),
                              _stratum(0.25, [0.5, 0.6, 0.7, 0.8])])
    points = {p["label"]: p for p in result[0]["points"]}
    assert points["D_cv_test"]["value"] == pytest.approx(0.75 * 0.1 + 0.25 * 0.5)
    assert points["D_comb"]["value"] == pytest.approx(0.75 * 0.4 + 0.25 * 0.8)
    assert points["D_cv_full"]["strata"] == 2 and points["D_cv_full"]["strata_total"] == 2


def test_an_undefined_category_is_left_out_and_the_weights_renormalised():
    result = strata.weighted([_stratum(0.5, [None, 0.2, 0.3, 0.4]),
                              _stratum(0.3, [0.6, 0.6, 0.6, 0.6]),
                              {"weight": 0.2, "status": "undefined", "summary": []}])
    points = {p["label"]: p for p in result[0]["points"]}
    assert points["D_cv_test"]["value"] == pytest.approx(0.6)          # only the second
    assert points["D_cv_test"]["strata"] == 1 and points["D_cv_test"]["strata_total"] == 3
    assert points["D_cv_full"]["value"] == pytest.approx((0.5 * 0.2 + 0.3 * 0.6) / 0.8)
    every = strata.weighted([_stratum(0.5, [None] * 4)])
    assert every[0]["points"][0]["reason"] == "undefined in every category"


def test_a_summed_value_adds_up_and_an_average_is_weighted():
    parts = [_stratum(0.75, [0.1] * 4, worths=[100.0] * 4, sds=[3.0] * 4),
             _stratum(0.25, [0.2] * 4, worths=[300.0] * 4, sds=[4.0] * 4)]
    summed = strata.weighted(parts, "sum")[0]["points"][0]
    assert summed["worth"] == pytest.approx(400.0) and summed["worth_sd"] == pytest.approx(5.0)
    assert summed["worth_low"] == pytest.approx(395.0) and summed["worth_high"] == pytest.approx(405.0)
    average = strata.weighted(parts, "average")[0]["points"][0]
    assert average["worth"] == pytest.approx(0.75 * 100 + 0.25 * 300)
    assert average["worth_sd"] == pytest.approx(np.hypot(0.75 * 3, 0.25 * 4))


def test_categories_are_sorted_and_empty_ones_skipped():
    labels = pd.Series(["B", "a", None, " ", "B", "C"], index=[10, 11, 12, 13, 14, 15])
    groups = strata.stratum_groups(labels)
    assert [name for name, _ in groups] == ["a", "B", "C"]
    assert dict(groups)["B"] == [10, 14]


def test_the_file_is_told_apart_from_the_main_table(tmp_path):
    path = strata.strata_path(tmp_path / "dark_numbers_r__train.csv")
    assert path.name == "dark_number_strata_r__train.json"
    assert not path.name.startswith("dark_numbers_")           # the main table's prefix
    assert strata.read(tmp_path) is None                      # not stratified


# --- A computation with temporary models ----------------------------------------------------------

def _runner(column="fund", use_metas=False, target="1"):
    from test_dark_number_dense_input import dataset, fitted_models
    from test_revision_300y_standard_estimator import _handler
    X, y = dataset()
    X.index = y.index = pd.RangeIndex(100, 100 + len(y))
    ph, _ = _handler(c_max=100.0)
    ph.get_dark_numbers = type(ph).get_dark_numbers.__get__(ph)
    models = fitted_models(X, y)
    funds = pd.Series(np.where(np.arange(len(y)) % 2 == 0, "Fund A", "Fund B"), index=y.index)
    funds.iloc[:6] = "Fund C"                                   # small: one class only below
    y = y.copy()
    y.iloc[:6] = 0
    messages = []
    log = SimpleNamespace(print_warning=lambda text: messages.append(text),
                          print_info=lambda text: messages.append(text),
                          print_progress=lambda message="", **_: messages.append(message))
    ph.handler.logger.print_warning = log.print_warning
    mode = SimpleNamespace(dark_number_stratify_by=column, dark_number_value_method="sum",
                           use_metas=use_metas)
    for name, value in vars(ph.handler.config.mode).items():
        setattr(mode, name, value)
    ph.handler.config.mode = mode
    from JBGTaskRunner import TaskRunner
    runner = SimpleNamespace(
        config=SimpleNamespace(mode=mode, get_dark_number_target=lambda: target,
                               get_output_filepath=lambda kind: str(ROOT_TMP / f"{kind}_r__train.csv")),
        regression_suite=False, ph=ph, logger=log, datalayer=None,
        dh=SimpleNamespace(dataset=pd.DataFrame({"fund": funds}), X=X, Y=y,
                           X_train=X.iloc[:120], Y_train=y.iloc[:120],
                           X_validation=X.iloc[120:], Y_validation=y.iloc[120:]))
    for name in ("_row_column", "_dark_numbers_of_stratum", "_dark_value_options",
                 "_weighted_dark_number_values"):                      # 303z
        setattr(runner, name, getattr(TaskRunner, name).__get__(runner))
    return runner, models, messages


ROOT_TMP = None


@pytest.fixture
def computed(tmp_path, monkeypatch):
    global ROOT_TMP
    ROOT_TMP = tmp_path
    # 303x leaves out categories with fewer than 134 training positives; these
    # synthetic funds have about 25, so the minimum is lowered for the mechanics.
    monkeypatch.setattr(strata, "min_positives", lambda *args, **kwargs: 1)
    from JBGTaskRunner import TaskRunner
    runner, models, messages = _runner()
    ph = runner.ph
    ph.get_dark_numbers_with_standard_estimator(
        X=runner.dh.X, Y=runner.dh.Y, models=models, model_names=["Cross-trained model", "Retrained model"],
        target_class="1", X_validation=runner.dh.X_validation, Y_validation=runner.dh.Y_validation,
        X_cv_training=runner.dh.X_train, Y_cv_training=runner.dh.Y_train, type="all")
    common = ph.dark_numbers.copy()
    keys = sorted(key for key in ph.__dict__ if "dark_numb" in key)
    TaskRunner._add_dark_number_strata(runner, models[0], models[1], "all")
    return runner, common, keys, messages, tmp_path


def test_every_category_is_computed_and_saved(computed):
    runner, _, _, _, folder = computed
    found = strata.read(folder)
    assert found["column"] == "fund" and found["value_method"] == "sum"
    names = [s["category"] for s in found["strata"]]
    assert names == ["Fund A", "Fund B", "Fund C"]
    by_name = {s["category"]: s for s in found["strata"]}
    assert by_name["Fund C"]["status"] == "undefined" and by_name["Fund C"]["reason"] == "no_target"
    assert by_name["Fund A"]["status"] == "ok" and by_name["Fund A"]["summary"]
    assert sum(s["rows"] for s in found["strata"]) == len(runner.dh.Y)
    # 303x: a category left out has weight 0; the weights in the average add up to 1.
    assert sum(s["effective_weight"] for s in found["strata"]) == pytest.approx(1.0)
    assert by_name["Fund C"]["weight"] == 0
    assert found["with_result"] == 2 and found["weighted"][0]["target"] == "1"


def test_the_common_result_is_kept(computed):
    runner, common, keys, _, _ = computed
    pd.testing.assert_frame_equal(runner.ph.dark_numbers, common)
    assert sorted(key for key in runner.ph.__dict__ if "dark_numb" in key) == keys
    assert "_dark_number_stratum" not in runner.ph.__dict__


def test_category_names_never_reach_the_log(computed):
    _, _, _, messages, _ = computed
    assert any("category 1 of 3" in text for text in messages)
    assert not any("Fund" in text for text in messages)


def test_the_temporary_models_use_the_same_hyperparameters():
    from test_dark_number_dense_input import dataset, fitted_models
    from test_dark_number_dense_input import handler
    X, y = dataset()
    model = fitted_models(X, y)[0]
    copy = handler().fit_temporary_copy(model, X.iloc[:80], y.iloc[:80])
    assert copy is not model and copy.get_params()["HIST__max_iter"] == 8
    assert hasattr(copy.steps[-1][1], "n_iter_") and model.steps[-1][1].n_iter_ is not None


def test_without_the_setting_nothing_happens(tmp_path):
    global ROOT_TMP
    ROOT_TMP = tmp_path
    from JBGTaskRunner import TaskRunner
    runner, models, _ = _runner(column="")
    TaskRunner._add_dark_number_strata(runner, models[0], models[1], "all")
    assert strata.read(tmp_path) is None


def test_a_column_the_model_does_not_use_needs_metadata(tmp_path):
    global ROOT_TMP
    ROOT_TMP = tmp_path
    from JBGTaskRunner import TaskRunner
    runner, models, messages = _runner(column="elsewhere")
    TaskRunner._add_dark_number_strata(runner, models[0], models[1], "all")
    assert strata.read(tmp_path) is None and "Pass on metadata" in messages[-1]


# --- The run panel ------------------------------------------------------------------------------

def test_the_panel_context_takes_the_category_count_only():
    from JBGRunOverview import inner_context
    base = {"class": "1", "model": "retrained", "estimate": 1, "estimates": 2, "folds": 4, "repeats": 2}
    assert inner_context("correction_folds", base) == base
    assert inner_context("correction_folds", dict(base, stratum=3, strata=24))["stratum"] == 3
    assert inner_context("correction_folds", dict(base, stratum=25, strata=24)) is None
    assert inner_context("correction_folds", dict(base, stratum="Fund A", strata=24)) is None
    assert inner_context("correction_folds", dict(base, stratum=1)) is None
    panel = (ROOT / "src" / "web" / "templates" / "_run_panel.html").read_text(encoding="utf-8")
    assert "{k}" in panel and "data-inner-context-stratum" in panel
    script = (ROOT / "src" / "web" / "static" / "jbg.js").read_text(encoding="utf-8")
    assert "data-inner-context-stratum" in script


# --- The setting --------------------------------------------------------------------------------

def test_the_setting_defaults_to_no_stratification():
    from Config import Config
    from JBGDarkNumberRecord import parameters
    from JBGPortableConfiguration import PORTABLE_FIELDS
    config = Config()
    assert config.mode.dark_number_stratify_by == ""
    assert "dark_number_stratify_by" in PORTABLE_FIELDS["mode"]
    config.mode.dark_number_stratify_by = "fund"
    assert parameters(config, {})["stratify_by"] == "fund"


def test_the_schema_offers_it_with_the_dark_numbers():
    from JBGConfigSchema import configuration_schema
    from JBGConfigurationService import _server_template
    from JBGWebUI import translator
    fields = configuration_schema("csv", translator("sv"), _server_template())["fields"]
    field = next(f for f in fields if f["key"] == "mode.dark_number_stratify_by")
    assert field["kind"] == "column" and field["group"] == "dark_numbers"
    assert field["label"] == "Beräkna ett viktat medelvärde genom att stratifiera över"
    assert not field.get("after_formula")                       # not under "the value"


def test_the_form_offers_categorical_and_group_columns():
    text = (ROOT / "src" / "web" / "templates" / "configuration.html").read_text(encoding="utf-8")
    assert 'f.key == "mode.dark_number_stratify_by"' in text and "stratify_columns" in text
    source = (ROOT / "src" / "JBGWebUIConfigurations.py").read_text(encoding="utf-8")
    assert 'roles.by_role("categorical") + roles.by_role("group")' in source


def test_a_portable_mapping_renames_it():
    from JBGDatasetRoles import DatasetRoles
    from JBGPortableConfiguration import remap_settings
    reference = DatasetRoles.from_mapping({"id": "id", "y": "class", "fund": "categorical"})
    destination = DatasetRoles.from_mapping({"id": "id", "y": "class", "fond": "categorical"})
    settings = {"mode": {"dark_number_stratify_by": "fund"}}
    remap_settings(settings, reference, destination, {"fund": "fond"})
    assert settings["mode"]["dark_number_stratify_by"] == "fond"


# --- The Results tab ----------------------------------------------------------------------------

def test_the_results_tab_shows_the_average_and_folded_categories(computed):
    from jinja2 import Environment, FileSystemLoader
    from JBGWebUI import WEB, _count_text, _number_text, translator
    from JBGWebUIResults import DARK_ESTIMATES, DARK_REASONS, STRATUM_REASONS, with_percentages, with_worth
    _, _, _, _, folder = computed
    found = strata.read(folder)
    for part in [found["weighted"]] + [s["summary"] for s in found["strata"]]:
        with_worth(with_percentages(part, "sv"), "sv")
    for s in found["strata"]:
        s["weight_text"] = "50 %"
    env = Environment(loader=FileSystemLoader(str(WEB / "templates")), autoescape=True)
    env.filters["num"], env.filters["count"] = _number_text, _count_text
    page = env.get_template("_dark_strata.html").render(
        _=translator("sv"), dark_strata=found, dark_estimates=DARK_ESTIMATES,
        dark_reasons=DARK_REASONS, stratum_reasons=STRATUM_REASONS, language="sv", dark_view="share")
    assert "Viktat medelvärde över kategorierna i “fund”" in page
    assert page.count('<details class="dark-stratum">') == 3
    assert "Inga rader av målklassen i den här kategorin" in page
    assert "Alla kategorier, en gemensam modell" in page
    results = (WEB / "templates" / "results.html").read_text(encoding="utf-8")
    assert results.index('include "_dark_strata.html"') < results.index("{% for interval in dark_summary %}")
