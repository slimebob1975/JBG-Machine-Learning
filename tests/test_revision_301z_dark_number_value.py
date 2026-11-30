"""301z (asked 2026-11-27): the value of each Dark Number from a numeric column:
the SUM or AVERAGE of the hidden rows among the rows of the other classes,
chosen uniformly or weighted by the model's probability (agreed 2026-11-27),
as a mean with bounds at -/+ one standard deviation; exact where a formula
serves, sampled otherwise."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from JBGDarkNumberValue import add_values, chances, estimate

ROOT = Path(__file__).resolve().parent.parent


def test_the_exact_sum_agrees_with_sampling():
    rng = np.random.default_rng(1)
    x = rng.lognormal(8, 1, 3000)
    p = chances(0.02, None, 3000)
    mean, sd, how = estimate(x, p, method="sum", sample_rows=None, iterations=0, rng=rng)
    assert how == "exact"
    assert mean == pytest.approx(0.02 * x.sum()) and sd == pytest.approx(np.sqrt(0.02 * 0.98 * (x ** 2).sum()))
    s_mean, s_sd, s_how = estimate(x, p, method="sum", sample_rows=2999, iterations=3000,
                                   rng=np.random.default_rng(2))
    assert s_how == "sampled"
    assert s_mean == pytest.approx(mean, rel=0.03) and s_sd == pytest.approx(sd, rel=0.1)


def test_weighted_chances_add_up_to_d_times_n():
    rng = np.random.default_rng(3)
    for share in (0.01, 0.3, 1.0):
        w = np.r_[np.zeros(500), rng.beta(0.5, 5, 500)]            # half get no chance from the model
        p = chances(share, w, 1000)
        assert p.sum() == pytest.approx(share * 1000) and 0 <= p.min() and p.max() <= 1
    assert np.allclose(chances(1.0, np.r_[np.zeros(9), [1.0]], 10), 1.0)


def test_missing_values_and_the_average():
    x = np.array([10.0, np.nan, 30.0, 50.0])
    mean, _, how = estimate(x, np.ones(4), method="sum", sample_rows=None, iterations=0,
                            rng=np.random.default_rng(0))
    assert (mean, how) == (90.0, "exact")                          # missing counts as 0
    mean, sd, how = estimate(x, np.ones(4), method="average", sample_rows=None, iterations=50,
                             rng=np.random.default_rng(0))
    assert (round(mean, 6), how) == (30.0, "sampled") and sd == 0.0     # left out of the average


def _computed():
    from test_dark_number_dense_input import dataset, fitted_models
    from test_revision_300y_standard_estimator import _handler, _run
    X, y = dataset()
    ph, _ = _handler(c_max=100.0)
    _run(ph, fitted_models(X, y))
    amount = pd.Series(np.random.default_rng(0).lognormal(7, 1, len(y)), index=y.index)
    return ph, y, amount


def test_each_estimate_uses_its_own_rows():
    ph, y, amount = _computed()
    probabilities = ph.dark_number_class_probabilities
    table = add_values(ph.dark_numbers, probabilities=probabilities, labels=y, values=amount)
    assert list(table.columns[-5:]) == ["value", "value_sd", "value_low", "value_high", "value_how"]
    names = table["Model type"].replace("", np.nan).ffill()
    test_rows = probabilities["D_cv_test - Cross"].index
    other_sum = amount[[i for i in test_rows if y[i] != 1]].sum()
    first = table[names == "D_cv_test - Cross"].iloc[0]
    assert first["value"] == pytest.approx(first["dark_number"] * other_sum)
    assert first["value_low"] == pytest.approx(first["value"] - first["value_sd"])
    full = table[names == "D_retrained_full - Retrained"].iloc[0]
    assert full["value"] == pytest.approx(full["dark_number"] * amount[y != 1].sum())
    weighted = add_values(ph.dark_numbers, probabilities=probabilities, labels=y, values=amount,
                          selection="weighted")
    assert "weighted" in weighted["value_how"].iloc[0]
    undefined = ph.dark_numbers.copy()
    undefined["dark_number"] = np.nan
    assert add_values(undefined, probabilities=probabilities, labels=y, values=amount)["value"].isna().all()


def test_the_task_runner_never_stops_on_a_value_problem():
    from JBGTaskRunner import TaskRunner
    ph, y, amount = _computed()
    warnings = []
    runner = SimpleNamespace(
        config=SimpleNamespace(mode=SimpleNamespace(dark_number_value_column="belopp",
                                                    dark_number_value_method="sum",
                                                    dark_number_value_selection="uniform",
                                                    dark_number_value_sample_rows=None,
                                                    dark_number_value_iterations=100,
                                                    random_state=42)),
        ph=ph, dh=SimpleNamespace(dataset=pd.DataFrame({"belopp": amount}), Y=y),
        logger=SimpleNamespace(print_warning=warnings.append, print_info=lambda *a: None))
    TaskRunner._add_dark_number_values(runner)
    assert "value" in ph.dark_numbers.columns and not warnings
    ph.dark_numbers = ph.dark_numbers.drop(columns=["value", "value_sd", "value_low", "value_high",
                                                    "value_how"])
    runner.dh.dataset = pd.DataFrame({"belopp": ["hög"] * len(y)}, index=y.index)
    TaskRunner._add_dark_number_values(runner)
    assert "value" not in ph.dark_numbers.columns and "is not numeric" in warnings[-1]
    runner.config.mode.dark_number_value_column = "saknas"
    TaskRunner._add_dark_number_values(runner)
    assert "is not one of the model's columns" in warnings[-1]      # 302b: says what to do


def test_the_settings_form_and_view():
    from Config import Config
    from JBGConfigSchema import configuration_schema
    from JBGConfigurationService import _server_template
    from JBGWebUI import translator
    from JBGWebUIResults import DARK_COLUMNS, readable_dark_table
    mode = Config.Mode()
    assert (mode.dark_number_value_column, mode.dark_number_value_method,
            mode.dark_number_value_selection, mode.dark_number_value_sample_rows,
            mode.dark_number_value_iterations) == ("", "sum", "uniform", None, 1000)
    for bad in ({"dark_number_value_method": "max"}, {"dark_number_value_selection": "x"},
                {"dark_number_value_iterations": 5}, {"dark_number_value_sample_rows": 3}):
        with pytest.raises(ValueError):
            Config.Mode(**bad).validate()
    assert Config.LATER_KEYS["mode"]["dark_number_value_column"] == ""
    fields = {f["key"]: f for f in configuration_schema("csv", translator("sv"), _server_template())["fields"]}
    assert fields["mode.dark_number_value_column"]["label"] == "Värdekolumn"
    assert [o["label"] for o in fields["mode.dark_number_value_selection"]["options"]] == \
        ["Likformigt", "Viktat med modellens sannolikhet"]
    detail = {"columns": ["value", "value_sd", "value_low", "value_how"],
              "rows": [[294945.9, 66104.7, 228841.2, "sum, weighted, exact"]]}
    readable_dark_table(detail, translator("sv"), "sv")
    # 302d: the value and its spread in one column; the bounds are dropped.
    assert detail["columns"] == ["value", "value_how"]
    assert detail["rows"][0] == ["294\u00a0946\u00a0±\u00a066\u00a0105", "Summa, viktat, exakt"]
    assert DARK_COLUMNS["value"] == "Value (± sd)"                  # 302d


def test_the_guides():
    sv = " ".join((ROOT / "docs" / "user_guide.sv.md").read_text(encoding="utf-8").split())
    assert "**Mörkertalets värde.** Med en **Värdekolumn**" in sv
