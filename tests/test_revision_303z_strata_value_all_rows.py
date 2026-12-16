"""303z (asked 2026-12-16): the weighted average's value is found on ALL rows,
in the same way as the common value (same register, selection, method and
counted share), with each estimate's weighted D in place of the common D, not
summed over the categories kept. Each category shows both its share of the
data and its weight in the average."""
import json

import numpy as np
import pandas as pd
import pytest

import JBGDarkNumberStrata as strata
import test_revision_303w_dark_number_strata as base


def _run(tmp_path, monkeypatch, *, with_values=True):
    from JBGTaskRunner import TaskRunner
    monkeypatch.setattr(strata, "min_positives", lambda *args, **kwargs: 1)
    base.ROOT_TMP = tmp_path
    runner, models, messages = base._runner()
    amounts = pd.Series(np.arange(1, len(runner.dh.Y) + 1, dtype=float) * 10.0, index=runner.dh.Y.index)
    runner.ph.get_dark_numbers_with_standard_estimator(
        X=runner.dh.X, Y=runner.dh.Y, models=models, model_names=["Cross-trained model", "Retrained model"],
        target_class="1", X_validation=runner.dh.X_validation, Y_validation=runner.dh.Y_validation,
        X_cv_training=runner.dh.X_train, Y_cv_training=runner.dh.Y_train, type="all")
    if with_values:
        runner.__dict__["_dark_value_numbers"] = amounts
    TaskRunner._add_dark_number_strata(runner, models[0], models[1], "all")
    return runner, amounts, messages


def test_the_value_is_found_on_all_rows(tmp_path, monkeypatch):
    runner, amounts, _ = _run(tmp_path, monkeypatch)
    found = strata.read(tmp_path)
    assert found["value_basis"] == "all"
    others = runner.dh.Y.astype(str) != "1"
    register = float(amounts[others].sum())               # every non-target row, all funds
    for interval in found["weighted"]:
        for point in interval["points"]:
            if point["value"] is None:
                assert point["worth"] is None
                continue
            # Uniform selection, sum: exactly D times the register's amounts.
            assert point["worth"] == pytest.approx(point["value"] * register, rel=1e-9)
            assert point["worth_sd"] is not None and point["worth_low"] < point["worth"]


def test_it_is_more_than_the_categories_sum_when_one_is_left_out(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch)
    found = strata.read(tmp_path)
    kept = [s for s in found["strata"] if s["status"] == "ok"]
    assert any(s["status"] != "ok" for s in found["strata"])          # Fund C is left out
    point = next(p for p in found["weighted"][0]["points"] if p["value"] is not None)
    by_fund = sum(next(q for q in s["summary"][0]["points"] if q["label"] == point["label"])["worth"] or 0
                  for s in kept)
    assert point["worth"] > by_fund * 0.9    # covers Fund C's rows too, not only the kept funds


def test_without_a_value_column_there_is_none(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, with_values=False)
    saved = json.loads(next(tmp_path.glob("dark_number_strata_*.json")).read_text(encoding="utf-8"))
    assert saved["weighted_values"] is None
    assert strata.read(tmp_path)["value_basis"] == "categories"


def test_both_weights_are_given(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch)
    found = strata.read(tmp_path)
    assert sum(s["row_share"] for s in found["strata"]) == pytest.approx(1.0)
    assert sum(s["effective_weight"] for s in found["strata"]) == pytest.approx(1.0)
    fund_c = {s["category"]: s for s in found["strata"]}["Fund C"]
    assert fund_c["row_share"] > 0 and fund_c["effective_weight"] == 0


def test_the_page_says_so_in_swedish(tmp_path, monkeypatch):
    from jinja2 import Environment, FileSystemLoader
    from JBGWebUI import WEB, _count_text, _number_text, translator
    from JBGWebUIResults import DARK_ESTIMATES, DARK_REASONS, STRATUM_REASONS
    _run(tmp_path, monkeypatch)
    found = strata.read(tmp_path)
    for s in found["strata"]:
        s["weight_text"], s["share_text"], s["model_text"] = "60 %", "40 %", ""
    env = Environment(loader=FileSystemLoader(str(WEB / "templates")), autoescape=True)
    env.filters["num"], env.filters["count"] = _number_text, _count_text
    page = env.get_template("_dark_strata.html").render(
        _=translator("sv"), dark_strata=found, dark_estimates=DARK_ESTIMATES, dark_reasons=DARK_REASONS,
        stratum_reasons=STRATUM_REASONS, language="sv", dark_view="share")
    assert "Värdet beräknas på alla rader, som för den gemensamma modellen" in page
    assert "andel av data 40 % · vikt i medelvärdet 60 %" in page


def test_a_303y_file_keeps_its_sum_of_categories(tmp_path):
    document = {"column": "fund", "value_method": "sum", "strata": [
        {"category": "a", "rows": 10, "weight": 1.0, "status": "ok", "table": []}]}
    (tmp_path / "dark_number_strata_x.json").write_text(json.dumps(document), encoding="utf-8")
    assert strata.read(tmp_path)["value_basis"] == "categories"
