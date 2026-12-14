"""303y (asked 2026-12-14): each category's fold shows its own calculation
table and confusion matrices, laid out as the common model's."""
import json
from pathlib import Path

import pytest

import JBGDarkNumberStrata as strata
import test_revision_303w_dark_number_strata as base


def _run(tmp_path, monkeypatch):
    from JBGTaskRunner import TaskRunner
    monkeypatch.setattr(strata, "min_positives", lambda *args, **kwargs: 1)
    base.ROOT_TMP = tmp_path
    runner, models, _ = base._runner()
    runner.ph.get_dark_numbers_with_standard_estimator(
        X=runner.dh.X, Y=runner.dh.Y, models=models, model_names=["Cross-trained model", "Retrained model"],
        target_class="1", X_validation=runner.dh.X_validation, Y_validation=runner.dh.Y_validation,
        X_cv_training=runner.dh.X_train, Y_cv_training=runner.dh.Y_train, type="all")
    common = runner.ph.dark_numb_conf_matrix.copy()
    TaskRunner._add_dark_number_strata(runner, models[0], models[1], "all")
    return runner, common


def test_each_category_saves_its_matrices(tmp_path, monkeypatch):
    runner, common = _run(tmp_path, monkeypatch)
    import pandas as pd
    pd.testing.assert_frame_equal(runner.ph.dark_numb_conf_matrix, common)   # the common one kept
    saved = json.loads(next(tmp_path.glob("dark_number_strata_*.json")).read_text(encoding="utf-8"))
    fund = {s["category"]: s for s in saved["strata"]}["Fund A"]
    matrix = fund["matrix"]
    assert matrix["columns"][:2] == ["", "Model type"] and len(matrix["columns"]) == 4
    assert len(matrix["rows"]) == 8                       # 4 estimates x 2 actual classes
    rows_a = (runner.dh.dataset["fund"] == "Fund A").sum()
    first = [row for row in matrix["rows"][:2]]          # the test part: about 20 % of the fund
    assert 0 < sum(sum(r[2:]) for r in first) < rows_a
    assert {s["category"]: s for s in saved["strata"]}["Fund C"].get("matrix") is None


def test_the_tables_read_back_like_the_csv(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch)
    found = strata.read(tmp_path)
    fund = {s["category"]: s for s in found["strata"]}["Fund A"]
    table = fund["calculations"]
    assert table["columns"][0] == "Model type" and "dark_number" in table["columns"]
    at = table["columns"].index("alphas")
    alphas = [row[at] for row in table["rows"]]
    assert not any(isinstance(value, list) for value in alphas)        # written as in the CSV
    assert any(isinstance(value, str) and value.startswith("[") for value in alphas)
    assert fund["matrix"]["rows"]


def test_the_fold_shows_both_in_swedish(tmp_path, monkeypatch):
    from jinja2 import Environment, FileSystemLoader
    from JBGWebUI import WEB, _count_text, _number_text, translator
    from JBGWebUIResults import (DARK_COLUMNS, DARK_ESTIMATES, DARK_REASONS, STRATUM_REASONS,
                                 dark_matrices, estimate_first, headings, readable_dark_table)
    _run(tmp_path, monkeypatch)
    found = strata.read(tmp_path)
    translate = translator("sv")
    for s in found["strata"]:
        s["weight_text"], s["model_text"] = "50 %", ""
        if s.get("calculations"):
            s["calculations"] = readable_dark_table(s["calculations"], translate, "sv")
            s["calculations"]["headings"] = headings(s["calculations"]["columns"], translate, DARK_COLUMNS)
        s["matrices"] = dark_matrices(estimate_first(readable_dark_table(s["matrix"], translate, "sv"))) \
            if s.get("matrix") else []
    env = Environment(loader=FileSystemLoader(str(WEB / "templates")), autoescape=True)
    env.filters["num"], env.filters["count"] = _number_text, _count_text
    page = env.get_template("_dark_strata.html").render(
        _=translate, dark_strata=found, dark_estimates=DARK_ESTIMATES, dark_reasons=DARK_REASONS,
        stratum_reasons=STRATUM_REASONS, language="sv", dark_view="share")
    assert page.count("<h5>Beräkningar</h5>") == 2 and page.count("<h5>Förväxlingsmatriser</h5>") == 2
    assert page.count('<div class="dark-matrix">') == 8   # two categories x four estimates
    older = dict(found, strata=[dict(found["strata"][0], matrices=[])])
    page = env.get_template("_dark_strata.html").render(
        _=translate, dark_strata=older, dark_estimates=DARK_ESTIMATES, dark_reasons=DARK_REASONS,
        stratum_reasons=STRATUM_REASONS, language="sv", dark_view="share")
    assert "sparades utan sina förväxlingsmatriser" in page


def test_a_file_from_303x_still_reads(tmp_path):
    document = {"column": "fund", "strata": [
        {"category": "a", "rows": 10, "weight": 1.0, "status": "ok", "table": []}]}
    (tmp_path / "dark_number_strata_x.json").write_text(json.dumps(document), encoding="utf-8")
    found = strata.read(tmp_path)
    assert found["strata"][0]["matrix"] is None and found["strata"][0]["calculations"] is None
