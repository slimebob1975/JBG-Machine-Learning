"""303x (agreed 2026-12-14): a category is left out of the weighted Dark
Number average altogether, with weight 0 % and the reason in its fold, when it
has too few known positives for the correction folds (computed from the flip
rate, the 4 folds and the 5 % rediscovery level, checked before any model is
trained), or when a model's c was not estimated directly or rests on a
rediscovery below 5 % (its numbers are still shown)."""
import json
from pathlib import Path

import pytest

import JBGDarkNumberStrata as strata
import test_revision_303w_dark_number_strata as base

ROOT = Path(__file__).resolve().parent.parent


# --- The rules ----------------------------------------------------------------------------------

def test_the_minimum_follows_from_the_flip_design():
    assert strata.min_positives(0.2, 4) == 134        # ceil(20 * 4 / (0.2 * 3))
    assert strata.min_positives(0.1, 4) == 267
    assert strata.min_positives(0.2, 2) == 200        # half the positives seen per fold
    assert strata.min_positives(0.2, 4, rediscovery=0.1) == 67
    assert strata.min_positives(0.9, 4) == 80         # then the unseen positives bind: 20 x 4


def test_the_rediscovery_level_is_the_logs_warning_level():
    from JBGHandler import DARK_NUMBER_LOW_RECOVERY_WARNING_THRESHOLD
    assert strata.REDISCOVERY_MIN == DARK_NUMBER_LOW_RECOVERY_WARNING_THRESHOLD


def _row(source="direct", in_sample=4.0, model="Cross-trained model", quality="reliable"):
    return {"corr_source": source, "corr_in_sample": in_sample, "corr_model": model,
            "corr_quality": quality}


def test_the_c_rule():
    test_part = _row(source="not applied (test part)", in_sample=None, quality="not applied")
    assert strata.c_problem([test_part, _row(), _row(model="Retrained model")]) is None
    assert strata.c_problem([_row(quality="uncertain", in_sample=19.9)]) is None   # 5.03 %
    reason, details = strata.c_problem([_row(), _row(in_sample=28.0, model="Retrained model")])
    assert reason == "low_rediscovery" and details["model"] == "Retrained model"
    assert details["rediscovery"] == pytest.approx(1 / 28)
    assert strata.c_problem([_row(source="fallback/unestimable (1.3: direct)")])[0] == "c_not_estimable"
    assert strata.c_problem([_row(quality="not_estimable")])[0] == "c_not_estimable"


def test_the_test_runs_funds_fall_as_agreed():
    """The five funds of the run on 2026-12-13 (in-sample c of both models)."""
    funds = {"26": (28.0, 32.0), "27": (4.72, 3.97), "44": (5.0, 4.0),
             "62": (6.93, 5.61), "65": (26.67, 9.45)}
    left = {name for name, (cross, final) in funds.items()
            if strata.c_problem([_row(in_sample=cross), _row(in_sample=final, model="Retrained model")])}
    assert left == {"26", "65"}


# --- In a run -----------------------------------------------------------------------------------

def _run(tmp_path, monkeypatch=None):
    from JBGTaskRunner import TaskRunner
    base.ROOT_TMP = tmp_path
    runner, models, messages = base._runner()
    fits = []
    original = runner.ph.fit_temporary_copy
    runner.ph.fit_temporary_copy = lambda *args: fits.append(1) or original(*args)
    runner.ph.get_dark_numbers_with_standard_estimator(
        X=runner.dh.X, Y=runner.dh.Y, models=models, model_names=["Cross-trained model", "Retrained model"],
        target_class="1", X_validation=runner.dh.X_validation, Y_validation=runner.dh.Y_validation,
        X_cv_training=runner.dh.X_train, Y_cv_training=runner.dh.Y_train, type="all")
    TaskRunner._add_dark_number_strata(runner, models[0], models[1], "all")
    return strata.read(tmp_path), messages, fits


def test_too_few_positives_are_left_out_before_training(tmp_path):
    found, messages, fits = _run(tmp_path)
    by_name = {s["category"]: s for s in found["strata"]}
    for name in ("Fund A", "Fund B"):          # about 25 training positives each
        stratum = by_name[name]
        assert stratum["status"] == "excluded" and stratum["reason"] == "few_positives"
        assert stratum["details"]["needed"] == 134 and 0 < stratum["details"]["positives"] < 134
        assert stratum["weight"] == 0 and stratum["effective_weight"] == 0
    assert fits == []                           # no temporary models were trained
    assert found["with_result"] == 0 and found["left_out"] == 3
    assert found["weighted"] == []
    assert "0 of 3 categories are in the weighted average, 3 left out" in messages[-1]


def test_an_unstable_c_leaves_the_category_out_but_keeps_its_numbers(tmp_path, monkeypatch):
    monkeypatch.setattr(strata, "min_positives", lambda *args, **kwargs: 1)
    monkeypatch.setattr(strata, "REDISCOVERY_MIN", 0.999)     # every c is now "unstable"
    found, _, _ = _run(tmp_path)
    by_name = {s["category"]: s for s in found["strata"]}
    stratum = by_name["Fund A"]
    assert stratum["status"] == "excluded" and stratum["reason"] == "low_rediscovery"
    assert stratum["summary"] and stratum["weight"] == 0
    assert found["weighted"] and all(p["value"] is None for p in found["weighted"][0]["points"])
    saved = json.loads(next(tmp_path.glob("dark_number_strata_*.json")).read_text(encoding="utf-8"))
    assert {s["category"]: s["weight"] for s in saved["strata"]}["Fund A"] == 0


def test_the_weights_shown_are_those_in_the_average():
    document = {"column": "fund", "strata": [
        {"category": "a", "rows": 300, "weight": 0.3, "status": "ok", "table": []},
        {"category": "b", "rows": 100, "weight": 0.1, "status": "ok", "table": []},
        {"category": "c", "rows": 600, "weight": 0.6, "status": "excluded",
         "reason": "few_positives", "table": None}]}
    import tempfile
    folder = Path(tempfile.mkdtemp())
    (folder / "dark_number_strata_x.json").write_text(json.dumps(document), encoding="utf-8")
    found = strata.read(folder)
    weights = {s["category"]: s["effective_weight"] for s in found["strata"]}
    assert weights == {"a": pytest.approx(0.75), "b": pytest.approx(0.25), "c": 0.0}


# --- The fold -----------------------------------------------------------------------------------

def test_the_fold_says_why_in_swedish(tmp_path, monkeypatch):
    from jinja2 import Environment, FileSystemLoader
    from JBGWebUI import WEB, _count_text, _number_text, translator
    from JBGWebUIResults import DARK_ESTIMATES, DARK_REASONS, STRATUM_REASONS
    found, _, _ = _run(tmp_path)
    for s in found["strata"]:
        s["weight_text"], s["model_text"] = "0 %", ""
    env = Environment(loader=FileSystemLoader(str(WEB / "templates")), autoescape=True)
    env.filters["num"], env.filters["count"] = _number_text, _count_text
    page = env.get_template("_dark_strata.html").render(
        _=translator("sv"), dark_strata=found, dark_estimates=DARK_ESTIMATES,
        dark_reasons=DARK_REASONS, stratum_reasons=STRATUM_REASONS, language="sv", dark_view="share")
    assert "vikt i medelvärdet 0 %" in page and "utelämnad: För få kända positiva" in page
    assert "men minst 134 behövs" in page
    assert "0 av 3 kategorier ingår i det viktade medelvärdet." in page
    page = env.get_template("_dark_strata.html").render(
        _=translator("sv"), dark_strata=dict(found, strata=[dict(found["strata"][0], reason="low_rediscovery",
                                                                details={"model": "Retrained model"},
                                                                model_text="Final model",
                                                                rediscovery_text="3,1 %")]),
        dark_estimates=DARK_ESTIMATES, dark_reasons=DARK_REASONS, stratum_reasons=STRATUM_REASONS,
        language="sv", dark_view="share")
    assert "korrektionsfaktorn c för slutlig modell vilar på en återupptäckt på 3,1 %" in page
