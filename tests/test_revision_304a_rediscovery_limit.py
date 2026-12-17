"""304a (agreed 2026-12-17): the 5 % rediscovery edge softened. The flip test
keeps the upper limit of a one-sided 90 % interval of the folds' mean in-sample
rediscovery (mean + t * sd / sqrt(n)) as `corr_rediscovery_high`. A category is
left out of the weighted Dark Number only when that limit is below 5 % too
(clearly below); runs before 304a keep the plain comparison. Also: the share
slider moves in steps of 0.1."""
import math
from pathlib import Path

import pytest

import JBGDarkNumberStrata as strata
from JBGDarkNumberCorrectionFactor import upper_recovery

ROOT = Path(__file__).resolve().parent.parent


def test_the_limit_is_mean_plus_t_times_the_standard_error():
    from scipy.stats import t
    values = [0.03, 0.05, 0.04, 0.06, 0.02, 0.05, 0.04, 0.03]
    mean = sum(values) / len(values)
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
    expected = mean + t.ppf(0.90, len(values) - 1) * sd / math.sqrt(len(values))
    assert upper_recovery(values) == pytest.approx(expected)
    assert upper_recovery(values) > mean
    assert upper_recovery([0.04]) is None and upper_recovery([]) is None
    assert upper_recovery([0.04, None, float("nan"), 0.06]) == pytest.approx(
        0.05 + t.ppf(0.90, 1) * math.sqrt(0.0002) / math.sqrt(2))


def test_a_computed_table_has_the_limit(tmp_path):
    import test_revision_303w_dark_number_strata as base
    base.ROOT_TMP = tmp_path
    runner, models, _ = base._runner()
    runner.ph.get_dark_numbers_with_standard_estimator(
        X=runner.dh.X, Y=runner.dh.Y, models=models, model_names=["Cross-trained model", "Retrained model"],
        target_class="1", X_validation=runner.dh.X_validation, Y_validation=runner.dh.Y_validation,
        X_cv_training=runner.dh.X_train, Y_cv_training=runner.dh.Y_train, type="all")
    table = runner.ph.dark_numbers
    assert "corr_rediscovery_high" in table.columns
    for _, row in table.iterrows():
        if row["corr_source"] == "direct":
            assert row["corr_rediscovery_high"] >= 1 / row["corr_in_sample"] - 1e-12
        elif row["corr_source"] == "not applied (test part)":
            assert row["corr_rediscovery_high"] is None or math.isnan(row["corr_rediscovery_high"])
    from JBGDarkNumberRecord import estimates
    records = estimates(table)
    assert any(r.get("rediscovery_high") for r in records)


def _row(in_sample, high=None, model="Cross-trained model"):
    row = {"corr_source": "direct", "corr_in_sample": in_sample, "corr_model": model,
           "corr_quality": "reliable"}
    if high is not None:
        row["corr_rediscovery_high"] = high
    return row


def test_only_clearly_below_five_percent_leaves_out():
    assert strata.c_problem([_row(21.0, high=0.053)]) is None                 # 4.76 %, within
    reason, details = strata.c_problem([_row(48.9, high=0.025)])             # 2.04 %, clearly
    assert reason == "low_rediscovery"
    assert details["rediscovery"] == pytest.approx(1 / 48.9)
    assert details["rediscovery_high"] == pytest.approx(0.025)
    assert strata.c_problem([_row(21.0)])[0] == "low_rediscovery"             # before 304a


def test_the_24_fund_runs_borderline_funds():
    """Mean rediscoveries of 2026-12-16 with the estimated upper limits."""
    funds = {"14": (0.04757, 0.0537), "36": (0.04688, 0.0617),
             "67": (0.04605, 0.0574), "51": (0.02044, 0.0251)}
    left = {name for name, (mean, high) in funds.items()
            if strata.c_problem([_row(1 / mean, high=high)])}
    assert left == {"51"}


def test_the_warning_and_the_fold_say_so():
    source = (ROOT / "src" / "JBGHandler.py").read_text(encoding="utf-8")
    assert "so 5 % is within the uncertainty" in source and "clearly below 5 %" in source
    from jinja2 import Environment, FileSystemLoader
    from JBGWebUI import WEB, _count_text, _number_text, translator
    from JBGWebUIResults import DARK_COLUMNS, DARK_ESTIMATES, DARK_REASONS, STRATUM_REASONS
    assert DARK_COLUMNS["corr_rediscovery_high"] == "Rediscovery, upper (90 %)"
    stratum = {"category": "51", "rows": 62030, "status": "excluded", "reason": "low_rediscovery",
               "details": {"model": "Cross-trained model", "rediscovery": 0.0204, "rediscovery_high": 0.025},
               "summary": [], "weight_text": "0 %", "share_text": "16,6 %",
               "model_text": "Cross-trained model", "rediscovery_text": "2,0 %",
               "rediscovery_high_text": "2,5 %", "calculations": None, "matrices": []}
    found = {"column": "KassaNr", "value_method": "sum", "value_basis": "all", "strata": [stratum],
             "weighted": [], "with_result": 0, "left_out": 1}
    env = Environment(loader=FileSystemLoader(str(WEB / "templates")), autoescape=True)
    env.filters["num"], env.filters["count"] = _number_text, _count_text
    page = env.get_template("_dark_strata.html").render(
        _=translator("sv"), dark_strata=found, dark_estimates=DARK_ESTIMATES, dark_reasons=DARK_REASONS,
        stratum_reasons=STRATUM_REASONS, language="sv", dark_view="share")
    assert "klart under 5 % (dess övre 90 %-gräns är 2,5 %)" in page


def test_the_share_slider_moves_in_tenths():
    text = (ROOT / "src" / "web" / "templates" / "configuration.html").read_text(encoding="utf-8")
    assert 'step="0.1"' in text and "shown_text" in text
    from jinja2 import Environment
    env = Environment()
    shown = env.from_string("{{ ('%.1f' % (v | float)).rstrip('0').rstrip('.') }}")
    assert shown.render(v=72.9) == "72.9" and shown.render(v=100) == "100" and shown.render(v=45.0) == "45"
