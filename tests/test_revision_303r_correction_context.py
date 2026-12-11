"""303r (asked 2026-12-07): the correction factor's bar said "folds done 0 of
16", counted to 16 and started over, which read as repetitions. The 16 is
folds x repetitions of one estimate, all in parallel; the bar restarts for each
model and target class. The panel now says which estimate it is:
"Correction factor, class Ja, Final model (estimate 2 of 6): folds done 5 of 16
(4 folds x 4 repetitions)". The target class name is stored in the run's
progress (agreed 2026-12-07), the one exception to "never engine text"."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("sqlalchemy")

from JBGRunOverview import CLASS_NAME_LIMIT, inner_context, project_run_overview  # noqa: E402
from JBGApplicationContracts import RunStatus  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GOOD = {"class": "Ja", "model": "retrained", "estimate": 2, "estimates": 6, "folds": 4,
        "repeats": 4}


# --- The reviewed fields ------------------------------------------------------------------

def test_a_good_context():
    assert inner_context("correction_folds", GOOD) == GOOD


@pytest.mark.parametrize("change", [
    {"model": "Retrained model"}, {"model": None}, {"estimate": 7}, {"estimate": 0},
    {"folds": True}, {"repeats": "4"}, {"class": 3}, {"estimates": 10 ** 6}])
def test_a_bad_context(change):
    assert inner_context("correction_folds", dict(GOOD, **change)) is None


def test_only_the_correction_factor_has_a_context():
    assert inner_context("models", GOOD) is None


def test_the_class_name_is_cleaned_and_cut():
    cleaned = inner_context("correction_folds", dict(GOOD, **{"class": " Ja\nNej\x00 " + "x" * 80}))
    assert cleaned["class"] == ("JaNej " + "x" * 80)[:CLASS_NAME_LIMIT]
    assert len(cleaned["class"]) == CLASS_NAME_LIMIT


def test_unknown_fields_are_dropped():
    assert inner_context("correction_folds", dict(GOOD, secret="x")) == GOOD


# --- The store and the overview -----------------------------------------------------------

class Event:
    def __init__(self, message):
        self.message, self.percent = message, None


def _stage(events):
    return project_run_overview("r", RunStatus.RUNNING, [Event(m) for m in events])["stage"]


def test_the_overview_attaches_the_context_to_its_kind():
    context = "jbg_inner_context:" + json.dumps({"kind": "correction_folds", **GOOD})
    stage = _stage(["jbg_stage:dark_numbers", context, "jbg_inner:correction_folds:5:16"])
    assert stage["inner"] == {"kind": "correction_folds", "done": 5, "total": 16, "context": GOOD}


def test_no_context_for_another_kind_or_an_earlier_stage():
    context = "jbg_inner_context:" + json.dumps({"kind": "correction_folds", **GOOD})
    assert "context" not in _stage(["jbg_stage:dark_numbers", context,
                                    "jbg_inner:shadow_fits:1:3"])["inner"]
    assert "context" not in _stage([context, "jbg_stage:dark_numbers",
                                    "jbg_inner:correction_folds:1:16"])["inner"]
    assert "context" not in _stage(["jbg_stage:dark_numbers", "jbg_inner_context:{broken",
                                    "jbg_inner:correction_folds:1:16"])["inner"]


def test_the_store_keeps_one_context(tmp_path):
    from test_revision_300s_final_fit_progress import _proxy
    proxy, store, run = _proxy(tmp_path)
    proxy.set_inner_context("correction_folds", dict(GOOD, estimate=1))
    proxy.set_inner_context("correction_folds", GOOD)
    store.record_inner_progress(run, "correction_folds", 5, 16)
    messages = [e.message for e in store.progress(run)]
    contexts = [m for m in messages if m.startswith("jbg_inner_context:")]
    assert len(contexts) == 1 and json.loads(contexts[0][len("jbg_inner_context:"):]) == {
        "kind": "correction_folds", **GOOD}


def test_a_bad_context_is_not_stored_and_does_not_stop_the_run(tmp_path, capsys):
    from test_revision_300s_final_fit_progress import _proxy
    proxy, store, run = _proxy(tmp_path)
    proxy.set_inner_context("correction_folds", dict(GOOD, model="Retrained model"))
    assert not [e for e in store.progress(run) if e.message.startswith("jbg_inner_context:")]
    assert "inner progress context not recorded: ValueError" in capsys.readouterr().err


def test_the_context_survives_pruning():
    source = (ROOT / "src" / "JBGRunJobStore.py").read_text(encoding="utf-8")
    assert "events.c.message.startswith(CONTEXT_MARKER, autoescape=True)):" in source


# --- The engine ---------------------------------------------------------------------------

def _engine(total, repeats=4, reports=True):
    from JBGHandler import PredictionsHandler
    logger = Mock(reports_inner_context=reports)
    engine = SimpleNamespace(
        handler=SimpleNamespace(logger=logger,
                                config=SimpleNamespace(mode=SimpleNamespace(
                                    dark_number_flip_repeats=repeats))),
        CORRECTION_MODEL_CODES=PredictionsHandler.CORRECTION_MODEL_CODES,
        _dark_number_estimates={"done": 0, "total": total})
    return engine, logger, PredictionsHandler._report_correction_context


def test_each_estimate_reports_its_context():
    engine, logger, report = _engine(total=4)
    for model in ("Cross-trained model", "Retrained model"):
        for label in ("Ja", "Nej"):
            report(engine, label, model)
    calls = [call.args for call in logger.set_inner_context.call_args_list]
    assert [c[1]["estimate"] for c in calls] == [1, 2, 3, 4]
    assert [c[1]["model"] for c in calls] == ["cross_trained"] * 2 + ["retrained"] * 2
    assert calls[3] == ("correction_folds", {"class": "Nej", "model": "retrained", "estimate": 4,
                                             "estimates": 4, "folds": 4, "repeats": 4})
    assert all(inner_context(*call) is not None for call in calls)


def test_other_loggers_and_callers_are_left_alone():
    engine, logger, report = _engine(total=2, reports=False)
    report(engine, "Ja", "Retrained model")
    logger.set_inner_context.assert_not_called()
    engine, logger, report = _engine(total=2)
    del engine._dark_number_estimates                 # a caller without the run's plan
    report(engine, "Ja", "Cross")
    logger.set_inner_context.assert_not_called()


def test_an_unknown_model_is_other():
    engine, logger, report = _engine(total=1)
    report(engine, "Ja", "Cross")
    assert logger.set_inner_context.call_args.args[1]["model"] == "other"


def test_the_plan_is_made_before_the_estimates():
    source = (ROOT / "src" / "JBGHandler.py").read_text(encoding="utf-8")
    plan = source.index('self._dark_number_estimates = {')
    first = source.index("corrs, sources, corr_models = self._calculate_dark_number_corrections(")
    assert plan < first
    assert "self._report_correction_context(label, model_name)               # 303r" in source


# --- The panel ----------------------------------------------------------------------------

def test_the_panel_names_the_estimate(tmp_path):
    from test_revision_297a_inner_progress import _client, _panel, _running
    with _client(tmp_path) as client:
        store, run = _running(client)
        store.record_inner_context(run, "correction_folds", GOOD)
        store.record_inner_progress(run, "correction_folds", 5, 16)
        page = _panel(client.get(f"/ui/run?run={run.key}").text)
        store.record_inner_progress(run, "shadow_fits", 1, 3)
        other = _panel(client.get(f"/ui/run?run={run.key}").text)
    assert ("<span data-inner-label>Korrektionsfaktor, klass Ja, Slutlig modell "
            "(skattning 2 av 6)</span>") in page
    assert ("<span data-inner-count>klara delar 5 av 16 (4 delar × 4 upprepningar)</span>"
            in page)
    assert "<span data-inner-label>Anpassningar för mörkertal</span>" in other


def test_without_a_context_the_old_text(tmp_path):
    from test_revision_297a_inner_progress import _client, _panel, _running
    with _client(tmp_path) as client:
        store, run = _running(client)
        store.record_inner_progress(run, "correction_folds", 5, 16)
        page = _panel(client.get(f"/ui/run?run={run.key}").text)
    assert "<span data-inner-label>Korrektionsfaktor: klara delar</span>" in page
    assert "<span data-inner-count>5 av 16</span>" in page


def test_a_class_name_is_escaped(tmp_path):
    from test_revision_297a_inner_progress import _client, _panel, _running
    with _client(tmp_path) as client:
        store, run = _running(client)
        store.record_inner_context(run, "correction_folds", dict(GOOD, **{"class": "<b>x</b>"}))
        store.record_inner_progress(run, "correction_folds", 5, 16)
        page = _panel(client.get(f"/ui/run?run={run.key}").text)
    assert "<b>x</b>" not in page and "&lt;b&gt;x&lt;/b&gt;" in page


def test_the_script_fills_the_texts():
    script = (ROOT / "src" / "web" / "static" / "jbg.js").read_text(encoding="utf-8")
    assert 'box.getAttribute("data-inner-context-label")' in script
    assert "{cls: ctx[\"class\"], model: models[ctx.model] || \"\", n: ctx.estimate, total: ctx.estimates}" \
        in script
    assert "{done: inner.done, total: inner.total, folds: ctx.folds, repeats: ctx.repeats}" in script


def test_the_texts_are_swedish():
    import JBGWebUI
    catalog = JBGWebUI.translator("sv")
    for text in ("Correction factor, class {cls}, {model} (estimate {n} of {total})",
                 "folds done {done} of {total} ({folds} folds × {repeats} repetitions)", "model"):
        assert catalog(text) != text, text
