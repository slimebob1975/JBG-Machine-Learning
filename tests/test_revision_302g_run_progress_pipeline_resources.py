"""302g (asked 2026-12-01): exact spot-check combination progress, live-pipeline
state borders that match the legend, and separate labelled process/memory graphs."""
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_model_combination_updates_are_not_throttled(tmp_path):
    pytest.importorskip("sqlalchemy")
    from JBGApplicationContracts import DataSourceKind, RunStatus
    from JBGRunJobStore import RunJobStore
    from JBGRunOverview import project_run_overview
    from JBGRunWorker import StoreProgressLogger

    store = RunJobStore.sqlite(tmp_path / "jobs.sqlite")
    store.create_tables()
    run = store.create("owner", DataSourceKind.CSV, {"spec_version": 1})
    store.claim(run, "worker")
    logger = SimpleNamespace(
        start_inline_progress=lambda *a, **k: None,
        update_inline_progress=lambda *a, **k: None,
        end_inline_progress=lambda *a, **k: None,
    )
    proxy = StoreProgressLogger(logger, store, run, SimpleNamespace(lost=False))
    proxy.INNER_INTERVAL = 3600.0
    proxy._inner_checkpoint = lambda: None
    proxy.start_inline_progress("training_model", "Checking & Training models", 3, "")
    proxy.update_inline_progress("training_model", 1, "")
    assert project_run_overview(run.key, RunStatus.RUNNING, store.progress(run))["stage"]["inner"]["done"] == 1
    proxy.update_inline_progress("training_model", 2, "")
    assert project_run_overview(run.key, RunStatus.RUNNING, store.progress(run))["stage"]["inner"]["done"] == 2
    proxy.update_inline_progress("training_model", 3, "")
    assert project_run_overview(run.key, RunStatus.RUNNING, store.progress(run))["stage"]["inner"] == {
        "kind": "models", "done": 3, "total": 3}
    store.close()


def test_spot_check_counts_completed_candidates_not_zero_based_indices():
    source = (ROOT / "src" / "JBGHandler.py").read_text(encoding="utf-8")
    block = source[source.index("success = False", source.index("def spot_check_machine_learning_models")):
                   source.index("self.handler.logger.clear_last_printed_result_line",
                                source.index("def spot_check_machine_learning_models"))]
    assert "tries = 0" in block
    assert block.index("candidate_results, candidate_success") < block.index("tries += 1")
    assert block.index("tries += 1") < block.index("update_inline_progress")
    assert "progress_key, tries" in block


def test_live_pipeline_uses_dashes_for_unused_steps_not_for_cv_group():
    css = (ROOT / "src" / "web" / "static" / "jbg.css").read_text(encoding="utf-8")
    script = (ROOT / "src" / "web" / "static" / "jbg.js").read_text(encoding="utf-8")
    run_ui = (ROOT / "src" / "JBGWebUIRun.py").read_text(encoding="utf-8")
    assert ".live-pipeline .pipeline-cv { border-style: solid;" in css
    assert ".live-pipeline .step.unused { background: #fff; border-style: dashed;" in css
    assert ".live-pipeline .step.active { border-style: solid;" in css
    assert 'step.classList.contains("unused") ? ""' in script
    assert 'step["live"] = "" if step["state"] == UNUSED' in run_ui


def test_resource_graphs_are_split_and_have_y_axis_labels():
    script = (ROOT / "src" / "web" / "static" / "jbg.js").read_text(encoding="utf-8")
    start = script.index("function drawResources(box, samples)")
    end = script.index("function wireResources(box)", start)
    block = script[start:end]
    assert "function resourcePlot(" in block
    assert block.count("resourcePlot(function") == 2
    assert 'axis.setAttribute("transform", "rotate(-90' in block
    assert 'box.getAttribute("data-processes")' in block
    assert 'box.getAttribute("data-memory")' in block


def test_changelog_has_302g():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert any(line.startswith("## Revision 302g - Exact combination progress")
               for line in changelog.splitlines())
