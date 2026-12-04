"""303m (asked 2026-12-04): the final training's bar said "0 of 1" for an
ordinary fit, for a grid search without an estimate and for a grid search
restarted after a memory shortage, which hid a long parallel grid search. It
now shows the time so far and names which of the three runs. Also: the final
grid search starts no more workers than free memory holds, at what one
cross-validation worker of the chosen pipeline used (a run with 11 GB per
worker started 26 workers, ran out of memory and restarted with 13)."""
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("sqlalchemy")

from JBGRunOverview import ELAPSED_KINDS, FINAL_FIT_KINDS, INNER_KINDS, project_run_overview  # noqa: E402
from JBGApplicationContracts import RunStatus  # noqa: E402
from test_revision_297a_inner_progress import _client, _panel, _running  # noqa: E402
from test_revision_300s_final_fit_progress import _context, _inner, _proxy  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GiB = 1024 ** 3


# --- The worker's bar -------------------------------------------------------------------

def test_the_kinds_without_an_estimate_are_reviewed_kinds():
    assert ELAPSED_KINDS == {"fit_elapsed", "search_elapsed", "search_restarted"}
    assert ELAPSED_KINDS <= FINAL_FIT_KINDS <= INNER_KINDS
    assert "final_fit" in INNER_KINDS          # still recorded by workers before 303m


@pytest.mark.parametrize("options, kind", [
    ({}, "fit_elapsed"),
    ({"search": True}, "search_elapsed"),
    ({"search": True, "restarted": True}, "search_restarted"),
])
def test_without_an_estimate_the_bar_names_what_runs(tmp_path, options, kind):
    proxy, store, run = _proxy(tmp_path)
    proxy.begin_final_fit(None, **options)
    assert _inner(store, run) == [f"jbg_inner:{kind}:0:1"]
    proxy.end_final_fit()
    assert _inner(store, run) == [f"jbg_inner:{kind}:1:1"]
    assert proxy._final_fit_timer is None


def test_a_restart_ignores_an_estimate(tmp_path):
    proxy, store, run = _proxy(tmp_path)
    proxy.begin_final_fit(240, search=True, restarted=True)
    assert _inner(store, run) == ["jbg_inner:search_restarted:0:1"]
    proxy.end_final_fit()


def test_the_time_so_far_moves(tmp_path, monkeypatch):
    import JBGRunWorker
    clock = {"now": 1000.0}
    monkeypatch.setattr(JBGRunWorker.time, "monotonic", lambda: clock["now"])
    proxy, store, run = _proxy(tmp_path)
    proxy.FINAL_FIT_INTERVAL = 0.01
    proxy.begin_final_fit(None, search=True)
    clock["now"] += 725
    for _ in range(500):
        if _inner(store, run)[-1] == "jbg_inner:search_elapsed:725:725":
            break
        time.sleep(0.01)
    assert _inner(store, run)[-1] == "jbg_inner:search_elapsed:725:725"
    proxy.end_final_fit()
    assert _inner(store, run) == ["jbg_inner:search_elapsed:725:725"]


def test_the_final_fit_says_whether_a_grid_search_follows():
    from JBGFinalFitService import fit_selected_model
    logger = Mock(reports_final_fit=True)
    context, model, dh = _context({"C": [1, 2]}, logger)
    fit_selected_model(context, model, dh, 3, "out.csv")
    logger.begin_final_fit.assert_called_once_with(None, search=True)


def test_an_unestimated_grid_search_says_so():
    from test_final_search import data, handler, pipe
    mh, (X, y) = handler(), data()
    mh.handler.logger.reports_final_fit = True
    mh._report_grid_search_estimate = Mock(return_value=None)
    mh.model_parameter_grid_search(pipe(n_estimators=5), {"ETC__max_depth": [None, 3]}, 3, X, y)
    mh.handler.logger.begin_final_fit.assert_called_once_with(None, search=True)


# --- The panel --------------------------------------------------------------------------

@pytest.mark.parametrize("kind, label", [
    ("fit_elapsed", "Slutträning av vald pipeline"),
    ("search_elapsed", "Parametersökning för vald pipeline, okänd tid"),
    ("search_restarted", "Parametersökning för vald pipeline, omstartad med färre processer (minne)"),
])
def test_the_panel_shows_the_time_so_far_without_a_bar(tmp_path, kind, label):
    with _client(tmp_path) as client:
        store, run = _running(client)
        store.record_inner_progress(run, kind, 725, 725)
        page = client.get(f"/ui/run?run={run.key}").text
        store.record_inner_progress(run, kind, 0, 1)
        early = client.get(f"/ui/run?run={run.key}").text
        store.record_inner_progress(run, "grid_search", 30, 240)
        timed = client.get(f"/ui/run?run={run.key}").text
    panel = _panel(page)
    assert f"<span data-inner-label>{label}</span>" in panel
    assert "<span data-inner-count>12 min hittills</span>" in panel
    assert "data-inner-meter hidden>" in panel
    assert 'data-inner-so-far="hittills"' in panel
    assert "<span data-inner-count>under 1 min hittills</span>" in _panel(early)
    # The estimated grid search keeps its bar.
    assert "<span data-inner-count>under 1 min av cirka 4 min</span>" in _panel(timed)
    assert "data-inner-meter hidden>" not in _panel(timed)


def test_the_swedish_texts_exist():
    po = (ROOT / "src" / "web" / "i18n" / "sv.po").read_text(encoding="utf-8")
    for msgid in ("Parameter search for the chosen pipeline, time unknown",
                  "Parameter search for the chosen pipeline, restarted with fewer workers (memory)",
                  "so far"):
        assert f'msgid "{msgid}"' in po


def test_the_overview_carries_the_kinds():
    class Event:
        def __init__(self, message):
            self.message, self.percent = message, None
    events = [Event("jbg_stage:train_model"), Event("jbg_inner:search_restarted:725:725")]
    stage = project_run_overview("r", RunStatus.RUNNING, events)["stage"]
    assert stage["inner"] == {"kind": "search_restarted", "done": 725, "total": 725}


def test_the_script_shows_the_time_so_far_and_hides_the_bar():
    script = (ROOT / "src" / "web" / "static" / "jbg.js").read_text(encoding="utf-8")
    assert 'JSON.parse(box.getAttribute("data-inner-elapsed") || "[]").indexOf(inner.kind) >= 0' \
        in script
    assert 'box.querySelector("[data-inner-meter]").hidden = elapsed;' in script
    assert '(box.getAttribute("data-inner-so-far") || "")' in script


def test_the_guides_describe_the_time_so_far():
    assert '"12 min so far"' in (ROOT / "docs" / "user_guide.en.md").read_text(encoding="utf-8")
    assert "”12 min hittills”" in (ROOT / "docs" / "user_guide.sv.md").read_text(encoding="utf-8")


# --- Workers sized by measured memory ---------------------------------------------------

def test_workers_fit_in_free_memory():
    from JBGResourceMonitor157 import memory_sized_workers
    # The run of 2026-12-04: about 11 GB per worker. 100 GiB free, 80 % usable: 7.
    workers, note = memory_sized_workers(26, 11 * GiB, available=100 * GiB)
    assert workers == 7
    assert "reducing workers 26 -> 7" in note and "11264 MiB" in note


@pytest.mark.parametrize("requested, per_worker, available, expected", [
    (8, 1 * GiB, 100 * GiB, 8),         # room enough: unchanged
    (8, None, 1 * GiB, 8),              # nothing measured: unchanged
    (8, 0, 1 * GiB, 8),
    (1, 50 * GiB, 1 * GiB, 1),          # one worker stays one
    (8, 50 * GiB, 1 * GiB, 1),          # never below one
    (8, 1 * GiB, -1, 8),                # metrics unknown: unchanged
])
def test_the_sizing_edges(requested, per_worker, available, expected):
    from JBGResourceMonitor157 import memory_sized_workers
    workers, note = memory_sized_workers(requested, per_worker, available=available)
    assert workers == expected and (note is None) == (workers == requested)


def test_a_metrics_failure_leaves_the_request(monkeypatch):
    import JBGResourceMonitor157 as monitor
    monkeypatch.setattr(monitor, "memory_capacity", Mock(side_effect=OSError("no metrics")))
    assert monitor.memory_sized_workers(8, GiB) == (8, None)


def test_the_peak_is_the_largest_child(monkeypatch):
    import JBGResourceMonitor157 as monitor
    import JBGRunResources
    children = [SimpleNamespace(name="a"), SimpleNamespace(name="b")]
    sizes = {"a": 3 * GiB, "b": 5 * GiB}
    monkeypatch.setattr(monitor.psutil.Process, "children", lambda self, recursive=False: children)
    monkeypatch.setattr(JBGRunResources, "process_memory", lambda process: sizes[process.name])
    with monitor.worker_memory_peak(interval=0.01) as peak:
        time.sleep(0.1)
        sizes["a"] = 2 * GiB
        time.sleep(0.05)
    assert peak["bytes"] == 5 * GiB


def test_without_children_nothing_is_measured(monkeypatch):
    # A serial cross-validation starts no workers: the grid search is not sized.
    import JBGResourceMonitor157 as monitor
    monkeypatch.setattr(monitor.psutil.Process, "children", lambda self, recursive=False: [])
    with monitor.worker_memory_peak(interval=0.01) as peak:
        time.sleep(0.05)
    assert peak["bytes"] is None


def test_the_grid_search_uses_the_chosen_pipelines_measurement(monkeypatch):
    import JBGHandler
    from test_final_search import data, handler, pipe
    mh, (X, y) = handler(), data()
    mh._selected_cv_worker_bytes = 11 * GiB
    seen = {}

    def sized(requested, per_worker, **kwargs):
        seen["args"] = (requested, per_worker)
        return 1, "GridSearchCV memory sizing: test"
    monkeypatch.setattr(JBGHandler, "memory_sized_workers", sized)
    monkeypatch.setattr(JBGHandler, "safe_grid_workers", lambda requested, **kw: (requested, None))
    mh.model_parameter_grid_search(pipe(n_estimators=5), {"ETC__max_depth": [None, 3]}, 3, X, y)
    assert seen["args"][1] == 11 * GiB
    assert mh._last_execution_n_jobs == 1
    mh.handler.logger.print_warning.assert_any_call("GridSearchCV memory sizing: test")


def test_the_spot_check_keeps_the_winners_measurement():
    source = (ROOT / "src" / "JBGHandler.py").read_text(encoding="utf-8")
    assert "with worker_memory_peak() as worker_peak:" in source
    assert "self._last_cv_worker_bytes = (pipeline, worker_peak[\"bytes\"])" in source
    assert "self._selected_cv_worker_bytes = state.best_cv_worker_bytes" in source
