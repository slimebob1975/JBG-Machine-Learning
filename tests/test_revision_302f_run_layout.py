"""302f (asked 2026-11-28): on the Training tab, the live pipeline fills the left
half and the processes and memory chart stands to its right (stacked on narrow
screens); without a live pipeline the chart keeps the whole width."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _pages(tmp_path):
    from JBGApplicationContracts import DataSourceKind, RunReference, RunStatus
    from JBGIdentity import AuthenticatedPrincipal, AuthenticationMode
    from test_revision_288a_project_runs import _client, _setup
    owner = AuthenticatedPrincipal(AuthenticationMode.LOCAL, "developer").principal_key
    with _client(tmp_path) as client:
        project, dataset, configuration = _setup(client)
        client.post(f"/ui/projects/{project}/open")
        store = client.app.state.jbg["store"]
        key = store.create(owner, DataSourceKind.CSV, {"spec_version": 1, "project_run": {
            "project_id": project, "kind": "training", "configuration_id": configuration,
            "configuration_version": 0, "dataset_id": dataset}}).key
        store.claim(RunReference(key), "w")
        running = client.get(f"/ui/run?run={key}").text
        store.finish(RunReference(key), "w", RunStatus.FAILED, error_type="X")
        failed = client.get(f"/ui/run?run={key}").text
    return running, failed


def test_the_pipeline_left_and_the_chart_right(tmp_path):
    pytest.importorskip("fastapi")
    running, failed = _pages(tmp_path)
    live = running.index('<div class="run-live two">')
    left = running.index('<div class="run-live-pipeline">', live)
    right = running.index('<div class="run-live-resources">', live)
    assert live < left < running.index("data-live-pipeline", left) < right
    assert right < running.index("data-resources=", right)
    assert '<div class="run-live">' in failed and "run-live-pipeline" not in failed
    assert "data-resources=" in failed


def test_the_style():
    css = (ROOT / "src" / "web" / "static" / "jbg.css").read_text(encoding="utf-8")
    assert ".run-live.two { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);" in css
    assert "@media (max-width: 900px) { .run-live.two { grid-template-columns: 1fr; } }" in css
