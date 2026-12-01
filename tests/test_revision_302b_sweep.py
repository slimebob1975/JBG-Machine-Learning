"""302b (asked 2026-11-27), one sweep:
- the Dark Number value column may be a column the model does not use (an
  ignored column) when "Pass on metadata" is on; it is read for the value alone
  and matched to the rows by their ID;
- the live pipeline picture on the Training tab, following the run's stage;
- version 0.20.3."""
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_numbers_as_written():
    from JBGDarkNumberValue import numbers_from
    found = numbers_from(pd.Series(["1 234,50", "12.5", 7, None, "abc", "3\u00a0000"]))
    assert found.iloc[0] == 1234.5 and found.iloc[1] == 12.5 and found.iloc[2] == 7.0
    assert pd.isna(found.iloc[3]) and pd.isna(found.iloc[4]) and found.iloc[5] == 3000.0


def _runner(use_metas, read=None):
    from test_revision_301z_dark_number_value import _computed
    ph, y, amount = _computed()
    keys = pd.Series([f"id{i}" for i in y.index], index=y.index)
    warnings = []

    class Layer:
        def read_columns(self, names):
            assert names == ["rid", "belopp"]
            return read(keys, amount) if read else []

    dh = SimpleNamespace(dataset=pd.DataFrame({"f": range(len(y))}, index=y.index), Y=y, keys=keys,
                         split_keys_from_dataset=lambda frame, column: (frame, frame[column]))
    runner = SimpleNamespace(
        config=SimpleNamespace(mode=SimpleNamespace(
            dark_number_value_column="belopp", dark_number_value_method="sum",
            dark_number_value_selection="uniform", dark_number_value_sample_rows=None,
            dark_number_value_iterations=100, random_state=42, use_metas=use_metas),
            get_id_column_name=lambda: "rid"),
        ph=ph, dh=dh, datalayer=Layer(),
        logger=SimpleNamespace(print_warning=warnings.append, print_info=lambda *a: None))
    return runner, ph, y, amount, warnings


def test_a_metadata_column_is_read_by_id():
    from JBGTaskRunner import TaskRunner
    # The source gives the rows in another order, with Swedish-written numbers.
    read = lambda keys, amount: [(keys[i], f"{amount[i]:.2f}".replace(".", ","))
                                 for i in reversed(list(keys.index))]
    runner, ph, y, amount, warnings = _runner(True, read)
    TaskRunner._add_dark_number_values(runner)
    assert not warnings and "value" in ph.dark_numbers.columns
    names = ph.dark_numbers["Model type"].replace("", np.nan).ffill()
    row = ph.dark_numbers[names == "D_retrained_full - Retrained"].iloc[0]
    assert row["value"] == pytest.approx(row["dark_number"] * amount[y != 1].round(2).sum())


def test_without_pass_on_metadata_it_says_so():
    from JBGTaskRunner import TaskRunner
    runner, ph, *_ , warnings = _runner(False)
    TaskRunner._add_dark_number_values(runner)
    assert "value" not in ph.dark_numbers.columns
    assert "turn on Pass on metadata" in warnings[-1]


def test_both_sources_can_read_columns():
    from Storage.CSVDataLayer import CSVDataLayer
    from Storage.CSVTrainingAdapter import CSVTrainingAdapter
    import SQLDataLayer
    assert hasattr(CSVTrainingAdapter, "read_columns") and hasattr(CSVDataLayer, "read_columns")
    assert hasattr(SQLDataLayer.DataLayer, "read_columns")


def test_the_dropdown_offers_metadata_with_the_setting(tmp_path):
    pytest.importorskip("fastapi")
    from test_revision_288a_project_runs import _client, _setup
    with _client(tmp_path) as client:
        project, dataset, configuration = _setup(client)
        saved = client.put(f"/api/projects/{project}/datasets/{dataset}/roles",
                           json={"columns": {"row_id": "id", "f1": "numeric", "f2": "ignored",
                                             "target": "class"}})
        client.post(f"/ui/projects/{project}/open")
        page = client.get(f"/ui/configuration?configuration={configuration}").text
    assert saved.status_code == 200
    select = page[page.index('name="f:mode.dark_number_value_column"'):]
    select = select[:select.index("</select>")]
    assert '<option value="f1"' in select
    assert re.search(r'<option value="f2" data-meta\s*(disabled)?\s*>f2 \(metadata\)', select)
    script = (ROOT / "src" / "web" / "static" / "jbg.js").read_text(encoding="utf-8")
    assert "function wireValueMeta(select)" in script


def test_the_live_states():
    from JBGWebUIPipeline import STAGE_ORDER, STAGE_STEPS, live_states, split_steps
    states = live_states("train_model")
    assert states["dataset"] == "done" and states["splitting"] == "done"
    assert states["algorithms"] == "active" and states["scaling"] == "active"
    assert "dark_numbers" not in states                                  # still to come
    later = live_states("display_mispredicted")
    assert later["algorithms"] == "done" and later["dark_numbers"] == "active"
    assert live_states("unknown") == {}
    assert set(k for v in STAGE_STEPS.values() for k in v) <= {
        "dataset", "text_processing", "feature_selection", "splitting", "scaling", "oversampling",
        "undersampling", "reduction", "algorithms", "decision", "evaluation", "dark_numbers",
        "predictions"}
    assert all(stage in STAGE_ORDER for stage in STAGE_STEPS)
    parts = split_steps([{"key": "dataset"}, {"key": "scaling"}, {"key": "algorithms"},
                         {"key": "decision"}])
    assert [len(parts[k]) for k in ("before", "cv", "after")] == [1, 2, 1]


def test_the_training_tab_shows_the_live_picture(tmp_path):
    pytest.importorskip("fastapi")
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
        store.record_progress(RunReference(key), "jbg_stage:train_model", 0.4)
        running = client.get(f"/ui/run?run={key}").text
        store.finish(RunReference(key), "w", RunStatus.SUCCEEDED, result={"schema_version": 1})
        finished = client.get(f"/ui/run?run={key}").text
    picture = running[running.index("data-live-pipeline"):]
    picture = picture[:picture.index("</div>")]
    marks = dict((k, l) for _, l, k in re.findall(r'<li class="step (\w+) (\w*)" data-step="(\w+)"', picture))
    assert marks["dataset"] == "done" and marks["algorithms"] == "active" and marks["decision"] == ""
    assert "Pipelinen medan körningen pågår" in running
    assert "data-live-pipeline" not in finished
    script = (ROOT / "src" / "web" / "static" / "jbg.js").read_text(encoding="utf-8")
    assert "markLive(stage.name);" in script


def test_the_release():
    from JBGVersion import APP_VERSION
    assert tuple(map(int, APP_VERSION.split("."))) >= (0, 20, 3)     # 302e: later releases too
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert changelog.index("## Version 0.20.3") < changelog.index("## Version 0.20.2")
