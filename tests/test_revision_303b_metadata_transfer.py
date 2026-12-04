"""303b: copy the metadata store between SQLite and SQL Server (tested SQLite to SQLite)."""
import sqlite3
import uuid
import sys
from pathlib import Path

import pytest

import JBGMetadataTransfer as transfer_module
from JBGApplicationContracts import DataSourceKind
from JBGDatasetRoles import DatasetRoles
from JBGDatasets import DatasetRole
from JBGMetadataStore import (MetadataStoreSettings, open_configuration_repository,
                              open_dataset_repository, open_metadata_store, open_model_catalog,
                              open_project_repository)
from JBGMetadataTransfer import TABLES, describe, transfer
from JBGRunJobStore import RunStatus

ROOT = Path(__file__).resolve().parents[1]
OWNER = "local:9:developer"
ARTIFACT = str(uuid.uuid4())


def filled(path: Path, name="Demo"):
    settings = MetadataStoreSettings(sqlite_path=path)
    store = open_metadata_store(settings, create_tables=True)
    projects = open_project_repository(settings, create_tables=True)
    configurations = open_configuration_repository(settings, create_tables=True)
    datasets = open_dataset_repository(settings, create_tables=True)
    models = open_model_catalog(settings, create_tables=True)
    project = projects.create(OWNER, name, DataSourceKind.CSV)
    dataset = datasets.create(OWNER, project.project_id, "Data", DatasetRole.TRAINING,
                              registration_id=str(uuid.uuid4()))
    datasets.set_roles(OWNER, project.project_id, dataset.dataset_id,
                       DatasetRoles.from_mapping({"y": "class", "id": "id", "a": "numeric"}))
    configurations.create(OWNER, project.project_id, "Config", {"schema_version": 2, "algorithm": "LRN"})
    run = store.create(OWNER, DataSourceKind.CSV, {"project_id": project.project_id})
    assert store.claim(run, "worker")
    store.record_progress(run, "first", 0.1)
    store.record_progress(run, "second", 0.5)
    assert store.finish(run, "worker", RunStatus.SUCCEEDED, result={"ok": True})
    hidden = store.create(OWNER, DataSourceKind.CSV, {"project_id": project.project_id})
    assert store.claim(hidden, "worker")
    assert store.finish(hidden, "worker", RunStatus.FAILED, error_type="ValueError")
    store.hide(hidden)
    models.register(OWNER, project.project_id, "Model", ARTIFACT,
                    dataset_id=dataset.dataset_id, run_id=run.key)
    for repository in (store, projects, configurations, datasets, models):
        getattr(repository, "close", lambda: None)()
    return settings, run


def rows(path: Path, table: str):
    with sqlite3.connect(path) as connection:
        return connection.execute(f"select * from {table}").fetchall()


def test_the_copy_order_covers_every_metadata_table(tmp_path):
    settings, _ = filled(tmp_path / "jobs.sqlite")
    with sqlite3.connect(settings.sqlite_path) as connection:
        present = {name for (name,) in connection.execute(
            "select name from sqlite_master where type='table' and name like 'jbg_%'")}
    assert present == {name for _, _, name in TABLES}


def test_compare_only_writes_nothing(tmp_path):
    source, _ = filled(tmp_path / "source.sqlite")
    target = MetadataStoreSettings(sqlite_path=tmp_path / "target.sqlite")
    report = transfer(source, target)
    assert not report.copied and not target.sqlite_path.exists()
    counts = {row.name: (row.source, row.target) for row in report.counts}
    assert counts["jbg_projects"] == (1, None) and counts["jbg_run_events"][0] >= 2


def test_copy_keeps_ids_and_everything_still_reads(tmp_path):
    source, run = filled(tmp_path / "source.sqlite")
    target = MetadataStoreSettings(sqlite_path=tmp_path / "target.sqlite")
    before = {name: rows(source.sqlite_path, name) for _, _, name in TABLES}
    report = transfer(source, target, copy=True)
    assert report.copied
    for _, _, name in TABLES:
        assert len(rows(target.sqlite_path, name)) == len(before[name]), name
        assert rows(source.sqlite_path, name) == before[name]          # source untouched
    assert rows(target.sqlite_path, "jbg_projects") == before["jbg_projects"]
    projects = open_project_repository(target)
    (project,) = projects.list_for_owner(OWNER)
    assert project.name == "Demo"
    store = open_metadata_store(target)
    copied = store.get(run)
    assert copied.status is RunStatus.SUCCEEDED and copied.result == {"ok": True}
    messages = [event.message for event in store.progress(run)]
    assert messages.index("first") < messages.index("second")         # order kept
    (model,) = open_model_catalog(target).list_for_project(OWNER, project.project_id)
    assert model.artifact_key == ARTIFACT
    store.close()


def test_merging_another_store_and_refusing_the_same_ids(tmp_path):
    first, _ = filled(tmp_path / "first.sqlite", "First")
    second, _ = filled(tmp_path / "second.sqlite", "Second")
    assert transfer(first, second, copy=True).copied               # different IDs: merged
    names = sorted(p.name for p in open_project_repository(second).list_for_owner(OWNER))
    assert names == ["First", "Second"]
    report = transfer(first, second)                                # again: every ID exists
    assert report.collisions > 0
    before = rows(second.sqlite_path, "jbg_projects")
    with pytest.raises(ValueError, match="same IDs"):
        transfer(first, second, copy=True)
    assert rows(second.sqlite_path, "jbg_projects") == before


def test_refusals(tmp_path):
    source, _ = filled(tmp_path / "source.sqlite")
    with pytest.raises(ValueError, match="same store"):
        transfer(source, MetadataStoreSettings(sqlite_path=tmp_path / "source.sqlite"))
    with pytest.raises(ValueError, match="does not exist"):
        transfer(MetadataStoreSettings(sqlite_path=tmp_path / "none.sqlite"), source)
    store = open_metadata_store(source)
    running = store.create(OWNER, DataSourceKind.CSV, {})
    assert store.claim(running, "worker")
    store.close()
    with pytest.raises(ValueError, match="still running"):
        transfer(source, MetadataStoreSettings(sqlite_path=tmp_path / "t.sqlite"), copy=True)


def test_a_failure_while_copying_leaves_the_target_without_rows(tmp_path, monkeypatch):
    source, _ = filled(tmp_path / "source.sqlite")
    target = MetadataStoreSettings(sqlite_path=tmp_path / "target.sqlite")
    real_insert = transfer_module.insert

    def failing(table):
        if table.name == "jbg_models":
            raise RuntimeError("disk full")
        return real_insert(table)
    monkeypatch.setattr(transfer_module, "insert", failing)
    with pytest.raises(RuntimeError, match="disk full"):
        transfer(source, target, copy=True)
    for _, _, name in TABLES:
        assert rows(target.sqlite_path, name) == [], name             # all or nothing


def test_descriptions_never_show_credentials():
    sql = MetadataStoreSettings(host="dbhost", database="JBG", schema="jbg_ai",
                                username="someone", password="secret", driver="d")
    assert describe(sql) == "SQL Server dbhost, database JBG, schema jbg_ai"


def test_the_script_compares_and_copies(tmp_path, capsys):
    sys.path.insert(0, str(ROOT / "scripts"))
    import migrate_metadata_store as script
    source, _ = filled(tmp_path / "local.sqlite")
    environment = {"JBG_METADATA_CATALOG": "", "JBG_DATA_ROOT": ""}
    with pytest.raises(SystemExit, match="JBG_METADATA_CATALOG"):           # 303o
        script.main(["--to-sql", "--sqlite", str(source.sqlite_path)], environment)
    # The SQL Server side is the one thing this container lacks: stand in a file for it.
    other = MetadataStoreSettings(sqlite_path=tmp_path / "server.sqlite")
    original = script.stores
    script.stores = lambda direction, sqlite, environment=None: (
        (source, other) if direction == "to-sql" else (other, source))
    try:
        assert script.main(["--to-sql"]) == 0
        assert "Nothing written" in capsys.readouterr().out
        assert script.main(["--to-sql", "--copy"]) == 0
        output = capsys.readouterr().out
        assert "Copied." in output and "jbg_projects" in output
        assert script.main(["--to-sql", "--copy"]) == 1
        assert "same IDs" in capsys.readouterr().out
    finally:
        script.stores = original


def test_a_target_database_that_cannot_be_created_is_explained(tmp_path, capsys, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import migrate_metadata_store as script
    from JBGMetadataStore import MetadataUnavailable
    source, _ = filled(tmp_path / "local.sqlite")

    def refuse(*args, **kwargs):
        raise MetadataUnavailable("create_database", "JBG", "jbg_ai", "ProgrammingError")
    monkeypatch.setattr(script, "transfer", refuse)
    monkeypatch.setattr(script, "stores", lambda *a, **k: (source, source))
    assert script.main(["--to-sql", "--copy"]) == 2
    assert "Could not create the metadata database JBG (ProgrammingError)" in capsys.readouterr().out


def test_the_about_section_describes_the_move():
    # The Om (About) tab shows the guide; its general section is Bra att veta.
    for name, heading in (("user_guide.sv.md", "\n## Bra att veta"),
                          ("user_guide.en.md", "\n## Good to know")):
        guide = (ROOT / "docs" / name).read_text(encoding="utf-8")
        section = guide.split(heading, 1)[1].split("\n## ", 1)[0]
        assert "migrate_metadata_store.py" in section and "--copy" in section
