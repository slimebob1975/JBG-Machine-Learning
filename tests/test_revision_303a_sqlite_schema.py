"""303a: JBG_METADATA_DB_SCHEMA is for SQL Server only; the local SQLite file ignores it."""
from datetime import timedelta

import pytest

from JBGMetadataStore import (MetadataStoreSettings, MetadataUnavailable, metadata_store_settings,
                              open_configuration_repository, open_dataset_repository,
                              open_metadata_store, open_model_catalog, open_project_repository)

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from JBGFastAPIServer import create_server_app  # noqa: E402
from JBGSQLServer import SQLServerSettings  # noqa: E402


def test_schema_applies_to_sql_server_only(tmp_path):
    settings = metadata_store_settings(tmp_path, {"JBG_METADATA_DB_SCHEMA": "jbg_ai"})
    assert not settings.uses_sql_server and settings.table_schema is None
    sql = MetadataStoreSettings(host="h", database="JBG", schema="jbg_ai", driver="d")
    assert sql.table_schema == "jbg_ai"
    assert MetadataStoreSettings(host="h", database="JBG", driver="d").table_schema is None


def test_every_repository_creates_its_tables_in_sqlite_with_a_schema_set(tmp_path):
    settings = MetadataStoreSettings(schema="jbg_ai", sqlite_path=tmp_path / "jobs.sqlite")
    for opener in (open_metadata_store, open_project_repository, open_configuration_repository,
                   open_dataset_repository, open_model_catalog):
        repository = opener(settings, create_tables=True)
        repository.close()


def test_the_server_starts_on_sqlite_with_a_left_over_schema(tmp_path):
    app = create_server_app(
        settings=MetadataStoreSettings(schema="jbg_ai", sqlite_path=tmp_path / "jobs.sqlite"),
        run_logs=tmp_path / "run-logs", csv_root=tmp_path / "csv", model_root=tmp_path / "models",
        sql_server=SQLServerSettings(), authentication={},
        dispatcher_options={"poll_seconds": 60, "heartbeat_seconds": 1,
                            "stale_after": timedelta(minutes=5)})
    with TestClient(app) as client:
        assert client.app.state.metadata_state["problem"] is None
        assert client.get("/ui/overview").status_code == 200
        assert client.post("/api/projects", json={"name": "P", "source": "csv"}).status_code in (200, 201)


def test_a_sqlite_failure_says_what_to_check_not_sql_server(tmp_path, monkeypatch):
    problem = MetadataUnavailable("tables", str(tmp_path / "jobs.sqlite"), "", "OperationalError",
                                  sqlite=True)
    assert "folder can be written to" in str(problem) and "SQL Server" not in str(problem)
    assert problem.sql() == ""

    from JBGProjects import ProjectRepository

    def fail(self):
        raise PermissionError("read-only folder")
    monkeypatch.setattr(ProjectRepository, "create_tables", fail)
    from test_revision_288a_project_runs import _client
    with _client(tmp_path) as client:
        page = client.get("/ui/overview").text
    assert "Tabellerna i den lokala metadatafilen" in page
    assert "får skriva i filens mapp" in page
    assert "JBG_METADATA_DB_NAME" not in page and "<pre" not in page
