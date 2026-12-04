"""303o (agreed 2026-12-04): one SQL Server for source data, predictions and
metadata, each kind in a catalog and schema of its own (predictions also an
optional table), with consistent names: JBG_SQL_HOST, JBG_ODBC_DRIVER,
JBG_SOURCE_*, JBG_PREDICTIONS_*, JBG_METADATA_*. The names before 303o are
still read for one version and listed under Settings -> Server; an old
metadata host other than the SQL host stops the server with a page that says
so, as does a metadata catalog without a SQL host."""
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from JBGMetadataStore import MetadataStoreSettings, MetadataUnavailable, metadata_store_settings
from JBGServerSettings import OLD_SETTING_WARNING, OLD_SETTINGS, server_settings_overview
from JBGSQLServer import SQLServerSettings, sql_server_settings
from JBGStorageSettings import NO_HOST, OLD_NAMES, TWO_HOSTS, split_schema_table, storage_settings

ROOT = Path(__file__).resolve().parents[1]

NEW = {"JBG_SQL_HOST": "sql.example", "JBG_ODBC_DRIVER": "ODBC Driver 18 for SQL Server",
       "JBG_SOURCE_CATALOG": "AIdata", "JBG_SOURCE_SCHEMA": "dbo",
       "JBG_PREDICTIONS_CATALOG": "AIresults", "JBG_PREDICTIONS_SCHEMA": "jbg",
       "JBG_PREDICTIONS_TABLE": "Autoclassification",
       "JBG_METADATA_CATALOG": "JBG", "JBG_METADATA_SCHEMA": "jbg_ai",
       "JBG_METADATA_USERNAME": "svc", "JBG_METADATA_PASSWORD": "S3cret!"}

OLD = {"DEFAULT_HOST": "sql.example", "DEFAULT_ODBC_DRIVER": "SQL Server",
       "DEFAULT_DATA_CATALOG": "AIdata", "DEFAULT_DATA_TABLE": "dbo.iris",
       "DEFAULT_CLASSIFICATION_CATALOG": "AIresults",
       "DEFAULT_CLASSIFICATION_TABLE": "jbg.Autoclassification"}


# --- The new names ----------------------------------------------------------------------

def test_the_new_names():
    storage = storage_settings(NEW)
    assert (storage.host, storage.driver) == ("sql.example", "ODBC Driver 18 for SQL Server")
    assert (storage.source_catalog, storage.source_schema) == ("AIdata", "dbo")
    assert (storage.predictions_catalog, storage.predictions_schema,
            storage.predictions_table) == ("AIresults", "jbg", "Autoclassification")
    assert storage.default_predictions_table == "jbg.Autoclassification"
    assert (storage.metadata_catalog, storage.metadata_schema) == ("JBG", "jbg_ai")
    assert storage.metadata_on_sql_server and storage.problem == ""
    assert storage.old_names == () and "S3cret!" not in repr(storage)


def test_one_host_for_all_three():
    metadata = metadata_store_settings(ROOT, NEW)
    server = sql_server_settings(ROOT, NEW)
    assert metadata.host == server.host == "sql.example"
    assert metadata.uses_sql_server and metadata.database == "JBG" and metadata.schema == "jbg_ai"
    assert (metadata.username, metadata.password, metadata.driver) == (
        "svc", "S3cret!", "ODBC Driver 18 for SQL Server")
    assert (server.probe_catalog, server.source_schema, server.class_catalog,
            server.predictions_schema, server.class_table) == (
        "AIdata", "dbo", "AIresults", "jbg", "jbg.Autoclassification")


def test_an_empty_metadata_catalog_keeps_the_local_file():
    environment = dict(NEW, JBG_METADATA_CATALOG="")
    metadata = metadata_store_settings(ROOT, environment)
    assert not metadata.uses_sql_server and metadata.problem == ""
    assert metadata.table_schema is None                   # 303a: no schema for SQLite


def test_nothing_set_is_csv_only():
    storage = storage_settings({})
    assert storage.host == "" and not storage.metadata_on_sql_server and storage.problem == ""
    assert not sql_server_settings(ROOT, {}).configured


@pytest.mark.parametrize("value, expected", [
    ("jbg.Autoclassification", ("jbg", "Autoclassification")),
    ("Autoclassification", ("", "Autoclassification")),
    (" jbg . T ", ("jbg", "T")), ("", ("", ""))])
def test_split_schema_table(value, expected):
    assert split_schema_table(value) == expected


# --- The prediction table ---------------------------------------------------------------

def test_a_run_writes_to_its_configurations_table_else_the_default():
    storage = storage_settings(NEW)
    assert storage.predictions_table_for("") == "jbg.Autoclassification"
    assert storage.predictions_table_for("other.Results") == "other.Results"
    assert storage.predictions_table_for("Results") == "jbg.Results"    # the new schema places it


def test_the_old_schema_does_not_move_a_configurations_table():
    storage = storage_settings(OLD)
    assert storage.predictions_table_for("") == "jbg.Autoclassification"
    assert storage.predictions_table_for("Results") == "Results"        # as before 303o


def test_the_table_is_optional():
    storage = storage_settings(dict(NEW, JBG_PREDICTIONS_TABLE=""))
    assert storage.default_predictions_table == "" and storage.predictions_table_for("") == ""


def test_apply_to_sets_the_runs_table():
    settings = sql_server_settings(ROOT, NEW)
    config = SimpleNamespace(connection=SimpleNamespace(host="", odbc_driver="",
                                                        class_catalog="", class_table="Results"))
    settings.apply_to(config)
    assert (config.connection.host, config.connection.class_catalog,
            config.connection.class_table) == ("sql.example", "AIresults", "jbg.Results")


# --- The old names, for one version -----------------------------------------------------

def test_the_old_names_are_still_read_and_listed():
    storage = storage_settings(OLD)
    assert (storage.host, storage.driver, storage.source_catalog, storage.source_schema) == (
        "sql.example", "SQL Server", "AIdata", "dbo")
    assert (storage.predictions_catalog, storage.default_predictions_table) == (
        "AIresults", "jbg.Autoclassification")
    assert storage.voila_data_table == "dbo.iris"
    assert [old for old, _ in storage.old_names] == list(OLD)
    assert dict(storage.old_names)["DEFAULT_CLASSIFICATION_TABLE"] == \
        "JBG_PREDICTIONS_SCHEMA, JBG_PREDICTIONS_TABLE"


def test_a_new_name_wins_over_its_old_one():
    storage = storage_settings(dict(OLD, JBG_SOURCE_CATALOG="New", JBG_SQL_HOST="sql.example"))
    assert storage.source_catalog == "New"
    assert "DEFAULT_DATA_CATALOG" in dict(storage.old_names)       # still listed for removal


def test_the_old_metadata_settings():
    old = {"JBG_METADATA_DB_HOST": "sql.example", "JBG_METADATA_DB_NAME": "JBG",
           "JBG_METADATA_DB_SCHEMA": "jbg_ai", "JBG_METADATA_DB_USERNAME": "svc",
           "JBG_METADATA_DB_PASSWORD": "pw", "JBG_METADATA_DB_DRIVER": "ODBC Driver 17 for SQL Server"}
    metadata = metadata_store_settings(ROOT, old)
    assert metadata.uses_sql_server and metadata.host == "sql.example"
    assert (metadata.database, metadata.schema, metadata.username, metadata.password,
            metadata.driver) == ("JBG", "jbg_ai", "svc", "pw", "ODBC Driver 17 for SQL Server")
    # Before 303o the template suggested JBG_METADATA_DB_NAME="JBG"; without its
    # host it never selected SQL Server, and still does not.
    alone = metadata_store_settings(ROOT, {"JBG_METADATA_DB_NAME": "JBG",
                                           "JBG_METADATA_DB_SCHEMA": "jbg_ai"})
    assert not alone.uses_sql_server and alone.problem == ""


def test_the_same_old_metadata_host_is_fine():
    storage = storage_settings({"DEFAULT_HOST": "SQL.example", "JBG_METADATA_DB_HOST": "sql.example",
                                "JBG_METADATA_DB_NAME": "JBG"})
    assert storage.problem == "" and storage.metadata_on_sql_server


def test_two_hosts_are_not_guessed_at():
    storage = storage_settings({"JBG_SQL_HOST": "data.example",
                                "JBG_METADATA_DB_HOST": "meta.example", "JBG_METADATA_DB_NAME": "JBG"})
    assert storage.problem == TWO_HOSTS and storage.other_host == "meta.example"
    metadata = metadata_store_settings(ROOT, {"DEFAULT_HOST": "data.example",
                                              "JBG_METADATA_DB_HOST": "meta.example",
                                              "JBG_METADATA_DB_NAME": "JBG"})
    assert metadata.problem == TWO_HOSTS and not metadata.uses_sql_server


def test_a_metadata_catalog_needs_the_host():
    assert storage_settings({"JBG_METADATA_CATALOG": "JBG"}).problem == NO_HOST
    assert metadata_store_settings(ROOT, {"JBG_METADATA_CATALOG": "JBG"}).problem == NO_HOST


def test_every_old_name_has_a_new_one():
    assert set(OLD_NAMES) == {"DEFAULT_HOST", "DEFAULT_ODBC_DRIVER", "DEFAULT_DATA_CATALOG",
                              "DEFAULT_DATA_TABLE", "DEFAULT_CLASSIFICATION_CATALOG",
                              "DEFAULT_CLASSIFICATION_TABLE", "JBG_METADATA_DB_HOST",
                              "JBG_METADATA_DB_NAME", "JBG_METADATA_DB_SCHEMA",
                              "JBG_METADATA_DB_USERNAME", "JBG_METADATA_DB_PASSWORD",
                              "JBG_METADATA_DB_DRIVER"}
    template = (ROOT / ".env_template").read_text(encoding="utf-8")
    for new in OLD_NAMES.values():
        for name in new.split(", "):
            assert f"\n{name}=" in template, name


# --- Settings -> Server -----------------------------------------------------------------

def _rows(environment):
    rows = server_settings_overview(
        metadata_store_settings(ROOT, environment), sql_server_settings(ROOT, environment),
        data_root=None, max_runs=1, worker_cap=1, cpus=1, memory_bytes=None)
    return {(row.group, row.label): row for row in rows}, rows


def test_the_server_page_shows_one_host_and_three_kinds():
    found, rows = _rows(NEW)
    assert found[("SQL Server", "Server")].value == "sql.example"
    assert found[("SQL Server", "ODBC driver")].value == "ODBC Driver 18 for SQL Server"
    assert found[("Source data", "Catalog")].value == "AIdata"
    assert found[("Source data", "Schema")].value == "dbo"
    assert found[("Predictions", "Table")].value == "Autoclassification"
    assert found[("Metadata store", "Catalog")].value == "JBG"
    assert not [row for row in rows if row.group == OLD_SETTINGS]
    assert "S3cret!" not in " ".join(str(row.value) for row in rows)
    assert "svc" not in " ".join(str(row.value) for row in rows)


def test_the_server_page_lists_the_old_names():
    found, rows = _rows(OLD)
    old = [row for row in rows if row.group == OLD_SETTINGS]
    assert [row.label for row in old] == list(OLD)
    assert found[(OLD_SETTINGS, "DEFAULT_HOST")].value == "JBG_SQL_HOST"
    assert all(row.warning == OLD_SETTING_WARNING for row in old)
    assert found[("Predictions", "Schema")].value == "jbg"


def test_the_new_texts_are_swedish():
    import JBGWebUI
    catalog = JBGWebUI.translator("sv")
    for text in ("ODBC driver", "Source data", "Predictions", "Catalog", "Table",
                 OLD_SETTINGS, OLD_SETTING_WARNING):
        assert catalog(text) != text, text


# --- The server, the script and Voilà ---------------------------------------------------

@pytest.mark.parametrize("problem, shown", [
    (TWO_HOSTS, "Inställningarna anger två SQL Server"),
    (NO_HOST, "JBG_METADATA_CATALOG anger en metadatadatabas"),
])
def test_a_settings_problem_shows_on_every_page(tmp_path, problem, shown):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from JBGFastAPIServer import create_server_app
    app = create_server_app(
        settings=MetadataStoreSettings(database="JBG", sqlite_path=tmp_path / "jobs.sqlite",
                                       problem=problem, other_host="meta.example"),
        run_logs=tmp_path / "run-logs", csv_root=tmp_path / "csv", model_root=tmp_path / "models",
        sql_server=SQLServerSettings(), authentication={},
        dispatcher_options={"poll_seconds": 60, "heartbeat_seconds": 1,
                            "stale_after": timedelta(minutes=5)})
    with TestClient(app) as client:
        assert client.app.state.metadata_state["problem"].step == "settings"
        page = client.get("/ui/overview").text
    assert shown in page and "ta bort JBG_METADATA_DB_HOST" in page
    assert "<pre" not in page and f"({problem})" not in page


def test_the_settings_problem_has_no_sql_statements():
    problem = MetadataUnavailable("settings", "JBG", "", TWO_HOSTS)
    assert problem.sql() == "" and "one SQL Server" in str(problem)


def test_the_migration_script_refuses_two_hosts(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import migrate_metadata_store as script
    environment = {"JBG_SQL_HOST": "data.example", "JBG_METADATA_DB_HOST": "meta.example",
                   "JBG_METADATA_DB_NAME": "JBG", "JBG_DATA_ROOT": ""}
    with pytest.raises(SystemExit, match="one SQL Server"):
        script.main(["--to-sql"], environment)


def test_voila_reads_the_same_settings():
    for path in ("src/GUIHandler.py", "src/GUI/Widgets.py"):
        source = (ROOT / path).read_text(encoding="utf-8")
        for old in ("DEFAULT_HOST", "DEFAULT_ODBC_DRIVER", "DEFAULT_DATA_", "DEFAULT_CLASSIFICATION_"):
            assert f'os.environ.get("{old}' not in source, (path, old)
        assert "return storage_settings(os.environ)" in source, path


def test_source_schema_tables_come_first():
    from JBGDatasetInspection import DatasetInspectionService
    service = DatasetInspectionService.__new__(DatasetInspectionService)
    service._sql_server = SimpleNamespace(source_schema="jbg")
    layer = SimpleNamespace(get_tables_as_options=lambda: ["dbo.A", "jbg.B", "", "dbo.C", "JBG.D"])
    service._server_layer = lambda principal, catalog=None: layer
    assert service.sql_tables(None, "AIdata")["tables"] == ["jbg.B", "JBG.D", "dbo.A", "dbo.C"]


def test_the_documents_use_the_new_names():
    for path in ("README.md", "docs/deployment/azure.md", "docs/user_guide.en.md",
                 "docs/user_guide.sv.md"):
        text = (ROOT / path).read_text(encoding="utf-8")
        for old in ("DEFAULT_HOST", "DEFAULT_DATA_CATALOG", "DEFAULT_CLASSIFICATION_CATALOG",
                    "JBG_METADATA_DB_NAME", "JBG_METADATA_DB_HOST"):
            assert old not in text, (path, old)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for new in ("JBG_SQL_HOST", "JBG_SOURCE_CATALOG", "JBG_PREDICTIONS_TABLE", "JBG_METADATA_CATALOG"):
        assert new in readme, new
