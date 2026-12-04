"""302x: the server's own settings, read-only, under Settings; and the spot-check message."""
from pathlib import Path

import pytest

from JBGMetadataStore import MetadataStoreSettings
from JBGServerSettings import SHARED_CATALOG_WARNING, server_settings_overview
from JBGSQLServer import SQLServerSettings

pytest.importorskip("fastapi")

from test_revision_288a_project_runs import _client  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def values(rows):
    return {(row.group, row.label): row for row in rows}


def test_sql_server_metadata_shows_no_secrets_and_warns_on_a_shared_catalog():
    metadata = MetadataStoreSettings(host="dbhost", database="AIdata", schema="jbg_ai",
                                     username="someone", password="secret", driver="d")
    rows = server_settings_overview(
        metadata, SQLServerSettings(host="dbhost", probe_catalog="aidata", class_catalog="Out"),
        data_root=None, max_runs=1, worker_cap=4, cpus=24, memory_bytes=8 * 2**30)
    found = values(rows)
    assert found[("Metadata store", "Kept in")].value == "SQL Server"
    # 303o: the metadata's database is its catalog; the source and prediction
    # catalogs have groups of their own.
    assert found[("Metadata store", "Catalog")].warning == SHARED_CATALOG_WARNING
    assert found[("Metadata store", "Sign-in")].value == "SQL login"
    assert found[("Source data", "Catalog")].value == "aidata"
    assert found[("Predictions", "Catalog")].value == "Out"
    assert found[("Files and runs", "Workers per step")].value == 4
    assert found[("Files and runs", "Memory (GiB)")].value == 8.0
    shown = " ".join(str(row.value) for row in rows)
    assert "secret" not in shown and "someone" not in shown


def test_own_database_has_no_warning_and_defaults_are_named():
    rows = values(server_settings_overview(
        MetadataStoreSettings(host="dbhost", database="JBG", driver="d"),
        SQLServerSettings(probe_catalog="AIdata"), data_root=None, max_runs=1,
        worker_cap=-1, cpus=6, memory_bytes=None))
    assert rows[("Metadata store", "Catalog")].warning == ""
    assert rows[("Metadata store", "Schema")].translate
    assert rows[("Metadata store", "Sign-in")].value == "Windows authentication"
    assert rows[("SQL Server", "Server")].value == "not set"
    assert rows[("Files and runs", "Workers per step")].value == 6


def test_the_settings_tab_shows_the_server_read_only(tmp_path):
    with _client(tmp_path) as client:
        page = client.get("/ui/settings").text
        client.post("/ui/settings", data={"language": "en"})
        english = client.get("/ui/settings").text
    server = page.split('id="server-settings"', 1)[1]
    assert "Metadatalager" in server and "SQLite-fil" in server
    assert str(tmp_path / "jobs.sqlite") in server
    assert "<input" not in server and "<form" not in server           # nothing to edit
    assert "Lösenord och användarnamn visas aldrig." in server
    assert "Metadata store" in english and "Runs at the same time" in english


def test_every_new_text_is_translated():
    import JBGWebUI
    catalog = JBGWebUI.translator("sv")
    rows = server_settings_overview(
        MetadataStoreSettings(host="h", database="JBG", driver="d"), SQLServerSettings(),
        data_root=None, max_runs=1, worker_cap=1, cpus=1, memory_bytes=2**30)
    texts = {row.group for row in rows} | {row.label for row in rows} | {SHARED_CATALOG_WARNING}
    texts |= {row.value for row in rows if row.translate}
    texts |= {"SQLite file", "the repository's folders"}
    assert not [text for text in texts if catalog(text) == text
                and text not in ("Server", "Schema", "SQL Server")]


def test_no_model_message_no_longer_names_an_undefined_variable():
    source = (ROOT / "src" / "JBGHandler.py").read_text(encoding="utf-8")
    assert 'raise ModelException("No model could be trained with the given settings.")' in source
    assert "given settings: {str(ex)}" not in source
