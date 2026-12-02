"""302y: without a metadata database the server still starts and every page says what to do."""
import pytest

from JBGMetadataStore import MetadataUnavailable

pytest.importorskip("fastapi")

import JBGFastAPIServer  # noqa: E402
from test_revision_288a_project_runs import _client  # noqa: E402


def refuse(step):
    def ensure(settings, **kwargs):
        raise MetadataUnavailable(step, "JBG", "jbg_ai", "ProgrammingError")
    return ensure


def test_missing_database_gives_a_page_with_the_statements(tmp_path, monkeypatch):
    monkeypatch.setattr(JBGFastAPIServer, "ensure_metadata_database", refuse("create_database"))
    with _client(tmp_path) as client:
        page = client.get("/ui/overview")
        root = client.get("/", follow_redirects=False)
        api = client.get("/api/projects")
        css = client.get("/ui/static/jbg.css")
        dispatcher = client.app.state.jbg["dispatcher"]
        assert dispatcher._thread is None                       # no runs are started
    assert page.status_code == 503 and root.status_code == 503
    text = page.text
    assert "Metadatadatabasen JBG finns inte" in text and "(ProgrammingError)" in text
    assert "CREATE DATABASE [JBG];\nGO\nUSE [JBG];\nGO\nCREATE SCHEMA [jbg_ai];\nGO" in text
    assert "Starta sedan om servern." in text
    assert api.status_code == 503 and api.json()["step"] == "create_database"
    assert css.status_code == 200


def test_missing_schema_lists_only_the_schema(tmp_path, monkeypatch):
    monkeypatch.setattr(JBGFastAPIServer, "ensure_metadata_database", refuse("create_schema"))
    with _client(tmp_path) as client:
        client.post("/ui/settings", data={"language": "en"})    # refused too, but harmless
        text = client.get("/ui/projects", headers={"accept-language": "en"}).text
    assert "The schema jbg_ai does not exist in the metadata database JBG" in text
    assert "CREATE DATABASE" not in text.split("<pre", 1)[1]
    assert "CREATE SCHEMA [jbg_ai];" in text


def test_a_table_failure_is_shown_too(tmp_path, monkeypatch):
    from JBGProjects import ProjectRepository

    def fail(self):
        raise PermissionError("no CREATE TABLE")
    monkeypatch.setattr(ProjectRepository, "create_tables", fail)
    with _client(tmp_path) as client:
        page = client.get("/ui/overview", headers={"accept-language": "en"})
    assert page.status_code == 503
    assert "could not be created" in page.text and "(PermissionError)" in page.text
    assert "<pre" not in page.text


def test_a_working_store_is_unaffected(tmp_path):
    with _client(tmp_path) as client:
        assert client.get("/ui/overview").status_code == 200
        assert client.app.state.metadata_state["problem"] is None


def test_problem_messages_name_no_connection_details():
    problem = MetadataUnavailable("check_database", "JBG", "", "OperationalError")
    assert str(problem).startswith("Could not check the metadata database JBG (OperationalError).")
    assert problem.sql() == "CREATE DATABASE [JBG];\nGO"
    assert MetadataUnavailable("tables", "JBG", "s", "X").sql() == ""
