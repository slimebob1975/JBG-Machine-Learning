"""303q (asked 2026-12-07): a SQL table in another catalog than the
predictions catalog failed validation with "The class column is missing, …"
although its roles were right. The class check's column lookup read the
connection's catalog (the predictions catalog) and found no columns; the
error was swallowed and blamed on the column. Now the lookup reads the table's
own catalog, a check that could not be completed says so (and the server log
gets the error), and a failed class or feature check says exactly what is
wrong."""
import logging
import re

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("fastapi")

from JBGDatasetInspection import (CHECK_ERROR, CLASS_COUNT, CLASS_IS_ID, CLASS_NONE,  # noqa: E402
                                  CLASS_NOT_FOUND,
                                  FEATURES_NONE, FEATURES_NOT_FOUND, FEATURES_OVERLAP,
                                  FEATURES_REPEATED)
from test_revision_289a_dataset_validation import (GOOD, ROWS, FakeLayer, _client,  # noqa: E402
                                                   _project, _validate)


def _check(response, code):
    return next(c for c in response.json()["checks"] if c["code"] == code)


# --- The lookup ---------------------------------------------------------------------------

class _Layer:
    """SQLDataLayer's cardinality query with a connection in another catalog."""

    def __init__(self, table_columns, connection_columns):
        from SQLDataLayer import DataLayer
        self.get_column_cardinalities = DataLayer.get_column_cardinalities.__get__(self)
        self._table_columns, self._connection_columns = table_columns, connection_columns
        self.queries = []
        self.logger = type("L", (), {"print_dragon": lambda *a: None})()

    def get_table_columns(self, database, table):
        return dict(self._table_columns)

    def get_id_columns(self, database, table):
        return dict(self._connection_columns)                # the connection's catalog

    def get_data_list_from_query(self, query):
        self.queries.append(query)
        return [(2,)]


def test_the_class_count_reads_the_tables_own_catalog():
    layer = _Layer({"id": "int", "species": "nvarchar"}, {})     # nothing in the connection's
    assert layer.get_column_cardinalities("AIdata", "dbo.Iris", ["species"]) == {"species": 2}
    assert "FROM [AIdata].[dbo].[Iris]" in layer.queries[0]
    assert "CONVERT(NVARCHAR(4000), [species])" in layer.queries[0]


def test_the_old_lookup_is_kept_when_the_new_finds_nothing():
    # 162b/162c: the catalog-qualified lookup came back empty in the Voilà GUI.
    layer = _Layer({}, {"id": "int", "species": "nvarchar"})
    assert layer.get_column_cardinalities("AIdata", "dbo.Iris", ["species"]) == {"species": 2}


def test_get_id_columns_is_unchanged():
    # Revision 162c's restored query stays (tests/test_catalog_metadata_162b.py).
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / "src" / "SQLDataLayer.py").read_text(
        encoding="utf-8")
    assert 'select = "COLUMN_NAME, DATA_TYPE FROM INFORMATION_SCHEMA.COLUMNS"' in source


# --- A check that could not be completed ----------------------------------------------------

class _Failing(FakeLayer):
    def get_column_cardinalities(self, catalog, table, columns):
        raise ValueError("Unknown column in cardinality request")


def test_a_failing_check_says_it_could_not_be_completed(tmp_path, caplog, monkeypatch):
    monkeypatch.delenv("JBG_LOG_SENSITIVE_DATA", raising=False)
    with _client(tmp_path) as client:
        project, dataset, configuration = _project(client, "sql")
        with caplog.at_level(logging.WARNING, logger="jbg.validation"):
            response = _validate(client, project, dataset, _Failing(), configuration)
    check = _check(response, "class_column")
    assert check["status"] == "failed" and check["detail"] == CHECK_ERROR
    assert [c["status"] for c in response.json()["checks"][-2:]] == ["skipped", "skipped"]
    logged = " ".join(record.getMessage() for record in caplog.records)
    assert "class_column could not be completed: ValueError" in logged
    assert "Unknown column" not in logged                     # the text only when sensitive


def test_sensitive_logging_gives_the_error_text(tmp_path, caplog, monkeypatch):
    monkeypatch.setenv("JBG_LOG_SENSITIVE_DATA", "1")
    with _client(tmp_path) as client:
        project, dataset, configuration = _project(client, "sql")
        with caplog.at_level(logging.WARNING, logger="jbg.validation"):
            _validate(client, project, dataset, _Failing(), configuration)
    assert "ValueError: Unknown column in cardinality request" in " ".join(
        record.getMessage() for record in caplog.records)


# --- What exactly is wrong ------------------------------------------------------------------

@pytest.mark.parametrize("source", ["csv", "sql"])
@pytest.mark.parametrize("change, code, detail, parameters", [
    ({"class_column": "missing"}, "class_column", CLASS_NOT_FOUND, {"column": "missing"}),
    # 293a: one role per column, so a class column that is the ID is stored empty.
    ({"class_column": "id"}, "class_column", CLASS_NONE, {}),
    ({"data_numerical_columns": ["sepal", "nope", "gone"]}, "feature_columns",
     FEATURES_NOT_FOUND, {"columns": "nope, gone"}),
])
def test_a_failed_check_says_what_is_wrong(tmp_path, source, change, code, detail, parameters):
    with _client(tmp_path) as client:
        project, dataset, configuration = _project(client, source, roles=dict(GOOD, **change))
        response = _validate(client, project, dataset,
                             FakeLayer() if source == "sql" else None, configuration)
    check = _check(response, code)
    assert check["status"] == "failed"
    assert (check["detail"], check["detail_parameters"]) == (detail, parameters)


def test_csv_class_count(tmp_path):
    # A CSV class column must be a class candidate: a measured column is not.
    with _client(tmp_path) as client:
        project, dataset, configuration = _project(client, "csv",
                                                   roles=dict(GOOD, class_column="sepal"))
        response = _validate(client, project, dataset, None, configuration)
    check = _check(response, "class_column")
    assert (check["detail"], check["detail_parameters"]) == (
        CLASS_COUNT, {"column": "sepal", "count": 4})


def test_sql_class_count(tmp_path):
    rows = [row[:3] + ["a", row[4]] for row in ROWS]                     # one class only
    with _client(tmp_path) as client:
        project, dataset, configuration = _project(client, "sql", rows=rows)
        response = _validate(client, project, dataset, FakeLayer(rows=rows), configuration)
    check = _check(response, "class_column")
    assert (check["detail"], check["detail_parameters"]) == (
        CLASS_COUNT, {"column": "species", "count": 1})


def test_passed_checks_have_no_detail(tmp_path):
    with _client(tmp_path) as client:
        project, dataset, configuration = _project(client, "sql")
        response = _validate(client, project, dataset, FakeLayer(), configuration)
    assert all(c["detail"] is None for c in response.json()["checks"] if c["status"] == "passed")


def test_the_page_shows_the_detail_in_swedish(tmp_path):
    with _client(tmp_path) as client:
        project, dataset, configuration = _project(
            client, "csv", roles=dict(GOOD, class_column="sepal"))
        _validate(client, project, dataset, None, configuration)      # stores the roles
        client.post(f"/ui/projects/{project}/open", follow_redirects=False)
        page = client.post(f"/ui/dataset/{dataset}/validate").text
    assert '<span class="check-detail">Klasskolumnen sepal har 4 klasser.</span>' in page


def test_the_texts_are_swedish():
    import JBGWebUI
    catalog = JBGWebUI.translator("sv")
    for text in (CHECK_ERROR, CLASS_NONE, CLASS_NOT_FOUND, CLASS_IS_ID, CLASS_COUNT,
                 FEATURES_NOT_FOUND,
                 FEATURES_OVERLAP, FEATURES_REPEATED, FEATURES_NONE):
        assert catalog(text) != text, text
        assert re.findall(r"{\w+}", catalog(text)) == re.findall(r"{\w+}", text), text


def test_the_backlog_has_run_recovery():
    from pathlib import Path
    backlog = (Path(__file__).resolve().parents[1] / "BACKLOG.md").read_text(encoding="utf-8")
    assert "Recovering an interrupted or failed training run" in backlog
