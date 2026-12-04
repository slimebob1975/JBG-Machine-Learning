"""302w: the SQL Server metadata database and schema are created at server start if missing."""
from pathlib import Path

import pytest

from JBGMetadataStore import MetadataStoreSettings, ensure_metadata_database

ROOT = Path(__file__).resolve().parents[1]


class FakeServer:
    """Records statements; DB_ID/SCHEMA_ID answer from the sets of existing names."""
    def __init__(self, databases=(), schemas=(), fail_on=None):
        self.databases, self.schemas = set(databases), set(schemas)
        self.fail_on = fail_on
        self.statements, self.engines = [], []

    def __call__(self, url, **options):
        server = self
        assert options == {"isolation_level": "AUTOCOMMIT"}

        class Result:
            def __init__(self, value):
                self.value = value

            def scalar(self):
                return self.value

        class Connection:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def execute(self, statement, params=None):
                sql = str(statement)
                server.statements.append((url.database, sql, params))
                if server.fail_on and server.fail_on in sql:
                    raise PermissionError("password=secret in a driver message")
                if "DB_ID" in sql:
                    return Result(1 if params["name"] in server.databases else None)
                if "SCHEMA_ID" in sql:
                    return Result(5 if params["name"] in server.schemas else None)
                return Result(None)

        class Engine:
            def connect(self):
                return Connection()

            def dispose(self):
                server.engines.append(url.database)

        return Engine()


def sql_settings(database="JBG", schema="jbg_ai"):
    return MetadataStoreSettings(host="server", database=database, schema=schema,
                                 password="secret", driver="ODBC Driver 18 for SQL Server")


def test_creates_missing_database_then_schema():
    server = FakeServer()
    notes = ensure_metadata_database(sql_settings(), engine_factory=server)
    executed = [(db, sql) for db, sql, _ in server.statements]
    assert executed == [("master", "SELECT DB_ID(:name)"), ("master", "CREATE DATABASE [JBG]"),
                        ("JBG", "SELECT SCHEMA_ID(:name)"), ("JBG", "CREATE SCHEMA [jbg_ai]")]
    assert notes == ["Created the metadata database JBG.", "Created the schema jbg_ai in JBG."]
    assert server.engines == ["master", "JBG"]


def test_existing_database_and_schema_are_left_alone():
    server = FakeServer(databases={"JBG"}, schemas={"jbg_ai"})
    assert ensure_metadata_database(sql_settings(), engine_factory=server) == []
    assert not [sql for _, sql, _ in server.statements if sql.startswith("CREATE")]


def test_no_schema_setting_uses_the_default_schema():
    server = FakeServer(databases={"JBG"})
    ensure_metadata_database(sql_settings(schema=""), engine_factory=server)
    assert [sql for _, sql, _ in server.statements] == ["SELECT DB_ID(:name)"]


def test_sqlite_needs_nothing():
    def never(*args, **kwargs):
        raise AssertionError("no SQL Server connection for SQLite")
    assert ensure_metadata_database(MetadataStoreSettings(), engine_factory=never) == []


def test_brackets_are_escaped_and_odd_names_refused():
    server = FakeServer()
    ensure_metadata_database(sql_settings(database="J]BG", schema=""), engine_factory=server)
    assert ("master", "CREATE DATABASE [J]]BG]") in [(db, sql) for db, sql, _ in server.statements]
    with pytest.raises(ValueError):
        ensure_metadata_database(sql_settings(database="JBG\n"), engine_factory=FakeServer())


def test_missing_permission_is_a_clear_error_without_connection_details():
    with pytest.raises(RuntimeError) as raised:
        ensure_metadata_database(sql_settings(), engine_factory=FakeServer(fail_on="CREATE DATABASE"))
    message = str(raised.value)
    assert "Could not create the metadata database JBG (PermissionError)" in message
    assert "CREATE DATABASE" in message and "secret" not in message


def test_sharing_a_data_catalog_is_warned_about():
    notes = ensure_metadata_database(sql_settings(database="AIdata"), engine_factory=FakeServer(
        databases={"AIdata"}, schemas={"jbg_ai"}), data_catalogs=("aidata", ""))
    assert len(notes) == 1 and notes[0].startswith("WARNING: the metadata database AIdata")


def test_server_start_ensures_the_database_before_any_table():
    source = (ROOT / "src" / "JBGFastAPIServer.py").read_text(encoding="utf-8")
    # 302y: moved from lifespan into prepare_metadata, which lifespan calls first.
    prepare = source.split("def prepare_metadata():", 1)[1]
    assert prepare.index("ensure_metadata_database(") < prepare.index("store.create_tables()")
    lifespan = source.split("async def lifespan(app):", 1)[1]
    assert lifespan.index("prepare_metadata()") < lifespan.index("dispatcher.start()")


def test_template_recommends_a_database_of_its_own():
    template = (ROOT / ".env_template").read_text(encoding="utf-8")
    # 303o: JBG_METADATA_CATALOG, empty in the template (it selects SQL Server),
    # recommends a database of its own such as JBG.
    line = next(line for line in template.splitlines() if line.startswith("JBG_METADATA_CATALOG="))
    assert 'JBG_METADATA_CATALOG=""' in line and '"JBG"' in line and "created" in line
