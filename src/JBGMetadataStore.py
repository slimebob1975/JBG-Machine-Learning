"""Where the durable run jobs live: SQL Server from .env, else a SQLite file (285d).

Settings (in the repository's .env or the environment; the environment wins),
read through JBGStorageSettings (303o; the JBG_METADATA_DB_* names before it
are still read for one version):

    JBG_SQL_HOST, JBG_ODBC_DRIVER   the SQL Server and driver JBG uses for all data
    JBG_METADATA_CATALOG            database (catalog); empty selects the local SQLite file
    JBG_METADATA_SCHEMA             schema for the jbg_ tables (optional)
    JBG_METADATA_USERNAME           SQL login; empty selects Windows authentication
    JBG_METADATA_PASSWORD           SQL password

The web server and every worker read the same settings themselves, so the
password never appears in a command line.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SQLITE = Path("output") / "run_jobs" / "jobs.sqlite"


@dataclass(frozen=True)
class MetadataStoreSettings:
    host: str = ""
    database: str = ""
    schema: str = ""
    username: str = ""
    password: str = field(default="", repr=False)
    driver: str = ""
    sqlite_path: Path = ROOT / DEFAULT_SQLITE
    problem: str = ""          # 303o: JBGStorageSettings.TWO_HOSTS or NO_HOST
    other_host: str = ""       # 303o: with TWO_HOSTS, the old metadata host

    @property
    def uses_sql_server(self) -> bool:
        return bool(self.host)

    @property
    def table_schema(self) -> str | None:
        """303a: the schema applies to SQL Server only. SQLite reads a schema
        as an attached database and failed with "unknown database" when
        JBG_METADATA_DB_SCHEMA stayed set after JBG_METADATA_DB_HOST was emptied
        (since 303o: JBG_METADATA_SCHEMA after JBG_METADATA_CATALOG)."""
        return (self.schema or None) if self.uses_sql_server else None

    def url(self):
        """SQLAlchemy URL; its string form hides the password."""
        from sqlalchemy.engine import URL
        if not self.uses_sql_server:
            return URL.create("sqlite", database=str(self.sqlite_path))
        if not self.database or not self.driver:
            raise ValueError("JBG_METADATA_CATALOG and an ODBC driver are required")
        # Same transport options as JBG's own SQL connections (JBGSqlHelper).
        query = {"driver": self.driver, "Encrypt": "yes", "TrustServerCertificate": "yes"}
        if not self.username:
            query["Trusted_Connection"] = "yes"
        return URL.create("mssql+pyodbc", username=self.username or None,
                          password=self.password or None, host=self.host,
                          database=self.database, query=query)


def _environment(root: Path) -> dict:
    """The .env file's values, overridden by the real environment."""
    values = {}
    env_file = Path(root) / ".env"
    if env_file.is_file():
        from dotenv import dotenv_values
        values.update({k: v for k, v in dotenv_values(env_file).items() if v is not None})
    values.update(os.environ)
    return values


def metadata_store_settings(root: Path = ROOT, environment: dict | None = None
                            ) -> MetadataStoreSettings:
    from JBGStorageSettings import storage_settings
    env = _environment(root) if environment is None else dict(environment)
    storage = storage_settings(env)
    on_sql = storage.metadata_on_sql_server and not storage.problem
    return MetadataStoreSettings(
        host=storage.host if on_sql else "", database=storage.metadata_catalog,
        schema=storage.metadata_schema, username=storage.metadata_username,
        password=storage.metadata_password, driver=storage.driver,
        sqlite_path=Path(root) / DEFAULT_SQLITE, problem=storage.problem,
        other_host=storage.other_host)


def _bracketed(name: str, what: str) -> str:
    """A SQL Server identifier in brackets; refuse names that need no quoting tricks."""
    if not isinstance(name, str) or not name.strip() or len(name) > 128 or any(
            not ch.isprintable() for ch in name):
        raise ValueError(f"invalid {what} name in the JBG_METADATA settings")
    return "[" + name.replace("]", "]]") + "]"


class MetadataUnavailable(RuntimeError):
    """302y: the metadata store could not be prepared at server start.

    ``step`` says what failed: settings (303o: the settings name two SQL Servers,
    or a metadata catalog without one; ``error_type`` is then the
    JBGStorageSettings problem), check_database, create_database, check_schema,
    create_schema or tables. Only the error type is kept: driver messages can
    echo connection details. The server still starts and shows what to do.
    """
    _WHAT = {"settings": "decide where to keep the metadata database",
             "check_database": "check the metadata database",
             "create_database": "create the metadata database",
             "check_schema": "check the schema of the metadata database",
             "create_schema": "create the schema of the metadata database",
             "tables": "create the tables of the metadata database"}

    def __init__(self, step: str, database: str, schema: str = "", error_type: str = "",
                 *, sqlite: bool = False):
        self.step, self.database, self.schema, self.error_type = step, database, schema, error_type
        self.sqlite = sqlite                                            # 303a
        if step == "settings":
            advice = ("JBG uses one SQL Server for source data, predictions and metadata: "
                      "set JBG_SQL_HOST, remove JBG_METADATA_DB_HOST, then restart.")
        elif sqlite:
            advice = ("Check that the folder can be written to and that the file is not open "
                      "in another program, then restart.")
        else:
            advice = ("Create it on the SQL Server, or give the login permission "
                      "(CREATE DATABASE, CREATE SCHEMA, CREATE TABLE), then restart.")
        super().__init__(f"Could not {self._WHAT.get(step, step)} {database} ({error_type}). "
                         + advice)

    def sql(self) -> str:
        """Statements a database administrator can run, for the missing parts."""
        if self.sqlite or self.step == "settings":
            return ""
        lines = []        # GO: CREATE SCHEMA must start a batch (SSMS, sqlcmd)
        if self.step in ("check_database", "create_database"):
            lines += [f"CREATE DATABASE {_bracketed(self.database, 'database')};", "GO"]
        if self.schema and self.step in ("check_database", "create_database",
                                         "check_schema", "create_schema"):
            lines += [f"USE {_bracketed(self.database, 'database')};", "GO",
                      f"CREATE SCHEMA {_bracketed(self.schema, 'schema')};", "GO"]
        return "\n".join(lines)


def ensure_metadata_database(settings: MetadataStoreSettings, *, data_catalogs=(),
                             engine_factory=None) -> list[str]:
    """302w: create the SQL Server metadata database and schema if missing.

    Runs at server start, before the tables are created. Returns notes for the
    server log. Keep the metadata in a database of its own (for example JBG):
    a catalog whose tables are replaced by data loads takes the projects,
    datasets, configurations and runs with it. SQLite needs nothing here.
    """
    if not settings.uses_sql_server:
        return []
    from sqlalchemy import text
    if engine_factory is None:
        from sqlalchemy import create_engine as engine_factory
    database = _bracketed(settings.database, "database")
    notes = []
    if settings.database.strip().lower() in {c.strip().lower() for c in data_catalogs if c}:
        notes.append(f"WARNING: the metadata database {settings.database} is also a data catalog. "
                     "Replacing its tables also removes projects, datasets, configurations and "
                     "runs. Set JBG_METADATA_CATALOG to a database of its own, for example JBG.")
    step = "check_database"
    try:
        master = engine_factory(settings.url().set(database="master"), isolation_level="AUTOCOMMIT")
        try:
            with master.connect() as connection:
                if connection.execute(text("SELECT DB_ID(:name)"),
                                      {"name": settings.database}).scalar() is None:
                    step = "create_database"
                    connection.execute(text(f"CREATE DATABASE {database}"))
                    notes.append(f"Created the metadata database {settings.database}.")
        finally:
            master.dispose()
        if settings.schema:
            schema = _bracketed(settings.schema, "schema")
            step = "check_schema"
            own = engine_factory(settings.url(), isolation_level="AUTOCOMMIT")
            try:
                with own.connect() as connection:
                    if connection.execute(text("SELECT SCHEMA_ID(:name)"),
                                          {"name": settings.schema}).scalar() is None:
                        step = "create_schema"
                        connection.execute(text(f"CREATE SCHEMA {schema}"))
                        notes.append(f"Created the schema {settings.schema} in {settings.database}.")
            finally:
                own.dispose()
    except Exception as error:
        # The error type only: driver messages can echo connection details.
        raise MetadataUnavailable(step, settings.database, settings.schema,
                                  type(error).__name__) from None
    return notes


def open_metadata_store(settings: MetadataStoreSettings | None = None, *,
                        create_tables: bool = False):
    """Open the RunJobStore described by ``settings`` (default: from .env)."""
    from JBGRunJobStore import RunJobStore
    settings = metadata_store_settings() if settings is None else settings
    if settings.uses_sql_server:
        from sqlalchemy import create_engine
        store = RunJobStore(create_engine(settings.url(), pool_pre_ping=True),
                            schema=settings.table_schema)
    else:
        settings.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        store = RunJobStore.sqlite(settings.sqlite_path)
    if create_tables:
        store.create_tables()
    return store


def open_project_repository(settings: MetadataStoreSettings | None = None, *,
                            create_tables: bool = False):
    """Open project metadata using the same DB settings as durable runs (285i)."""
    from JBGProjects import ProjectRepository
    from sqlalchemy import create_engine
    settings = metadata_store_settings() if settings is None else settings
    if not settings.uses_sql_server:
        settings.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    repository = ProjectRepository(create_engine(settings.url(), pool_pre_ping=True),
                                   schema=settings.table_schema)
    if create_tables:
        repository.create_tables()
    return repository


def open_configuration_repository(settings: MetadataStoreSettings | None = None, *,
                                  create_tables: bool = False):
    """Open durable, owner-scoped configuration snapshots (285j)."""
    from JBGConfigurations import ConfigurationRepository
    from sqlalchemy import create_engine
    settings = metadata_store_settings() if settings is None else settings
    if not settings.uses_sql_server:
        settings.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    repository = ConfigurationRepository(create_engine(settings.url(), pool_pre_ping=True),
                                         schema=settings.table_schema)
    if create_tables:
        repository.create_tables()  # ProjectRepository must be initialized first.
    return repository


def open_dataset_repository(settings: MetadataStoreSettings | None = None, *,
                            create_tables: bool = False):
    """Open project-scoped dataset registration metadata (285k)."""
    from JBGDatasets import DatasetRepository
    from sqlalchemy import create_engine
    settings = metadata_store_settings() if settings is None else settings
    if not settings.uses_sql_server:
        settings.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    repository = DatasetRepository(create_engine(settings.url(), pool_pre_ping=True),
                                   schema=settings.table_schema)
    if create_tables:
        repository.create_tables()  # ProjectRepository must exist first.
    return repository


def open_model_catalog(settings: MetadataStoreSettings | None = None, *,
                       create_tables: bool = False):
    """Open project-owned model metadata (285l), not the model binary store."""
    from JBGModelCatalog import ModelCatalog
    from sqlalchemy import create_engine
    settings = metadata_store_settings() if settings is None else settings
    if not settings.uses_sql_server:
        settings.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    catalog = ModelCatalog(create_engine(settings.url(), pool_pre_ping=True),
                           schema=settings.table_schema)
    if create_tables:
        catalog.create_tables()
    return catalog
