"""303o: where JBG keeps its three kinds of data, from one set of settings.

One SQL Server for all three kinds (a necessary limitation, agreed 2026-12-04),
each kind in a catalog and schema of its own:

    JBG_SQL_HOST, JBG_ODBC_DRIVER          the SQL Server and its ODBC driver
    JBG_SOURCE_CATALOG, _SCHEMA            source data (training and prediction
                                           tables): suggested starting values
    JBG_PREDICTIONS_CATALOG, _SCHEMA,      computed predictions: the default
    JBG_PREDICTIONS_TABLE (optional)       destination; a configuration may
                                           name another
    JBG_METADATA_CATALOG, _SCHEMA          projects, datasets, configurations,
                                           runs and models; an empty catalog
                                           keeps them in the local SQLite file
    JBG_METADATA_USERNAME, _PASSWORD       the metadata's own login; empty:
                                           Windows authentication

Source data and predictions are read and written with the user's own sign-in.

The settings before 303o are still read for one version, each only when its
new name is empty, and every one that is set is listed in ``old_names`` so
that Settings -> Server can say what to rename. "schema.table" values are
split. An old metadata host other than the SQL host is not guessed at:
``problem`` says so, and the server shows it on every page.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Old name -> new name, as Settings -> Server shows them.
OLD_NAMES = {
    "DEFAULT_HOST": "JBG_SQL_HOST",
    "DEFAULT_ODBC_DRIVER": "JBG_ODBC_DRIVER",
    "DEFAULT_DATA_CATALOG": "JBG_SOURCE_CATALOG",
    "DEFAULT_DATA_TABLE": "JBG_SOURCE_SCHEMA",
    "DEFAULT_CLASSIFICATION_CATALOG": "JBG_PREDICTIONS_CATALOG",
    "DEFAULT_CLASSIFICATION_TABLE": "JBG_PREDICTIONS_SCHEMA, JBG_PREDICTIONS_TABLE",
    "JBG_METADATA_DB_HOST": "JBG_SQL_HOST",
    "JBG_METADATA_DB_NAME": "JBG_METADATA_CATALOG",
    "JBG_METADATA_DB_SCHEMA": "JBG_METADATA_SCHEMA",
    "JBG_METADATA_DB_USERNAME": "JBG_METADATA_USERNAME",
    "JBG_METADATA_DB_PASSWORD": "JBG_METADATA_PASSWORD",
    "JBG_METADATA_DB_DRIVER": "JBG_ODBC_DRIVER",
}

# Values of StorageSettings.problem.
TWO_HOSTS = "two_hosts"
NO_HOST = "no_host"


def split_schema_table(value: str) -> tuple[str, str]:
    """"schema.table" -> (schema, table); a name without a dot is a table."""
    value = (value or "").strip()
    if "." in value:
        schema, table = value.split(".", 1)
        return schema.strip(), table.strip()
    return "", value


@dataclass(frozen=True)
class StorageSettings:
    host: str = ""
    driver: str = ""
    source_catalog: str = ""
    source_schema: str = ""
    predictions_catalog: str = ""
    predictions_schema: str = ""
    predictions_table: str = ""
    metadata_catalog: str = ""
    metadata_schema: str = ""
    metadata_username: str = ""
    metadata_password: str = field(default="", repr=False)
    old_names: tuple = ()          # (old, new) for every old setting that is set
    problem: str = ""              # TWO_HOSTS or NO_HOST: the metadata cannot be placed
    other_host: str = ""           # with TWO_HOSTS: the old metadata host
    voila_data_table: str = ""     # the old DEFAULT_DATA_TABLE, which only Voilà reads
    predictions_schema_set: bool = False   # JBG_PREDICTIONS_SCHEMA itself is set

    @property
    def metadata_on_sql_server(self) -> bool:
        return bool(self.metadata_catalog)

    @property
    def default_predictions_table(self) -> str:
        """The default prediction table as configurations hold it: "schema.table"."""
        if not self.predictions_table:
            return ""
        if self.predictions_schema and "." not in self.predictions_table:
            return f"{self.predictions_schema}.{self.predictions_table}"
        return self.predictions_table

    def predictions_table_for(self, configured: str) -> str:
        """The prediction table a run writes to: the configuration's, else the
        default. JBG_PREDICTIONS_SCHEMA also places a configuration's table
        named without a schema; the old setting never did, so it does not."""
        configured = (configured or "").strip()
        if not configured:
            return self.default_predictions_table
        if self.predictions_schema_set and self.predictions_schema and "." not in configured:
            return f"{self.predictions_schema}.{configured}"
        return configured


def storage_settings(environment: dict) -> StorageSettings:
    """The settings from ``environment`` (.env overridden by the real environment)."""
    def get(name):
        return (environment.get(name) or "").strip()

    old = tuple((name, new) for name, new in OLD_NAMES.items() if get(name))
    old_metadata_host = get("JBG_METADATA_DB_HOST")
    data_host = get("JBG_SQL_HOST") or get("DEFAULT_HOST")
    host = data_host or old_metadata_host

    source_schema = get("JBG_SOURCE_SCHEMA") or split_schema_table(get("DEFAULT_DATA_TABLE"))[0]
    if get("JBG_PREDICTIONS_SCHEMA") or get("JBG_PREDICTIONS_TABLE"):
        predictions_schema, predictions_table = (get("JBG_PREDICTIONS_SCHEMA"),
                                                 get("JBG_PREDICTIONS_TABLE"))
    else:
        predictions_schema, predictions_table = split_schema_table(
            get("DEFAULT_CLASSIFICATION_TABLE"))

    # Before 303o the metadata went to SQL Server when its own host was set, and
    # its database setting was ignored otherwise (the template suggested JBG).
    metadata_catalog = get("JBG_METADATA_CATALOG") or (
        get("JBG_METADATA_DB_NAME") if old_metadata_host else "")
    metadata_schema = get("JBG_METADATA_SCHEMA") or (
        get("JBG_METADATA_DB_SCHEMA") if old_metadata_host else "")

    problem, other = "", ""
    if metadata_catalog:
        if not host:
            problem = NO_HOST
        elif old_metadata_host and old_metadata_host.lower() != host.lower():
            problem, other = TWO_HOSTS, old_metadata_host

    return StorageSettings(
        host=host,
        driver=get("JBG_ODBC_DRIVER") or get("DEFAULT_ODBC_DRIVER") or get("JBG_METADATA_DB_DRIVER"),
        source_catalog=get("JBG_SOURCE_CATALOG") or get("DEFAULT_DATA_CATALOG"),
        source_schema=source_schema,
        predictions_catalog=get("JBG_PREDICTIONS_CATALOG") or get("DEFAULT_CLASSIFICATION_CATALOG"),
        predictions_schema=predictions_schema,
        predictions_table=predictions_table,
        metadata_catalog=metadata_catalog,
        metadata_schema=metadata_schema,
        metadata_username=get("JBG_METADATA_USERNAME") or get("JBG_METADATA_DB_USERNAME"),
        metadata_password=(environment.get("JBG_METADATA_PASSWORD")
                           or environment.get("JBG_METADATA_DB_PASSWORD") or ""),
        old_names=old, problem=problem, other_host=other,
        voila_data_table=get("DEFAULT_DATA_TABLE"),
        predictions_schema_set=bool(get("JBG_PREDICTIONS_SCHEMA")),
    )
