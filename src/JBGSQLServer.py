"""The SQL Server that SQL projects use: server settings, never client input (288b).

Read from the repository's .env (the environment wins) through
JBGStorageSettings (303o), as the Voilà GUI and the metadata store do:

    JBG_SQL_HOST, JBG_ODBC_DRIVER                server and driver of SQL projects
    JBG_SOURCE_CATALOG, JBG_SOURCE_SCHEMA        suggested catalog and schema of
                                                 source tables; the catalog also
                                                 serves the sign-in probe
    JBG_PREDICTIONS_CATALOG, _SCHEMA, _TABLE     default prediction destination

Agreed 2026-11-04 (decision 2): one SQL sign-in per user and server, valid for
all SQL projects on it; SQL Server itself decides which catalogs the login may
use.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from JBGMetadataStore import ROOT, _environment
from JBGStorageSettings import StorageSettings, storage_settings


@dataclass(frozen=True)
class SQLServerSettings:
    host: str = ""
    driver: str = ""
    probe_catalog: str = ""
    class_catalog: str = ""
    class_table: str = ""
    source_schema: str = ""                                            # 303o
    predictions_schema: str = ""                                       # 303o
    storage: StorageSettings | None = field(default=None, compare=False, repr=False)

    @property
    def configured(self) -> bool:
        return bool(self.host and self.driver)

    def probe_config(self):
        """A minimal SQL Config for verifying a sign-in against this server."""
        from Config import Config
        config = Config()
        config.connection.host = self.host
        config.connection.odbc_driver = self.driver
        config.connection.data_catalog = self.probe_catalog
        config.connection.class_catalog = self.class_catalog or self.probe_catalog
        config.data_source.kind = "sql"
        return config

    def apply_to(self, config) -> None:
        """Set the server-owned connection fields of a run's Config."""
        config.connection.host = self.host
        config.connection.odbc_driver = self.driver
        if not (config.connection.class_catalog or "").strip():
            config.connection.class_catalog = self.class_catalog
        if self.storage is not None:                                    # 303o
            config.connection.class_table = self.storage.predictions_table_for(
                config.connection.class_table)
        elif not (config.connection.class_table or "").strip():
            config.connection.class_table = self.class_table


def sql_server_settings(root: Path = ROOT, environment: dict | None = None) -> SQLServerSettings:
    env = _environment(root) if environment is None else dict(environment)
    storage = storage_settings(env)
    return SQLServerSettings(host=storage.host, driver=storage.driver,
                             probe_catalog=storage.source_catalog,
                             class_catalog=storage.predictions_catalog,
                             class_table=storage.default_predictions_table,
                             source_schema=storage.source_schema,
                             predictions_schema=storage.predictions_schema,
                             storage=storage)
