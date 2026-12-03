"""302x: a read-only overview of the server's own settings, for the Settings tab.

The values come from .env (in Azure: the App Service application settings) and
are read at server start. Nothing here writes them. Passwords and user names
are never shown: only whether a SQL login or Windows authentication is used.
Labels, and values marked ``translate``, are interface texts (sv.po).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SettingRow:
    group: str
    label: str
    value: object
    translate: bool = False
    warning: str = ""


SHARED_CATALOG_WARNING = ("Also a data catalog: a data load that replaces its tables removes "
                          "projects, datasets, configurations and runs.")


def server_settings_overview(metadata, sql_server, *, data_root: Path | None, max_runs: int,
                             worker_cap: int | None = None, cpus: int | None = None,
                             memory_bytes: int | None = None,
                             authentication=None) -> tuple[SettingRow, ...]:
    from JBGResourceMonitor157 import configured_worker_cap, effective_cpu_count, memory_capacity
    rows = []
    if authentication is not None:                                      # 302z
        entra = getattr(authentication, "value", authentication) == "entra"
        rows.append(SettingRow("Users", "Sign-in to JBG",
                               "Microsoft Entra ID (App Service)" if entra
                               else "Local, one user (development)", translate=True))
    store = "Metadata store"
    if metadata.uses_sql_server:
        catalogs = {(getattr(sql_server, name, "") or "").strip().lower()
                    for name in ("probe_catalog", "class_catalog")} - {""}
        shared = metadata.database.strip().lower() in catalogs
        rows += [
            SettingRow(store, "Kept in", "SQL Server"),
            SettingRow(store, "Server", metadata.host),
            SettingRow(store, "Database", metadata.database,
                       warning=SHARED_CATALOG_WARNING if shared else ""),
            SettingRow(store, "Schema", metadata.schema or "the login's default",
                       translate=not metadata.schema),
            SettingRow(store, "Sign-in", "SQL login" if metadata.username else "Windows authentication",
                       translate=True),
        ]
    else:
        rows += [SettingRow(store, "Kept in", "SQLite file", translate=True),
                 SettingRow(store, "File", str(metadata.sqlite_path))]

    data = "SQL data"
    host = (getattr(sql_server, "host", "") or "").strip()
    rows += [SettingRow(data, "Server", host or "not set", translate=not host)]
    for label, name in (("Data catalog", "probe_catalog"), ("Results catalog", "class_catalog")):
        value = (getattr(sql_server, name, "") or "").strip()
        rows.append(SettingRow(data, label, value or "not set", translate=not value))

    files = "Files and runs"
    cap = configured_worker_cap() if worker_cap is None else worker_cap
    cpus = effective_cpu_count() if cpus is None else cpus
    if memory_bytes is None:
        try:
            memory_bytes = memory_capacity()["effective_total"]
        except Exception:
            memory_bytes = None
    rows += [
        SettingRow(files, "Data folder", str(data_root) if data_root else "the repository's folders",
                   translate=not data_root),
        SettingRow(files, "Runs at the same time", max_runs),
        SettingRow(files, "Workers per step", min(cap, cpus) if cap and cap > 0 else cpus),
        SettingRow(files, "CPUs", cpus),
    ]
    if memory_bytes:
        rows.append(SettingRow(files, "Memory (GiB)", round(memory_bytes / 2**30, 1)))
    return tuple(rows)
