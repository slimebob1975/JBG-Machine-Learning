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


OLD_SETTINGS = "Settings to rename in .env"                            # 303o
OLD_SETTING_WARNING = "Still read in this version only. Rename it in .env to the name shown."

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
    # 303o: one SQL Server, then each kind of data in its own catalog and schema.
    def text(value, empty="not set"):
        value = (value or "").strip()
        return (value, False) if value else (empty, True)

    def row(group, label, value, empty="not set", warning=""):
        shown, translate = text(value, empty)
        return SettingRow(group, label, shown, translate=translate, warning=warning)

    sql = "SQL Server"
    rows += [row(sql, "Server", getattr(sql_server, "host", "")),
             row(sql, "ODBC driver", getattr(sql_server, "driver", ""))]
    source = "Source data"
    rows += [row(source, "Catalog", getattr(sql_server, "probe_catalog", "")),
             row(source, "Schema", getattr(sql_server, "source_schema", ""))]
    predictions = "Predictions"
    storage = getattr(sql_server, "storage", None)
    rows += [row(predictions, "Catalog", getattr(sql_server, "class_catalog", "")),
             row(predictions, "Schema", getattr(sql_server, "predictions_schema", "")),
             row(predictions, "Table", getattr(storage, "predictions_table", "") if storage
                 else getattr(sql_server, "class_table", ""))]

    store = "Metadata store"
    if metadata.uses_sql_server:
        catalogs = {(getattr(sql_server, name, "") or "").strip().lower()
                    for name in ("probe_catalog", "class_catalog")} - {""}
        shared = metadata.database.strip().lower() in catalogs
        rows += [
            SettingRow(store, "Kept in", "SQL Server"),
            SettingRow(store, "Catalog", metadata.database,
                       warning=SHARED_CATALOG_WARNING if shared else ""),
            SettingRow(store, "Schema", metadata.schema or "the login's default",
                       translate=not metadata.schema),
            SettingRow(store, "Sign-in", "SQL login" if metadata.username else "Windows authentication",
                       translate=True),
        ]
    else:
        rows += [SettingRow(store, "Kept in", "SQLite file", translate=True),
                 SettingRow(store, "File", str(metadata.sqlite_path))]

    # 303o: settings before 303o, read for one more version.
    for old, new in getattr(storage, "old_names", ()) or ():
        rows.append(SettingRow(OLD_SETTINGS, old, new, warning=OLD_SETTING_WARNING))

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
    # 303v: a package loaded only when used, that is not installed.
    for package in missing_packages():
        rows.append(SettingRow("Packages", package, "not installed", translate=True,
                               warning=MISSING_PACKAGE_WARNING))
    return tuple(rows)


# 303v: packages loaded only when used, checked at start-up without loading
# them, so a missing one is known at once rather than when a run gets there.
LAZY_PACKAGES = ("lexicalrichness", "textblob", "nltk")
MISSING_PACKAGE_WARNING = ("Runs log a warning instead of the text statistics (words, terms "
                           "and type-token ratio). Install the packages in requirements.txt.")


def missing_packages() -> tuple[str, ...]:
    """303v: the packages in LAZY_PACKAGES that Python cannot find. Looking a
    package up does not import it."""
    from importlib.util import find_spec
    missing = []
    for package in LAZY_PACKAGES:
        try:
            if find_spec(package) is None:
                missing.append(package)
        except (ImportError, ValueError):
            missing.append(package)
    return tuple(missing)
