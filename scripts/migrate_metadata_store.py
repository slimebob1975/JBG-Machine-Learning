"""303b: copy projects, datasets, configurations, runs and models between stores.

Stop the JBG server first. Then, from the repository root:

    python scripts/migrate_metadata_store.py --to-sql            # compare only
    python scripts/migrate_metadata_store.py --to-sql --copy     # copy

--to-sql copies the local SQLite file to the SQL Server database that
JBG_SQL_HOST, JBG_METADATA_CATALOG and JBG_METADATA_SCHEMA in .env name (set
them first). --to-sqlite copies that SQL Server database to the local file
(empty JBG_METADATA_CATALOG in .env afterwards to use it). The JBG_METADATA_DB_*
names before 303o are still read. --sqlite PATH names another
file. The source is never changed. Without --copy nothing is written anywhere.
Model files, CSV files and run outputs stay where they are.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from JBGFastAPIServer import data_root, rebase  # noqa: E402
from JBGMetadataStore import (MetadataStoreSettings, MetadataUnavailable,  # noqa: E402
                              metadata_store_settings)
from JBGMetadataTransfer import describe, transfer  # noqa: E402


def stores(direction: str, sqlite: str | None, environment: dict | None = None):
    configured = metadata_store_settings(environment=environment)
    file = Path(sqlite) if sqlite else rebase(configured.sqlite_path, data_root(environment))
    local = MetadataStoreSettings(sqlite_path=file)
    if configured.problem:                                              # 303o
        raise SystemExit(str(MetadataUnavailable("settings", configured.database,
                                                 configured.schema, configured.problem)))
    if not configured.uses_sql_server:
        raise SystemExit("Set JBG_SQL_HOST and JBG_METADATA_CATALOG (and JBG_METADATA_SCHEMA) "
                         "in .env to the SQL Server database first.")
    sql = dataclasses.replace(configured)
    return (local, sql) if direction == "to-sql" else (sql, local)


def main(argv=None, environment: dict | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    direction = parser.add_mutually_exclusive_group(required=True)
    direction.add_argument("--to-sql", action="store_const", const="to-sql", dest="direction")
    direction.add_argument("--to-sqlite", action="store_const", const="to-sqlite", dest="direction")
    parser.add_argument("--sqlite", help="the local file (default: the server's own)")
    parser.add_argument("--copy", action="store_true", help="copy (default: compare only)")
    args = parser.parse_args(argv)
    source, target = stores(args.direction, args.sqlite, environment)
    print(f"From: {describe(source)}")
    print(f"To:   {describe(target)}")
    try:
        report = transfer(source, target, copy=args.copy)
    except ValueError as error:
        print(f"Not copied: {error}.")
        return 1
    except MetadataUnavailable as error:   # its text names no connection details
        print(f"Not copied: {error}")
        return 2
    except Exception as error:      # the type only: driver messages can echo connection details
        print(f"Not copied: {type(error).__name__}. Nothing was changed in the target.")
        return 2
    print(f"\n{'table':<30}{'source':>10}{'target':>10}{'same ID':>10}")
    for row in report.counts:
        target_rows = "-" if row.target is None else row.target
        print(f"{row.name:<30}{row.source:>10}{target_rows:>10}{row.collisions:>10}")
    for note in report.notes:
        print(note)
    if report.copied:
        print("\nCopied. Point .env at the target and start the server.")
        return 0
    problems = []
    if report.running:
        problems.append(f"{report.running} run(s) still running")
    if report.collisions:
        problems.append(f"{report.collisions} row(s) with IDs already in the target")
    if problems:
        print("\nCannot copy yet: " + ", ".join(problems) + ".")
        return 1
    print("\nNothing written. Stop the server and add --copy to copy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
