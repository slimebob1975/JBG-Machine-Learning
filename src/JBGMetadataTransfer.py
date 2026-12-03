"""303b: copy the metadata store between the local SQLite file and SQL Server.

Projects, datasets, configurations, runs and models of every user are copied
row by row with the same IDs, in one transaction. The source is never changed
or deleted. Model files, CSV files and run outputs stay where they are: the
rows refer to them by keys, not by absolute paths. Run with the server
stopped, through ``scripts/migrate_metadata_store.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy import func, insert, select

from JBGMetadataStore import (MetadataStoreSettings, ensure_metadata_database,
                              open_configuration_repository, open_dataset_repository,
                              open_metadata_store, open_model_catalog, open_project_repository)

# (opener, table attribute, table name) in copy order: parents before children.
# Each table is taken from the repository that owns it.
TABLES = (
    (open_project_repository, "_projects", "jbg_projects"),
    (open_dataset_repository, "_datasets", "jbg_datasets"),
    (open_dataset_repository, "_roles", "jbg_dataset_roles"),
    (open_configuration_repository, "_configs", "jbg_configurations"),
    (open_configuration_repository, "_revisions", "jbg_configuration_revisions"),
    (open_metadata_store, "_jobs", "jbg_run_jobs"),
    (open_metadata_store, "_events", "jbg_run_events"),
    (open_metadata_store, "_hidden", "jbg_run_hidden"),
    (open_model_catalog, "_models", "jbg_models"),
)
# Run events get new IDs in the target (inserted in their old order), so they
# never collide with events already there.
RENUMBERED = {"jbg_run_events": "event_id"}
CHUNK = 500


@dataclass
class TableCount:
    name: str
    source: int
    target: int | None          # None: the table does not exist in the target yet
    collisions: int = 0


@dataclass
class TransferReport:
    counts: list[TableCount] = field(default_factory=list)
    running: int = 0
    copied: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def collisions(self) -> int:
        return sum(count.collisions for count in self.counts)


def describe(settings: MetadataStoreSettings) -> str:
    """Where a store is, without user names or passwords."""
    if settings.uses_sql_server:
        schema = f", schema {settings.schema}" if settings.schema else ""
        return f"SQL Server {settings.host}, database {settings.database}{schema}"
    return f"SQLite file {settings.sqlite_path}"


def _same_store(a: MetadataStoreSettings, b: MetadataStoreSettings) -> bool:
    if a.uses_sql_server != b.uses_sql_server:
        return False
    if a.uses_sql_server:
        key = lambda s: (s.host.strip().lower(), s.database.strip().lower(), s.table_schema or "")
        return key(a) == key(b)
    return a.sqlite_path.resolve() == b.sqlite_path.resolve()


def _open(settings: MetadataStoreSettings, *, create: bool):
    """Table objects and engines per table name, opened in the order of TABLES."""
    repositories, tables = {}, {}
    for opener, attribute, name in TABLES:
        if opener not in repositories:
            repositories[opener] = opener(settings, create_tables=create)
        repository = repositories[opener]
        tables[name] = (getattr(repository, attribute), repository._engine)
    return repositories, tables


def _close(repositories):
    for repository in repositories.values():
        close = getattr(repository, "close", None)
        if callable(close):
            close()
        engine = getattr(repository, "_engine", None)
        if engine is not None:
            engine.dispose()


def _exists(settings: MetadataStoreSettings) -> bool:
    if not settings.uses_sql_server:
        return settings.sqlite_path.is_file()
    from sqlalchemy import create_engine, text
    engine = create_engine(settings.url().set(database="master"))
    try:
        with engine.connect() as connection:
            return connection.execute(text("SELECT DB_ID(:name)"),
                                      {"name": settings.database}).scalar() is not None
    finally:
        engine.dispose()


def _count(table, engine) -> int | None:
    from sqlalchemy import inspect
    if not inspect(engine).has_table(table.name, schema=table.schema):
        return None
    with engine.connect() as connection:
        return connection.execute(select(func.count()).select_from(table)).scalar()


def _collisions(source, source_engine, target, target_engine) -> int:
    keys = list(source.primary_key.columns)
    if not keys or source.name in RENUMBERED:
        return 0
    with source_engine.connect() as connection:
        wanted = [tuple(row) for row in connection.execute(select(*keys))]
    found = 0
    target_keys = [target.c[column.name] for column in keys]
    with target_engine.connect() as connection:
        for start in range(0, len(wanted), CHUNK):
            chunk = wanted[start:start + CHUNK]
            if len(target_keys) == 1:
                condition = target_keys[0].in_([key[0] for key in chunk])
            else:
                from sqlalchemy import tuple_
                condition = tuple_(*target_keys).in_(chunk)
            found += connection.execute(select(func.count()).select_from(target)
                                        .where(condition)).scalar()
    return found


def transfer(source: MetadataStoreSettings, target: MetadataStoreSettings, *,
             copy: bool = False) -> TransferReport:
    """Compare both stores and, with ``copy``, copy every row from source to target.

    Refuses (ValueError) when source and target are the same store, the source
    does not exist, a run is still running, or an ID already exists in the
    target. Without ``copy`` nothing is created or written anywhere.
    """
    if _same_store(source, target):
        raise ValueError("the source and the target are the same store")
    if not _exists(source):
        raise ValueError(f"the source does not exist: {describe(source)}")
    report = TransferReport()
    source_repositories, source_tables = _open(source, create=False)
    target_repositories = {}
    try:
        jobs, jobs_engine = source_tables["jbg_run_jobs"]
        if _count(jobs, jobs_engine) is not None:
            with jobs_engine.connect() as connection:
                report.running = connection.execute(
                    select(func.count()).select_from(jobs)
                    .where(jobs.c.status == "running")).scalar()
        target_exists = _exists(target)
        if target_exists:
            target_repositories, target_tables = _open(target, create=False)
        for _, _, name in TABLES:
            table, engine = source_tables[name]
            row = TableCount(name, _count(table, engine) or 0, None)
            if target_exists:
                target_table, target_engine = target_tables[name]
                row.target = _count(target_table, target_engine)
                if row.target and row.source:
                    row.collisions = _collisions(table, engine, target_table, target_engine)
            report.counts.append(row)
        if not copy:
            return report
        if report.running:
            raise ValueError(f"{report.running} run(s) are still running in the source: "
                             "stop the server and let them finish or stop them first")
        if report.collisions:
            raise ValueError(f"{report.collisions} row(s) already exist in the target with the "
                             "same IDs: nothing was copied")
        report.notes += ensure_metadata_database(target)
        _close(target_repositories)
        target_repositories, target_tables = _open(target, create=True)
        engine = target_tables["jbg_projects"][1]
        with engine.begin() as connection:              # all or nothing
            for _, _, name in TABLES:
                table, source_engine = source_tables[name]
                if _count(table, source_engine) is None:
                    continue
                target_table = target_tables[name][0]
                skip = RENUMBERED.get(name)
                order = [table.c[skip]] if skip else list(table.primary_key.columns)
                with source_engine.connect() as reader:
                    rows = [dict(row._mapping) for row in
                            reader.execute(select(table).order_by(*order))]
                for row in rows:
                    if skip:
                        row.pop(skip, None)
                for start in range(0, len(rows), CHUNK):
                    connection.execute(insert(target_table), rows[start:start + CHUNK])
        for row in report.counts:
            table, target_engine = target_tables[row.name]
            after = _count(table, target_engine) or 0
            if after != (row.target or 0) + row.source:
                raise RuntimeError(f"{row.name}: expected {(row.target or 0) + row.source} rows "
                                   f"in the target after copying, found {after}")
        report.copied = True
        return report
    finally:
        _close(source_repositories)
        _close(target_repositories)
