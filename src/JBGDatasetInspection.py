"""Validate and preview project datasets, the same way for SQL and CSV (289a).

Agreed 2026-11-05: one check list with the same codes and fixed texts for both
sources, so the Dataset tab can show them identically; optionally with the
column roles of a chosen configuration. The preview shows columns, row count
and the first 50 rows. Values go to the owner's browser only: they are never
stored, logged or cached here. SQL access uses the user's own sign-in for the
server (288b); every column name in a query is first checked against the
table's real columns and quoted.
"""
from __future__ import annotations

import csv
import datetime
import decimal
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from JBGApplicationContracts import DataSourceKind
from JBGDatasets import DatasetRepository, DatasetRole, DatasetValidationState

PREVIEW_ROWS = 50
CLASS_LIMIT = 30            # the CSV structure check's default class cardinality limit
NUMERIC_SQL_TYPES = frozenset({"bigint", "int", "smallint", "tinyint", "bit", "decimal",
                               "numeric", "money", "smallmoney", "float", "real"})

CHECKS = (
    ("source_reachable", "The data source can be reached.", "The data source could not be reached."),
    ("source_readable", "The data could be read.", "The data could not be read."),
    ("has_rows", "The dataset contains rows.", "The dataset contains no rows."),
    ("id_column", "The ID column exists and is unique.",
     # 298i: in SQL also a whole-number type (the same check list for CSV and SQL).
     "The ID column is missing, has empty values or repeats values, or is not a whole-number "
     "column in an SQL table."),
    ("class_column", "The class column exists and has between 2 and 30 classes.",
     "The class column is missing, is the ID column or does not have between 2 and 30 classes."),
    ("feature_columns", "The feature columns exist and do not overlap with ID or class.",
     "A feature column is missing, repeated, or is the ID or class column."),
    ("feature_types", "Numeric feature columns contain numbers only.",
     "A numeric feature column contains values that are not numbers."),
)
ROLE_CHECKS = ("id_column", "class_column", "feature_columns", "feature_types")
# 303q (asked 2026-12-07): what exactly is wrong, under a failed check.
CHECK_ERROR = ("This check could not be completed: SQL Server or the file returned an error. "
               "The server log has the details.")
CLASS_NONE = "No class column is chosen."
CLASS_NOT_FOUND = "The column {column} is not in the dataset."
CLASS_IS_ID = "The class column {column} is also the ID column."
CLASS_COUNT = "The class column {column} has {count} classes."
FEATURES_NOT_FOUND = "Not in the dataset: {columns}."
FEATURES_OVERLAP = "Also the ID or class column: {columns}."
FEATURES_REPEATED = "Given more than once: {columns}."
FEATURES_NONE = "No feature columns are chosen."
# 298h: listed only when the dataset has date features.
DATE_CHECK = ("date_types", "Date feature columns contain dates (YYYY-MM-DD).",
              "A date feature column contains values that are not dates (YYYY-MM-DD).")
# 293a: prediction datasets are checked against the active training dataset.
COMPATIBILITY_CHECK = ("compatible_structure",
                       "The columns are compatible with the training dataset.",
                       "Columns of the training dataset are missing or have another kind.")


# 289b (agreed 2026-11-05): exact up to EXACT_LIMIT rows; above it SQL tables
# are sampled with TABLESAMPLE to about SAMPLE_TARGET rows and the result is
# marked as estimated. Views cannot be sampled and are computed exactly. Every
# profile query has a time limit.
EXACT_LIMIT = 1_000_000
SAMPLE_TARGET = 100_000
QUERY_SECONDS = 60
MAX_CLASSES = 100
_TEXT_SQL_TYPES = frozenset({"char", "nchar", "varchar", "nvarchar", "text", "ntext"})
# 298h: date columns. SQL: these types (datetimeoffset and time are not
# dates the converter reads); CSV: every value an ISO date, as the converter
# (JBGTransformers._parse_dates) reads them.
DATE_SQL_TYPES = frozenset({"date", "datetime", "datetime2", "smalldatetime"})
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?$")


def _all_dates(values) -> bool:
    present = [v for v in values if v]
    return bool(present) and all(ISO_DATE.match(v) for v in present)
_NO_DISTINCT_SQL_TYPES = frozenset({"image", "binary", "varbinary", "xml", "geography",
                                    "geometry", "hierarchyid", "sql_variant", "timestamp",
                                    "rowversion"})


class DatasetUnreadable(ValueError):
    """The preview could not be read (fixed message)."""


class DatasetTooLarge(ValueError):
    """A profile query exceeded its time limit (fixed message)."""


class ColumnUnavailable(LookupError):
    """The requested column does not exist in the dataset."""


def _quote(name: str) -> str:
    return "[" + str(name).replace("]", "]]") + "]"


def _table(catalog: str, table: str) -> str:
    return ".".join(_quote(part) for part in [catalog, *str(table).split(".")])


def _json_value(value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return None                      # binary data is not previewed
    return str(value)


class _CSVFacts:
    def __init__(self, schema, path: Path, csv_format: dict):
        self.columns = list(schema.columns)
        self.rows = schema.rows
        self._schema = schema
        self._path, self._format = path, csv_format

    def id_unique(self, column):
        return column in self._schema.unique_id_candidates

    def class_ok(self, column):
        return column in self._schema.class_candidates

    def class_count(self, column):
        """303q: distinct non-empty values, for the message of a failed check."""
        index = self.columns.index(column)
        return len({row[index].strip() for row in self._all_rows()
                    if index < len(row) and row[index].strip()})

    def numeric_ok(self, column):
        return column not in self._schema.text_feature_candidates

    def date_ok(self, column):
        index = self.columns.index(column)
        return _all_dates([row[index].strip() if index < len(row) else "" for row in self._all_rows()])

    def column_types(self):
        return [{"name": c, "type": "text" if c in self._schema.text_feature_candidates
                 else "number"} for c in self.columns]

    def kinds(self):
        return {c["name"]: c["type"] for c in self.column_types()}

    def first_rows(self):
        with self._path.open("r", encoding=self._format["encoding"], newline="") as stream:
            reader = csv.reader(stream, delimiter=self._format["delimiter"])
            next(reader, None)
            return [list(row) for _, row in zip(range(PREVIEW_ROWS), reader)]

    def _all_rows(self):
        # Uploads are at most 25 MB: always exact.
        with self._path.open("r", encoding=self._format["encoding"], newline="") as stream:
            reader = csv.reader(stream, delimiter=self._format["delimiter"])
            next(reader, None)
            return [row for row in reader]

    def basis(self):
        return {"method": "exact", "total_rows": self.rows, "rows_used": self.rows}

    def profile(self):
        rows, result = self._all_rows(), []
        for index, column in enumerate(self.columns):
            values = [row[index].strip() if index < len(row) else "" for row in rows]
            present = [v for v in values if v]
            text = column in self._schema.text_feature_candidates
            result.append({"name": column, "type": "text" if text else "number",
                           "missing": len(values) - len(present),
                           "distinct": len(set(present)),
                           "date": text and _all_dates(present)})                # 298h
        return result

    def classes(self, column):
        index = self.columns.index(column)
        counts = {}
        for row in self._all_rows():
            value = row[index].strip() if index < len(row) else ""
            counts[value] = counts.get(value, 0) + 1
        missing = counts.pop("", 0)
        ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        return ordered, missing


    def sample_frame(self, columns, size, sampling, class_column):
        """301d: up to ``size`` rows of ``columns`` (uploads are small: exact)."""
        import pandas as pd
        from JBGDatasetVisualisation import draw_sample
        indexes = [self.columns.index(c) for c in columns]
        rows = [[(row[i].strip() if i < len(row) else "") or None for i in indexes]
                for row in self._all_rows()]
        return draw_sample(pd.DataFrame(rows, columns=columns), size, sampling, class_column)


def _log_check_error(code, error):
    """303q: a validation check that could not be completed, in the server log.
    The error text may hold SQL and column names: only with sensitive logging."""
    import logging
    from JBGLogPrivacy import sensitive_log_data_enabled
    text = f": {error}" if sensitive_log_data_enabled() else (
        " (set JBG_LOG_SENSITIVE_DATA=1 for the error text)")
    logging.getLogger("jbg.validation").warning(
        "Dataset validation check %s could not be completed: %s%s",
        code, type(error).__name__, text)


class _SQLFacts:
    def __init__(self, layer, catalog: str, table: str):
        self._layer, self._catalog, self._table = layer, catalog, table
        self._types = layer.get_table_columns(catalog, table)
        self._class_counts = {}                                           # 303q
        self.columns = list(self._types)
        self.rows = layer.count_data_rows(catalog, table) if self.columns else 0

    def id_unique(self, column):
        stats = self._layer.get_column_uniqueness_stats(self._catalog, self._table, column)
        return stats["total"] > 0 and stats["nonnull"] == stats["total"] == stats["distinct"]

    def class_count(self, column):
        if column not in self._class_counts:
            self._class_counts[column] = self._layer.get_column_cardinalities(
                self._catalog, self._table, [column])[column]
        return self._class_counts[column]

    def class_ok(self, column):
        return 2 <= self.class_count(column) <= CLASS_LIMIT

    def numeric_ok(self, column):
        return str(self._types.get(column, "")).lower() in NUMERIC_SQL_TYPES

    def date_ok(self, column):
        return str(self._types.get(column, "")).lower() in DATE_SQL_TYPES

    def id_type_ok(self, column):
        from JBGDatasetRoles import INTEGER_SQL_TYPES
        return str(self._types.get(column, "")).lower() in INTEGER_SQL_TYPES

    def column_types(self):
        return [{"name": c, "type": str(t)} for c, t in self._types.items()]

    def kinds(self):
        return {c: "number" if str(t).lower() in NUMERIC_SQL_TYPES else "text"
                for c, t in self._types.items()}

    def first_rows(self):
        columns = ", ".join(_quote(c) for c in self.columns)       # real columns only
        query = f"SELECT TOP({PREVIEW_ROWS}) {columns} FROM {_table(self._catalog, self._table)}"
        return [list(row) for row in self._layer.get_data_list_from_query(query)]

    def _query(self, sql: str) -> list:
        """Run ``sql`` with a time limit, through the existing SQL helper."""
        helper = self._layer.get_connection()
        try:
            helper.Connection = helper.connect()
            helper.Connection.timeout = QUERY_SECONDS      # pyodbc query time limit
            return helper.get_data_from_query(sql)
        except Exception as error:
            helper.disconnect()
            if "HYT00" in str(error) or "timeout" in str(error).lower():
                raise DatasetTooLarge("the table is too large for a quick profile") from None
            raise

    def _is_view(self) -> bool:
        schema, name = self._table.split(".")
        literal = lambda text: "N'" + text.replace("'", "''") + "'"
        rows = self._query(f"SELECT TABLE_TYPE FROM {_quote(self._catalog)}.INFORMATION_SCHEMA.TABLES "
                           f"WHERE TABLE_SCHEMA = {literal(schema)} AND TABLE_NAME = {literal(name)}")
        return bool(rows) and str(rows[0][0]).upper() == "VIEW"

    def basis(self):
        if self.rows <= EXACT_LIMIT or self._is_view():
            self._sample = ""
            return {"method": "exact", "total_rows": self.rows}
        percent = max(0.0001, min(100.0, 100.0 * SAMPLE_TARGET / self.rows))
        self._sample = f" TABLESAMPLE SYSTEM ({percent:.4f} PERCENT)"
        return {"method": "tablesample", "total_rows": self.rows, "percent": round(percent, 4)}

    def _source(self):
        return _table(self._catalog, self._table) + getattr(self, "_sample", "")

    def _expressions(self, column):
        kind = str(self._types.get(column, "")).lower()
        quoted = _quote(column)
        value = f"CONVERT(NVARCHAR(4000), {quoted})" if kind in _TEXT_SQL_TYPES else quoted
        missing = (f"{quoted} IS NULL OR {value} = N''" if kind in _TEXT_SQL_TYPES
                   else f"{quoted} IS NULL")
        distinct = None if kind in _NO_DISTINCT_SQL_TYPES else value
        return value, missing, distinct

    def profile(self):
        parts = ["COUNT(*)"]
        for column in self.columns:
            _, missing, distinct = self._expressions(column)
            parts.append(f"SUM(CASE WHEN {missing} THEN 1 ELSE 0 END)")
            parts.append(f"COUNT(DISTINCT {distinct})" if distinct else "NULL")
        row = self._query(f"SELECT {', '.join(parts)} FROM {self._source()}")[0]
        self.rows_used = int(row[0])
        return [{"name": column, "type": str(self._types[column]),
                 "missing": int(row[1 + 2 * i] or 0),
                 "distinct": None if row[2 + 2 * i] is None else int(row[2 + 2 * i]),
                 "date": str(self._types[column]).lower() in DATE_SQL_TYPES}        # 298h
                for i, column in enumerate(self.columns)]

    def classes(self, column):
        value, missing, _ = self._expressions(column)
        totals = self._query(f"SELECT COUNT(*), SUM(CASE WHEN {missing} THEN 1 ELSE 0 END) "
                             f"FROM {self._source()}")[0]
        self.rows_used = int(totals[0])
        rows = self._query(f"SELECT TOP({MAX_CLASSES + 1}) {value} AS class_value, COUNT(*) AS n "
                           f"FROM {self._source()} WHERE NOT ({missing}) "
                           f"GROUP BY {value} ORDER BY COUNT(*) DESC, {value}")
        return [(str(r[0]), int(r[1])) for r in rows], int(totals[1] or 0)


def _sql_sample(facts, columns, size, sampling, class_column):
    """301d: up to ``size`` rows of ``columns`` from an SQL table: the first
    rows, a random sample (ORDER BY NEWID()), or a random sample with the same
    share of each class (a row number per class, in one query). Within the
    usual query time limit."""
    import pandas as pd
    from JBGDatasetVisualisation import SEED, draw_sample
    listed = ", ".join(_quote(c) for c in columns)
    source = _table(facts._catalog, facts._table)
    if sampling == "first":
        query = f"SELECT TOP({int(size)}) {listed} FROM {source}"
    elif sampling == "random" or not class_column:
        query = f"SELECT TOP({int(size)}) {listed} FROM {source} ORDER BY NEWID()"
    else:
        fraction = min(1.0, int(size) / max(1, facts.rows))
        group = _quote(class_column)
        query = (f"SELECT {listed} FROM (SELECT {listed}, "
                 f"ROW_NUMBER() OVER (PARTITION BY {group} ORDER BY NEWID()) AS jbg_row, "
                 f"COUNT(*) OVER (PARTITION BY {group}) AS jbg_count FROM {source}) AS jbg_sample "
                 f"WHERE jbg_row <= CEILING(jbg_count * {fraction:.8f})")
    rows = [[_json_value(value) for value in row] for row in facts._query(query)]
    frame = pd.DataFrame(rows, columns=columns)
    # The query's sample may round up by a row per class: trim to the size.
    return draw_sample(frame, int(size), "random" if sampling != "first" else "first",
                       class_column, SEED)


class _QuietLogger:
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


class DatasetInspectionService:
    def __init__(self, datasets: DatasetRepository, projects, configurations, *,
                 sessions=None, sql_server=None, csv_root=None) -> None:
        from JBGProjectStorage import DEFAULT_CSV_ROOT
        self._datasets = datasets
        self._projects = projects
        self._configurations = configurations
        self._sessions = sessions
        self._sql_server = sql_server
        self._csv_root = Path(csv_root) if csv_root is not None else DEFAULT_CSV_ROOT

    def _dataset(self, owner, project_id, dataset_id):
        project = self._projects.require(owner, project_id)
        try:
            return project, self._datasets.get_owned(owner, project_id, dataset_id)
        except KeyError:
            from JBGDatasetService import DatasetUnavailable
            raise DatasetUnavailable("dataset unavailable") from None

    # --- Reading the source ---------------------------------------------------------

    def _with_facts(self, principal, project, dataset, action, reached=lambda: None):
        """Run ``action(facts)`` on the dataset's source; facts never outlive it.

        ``reached`` is called as soon as the source itself was reached (file
        found / connection opened), before anything is read from it.
        """
        if dataset.source is DataSourceKind.CSV:
            from CSVColumnSchema import inspect_csv_columns
            from JBGProjectStorage import csv_upload_format, project_csv_storage
            repository, scope = project_csv_storage(project.project_id, root=self._csv_root)
            csv_format = csv_upload_format(repository, scope, dataset.registration_id)
            with tempfile.TemporaryDirectory(prefix="jbg_inspect_") as folder:
                path = Path(folder) / "data.csv"
                with repository.open_artifact(scope, dataset.registration_id) as source, \
                        path.open("wb") as target:
                    shutil.copyfileobj(source, target)
                reached()
                schema = inspect_csv_columns(path, delimiter=csv_format["delimiter"],
                                             encoding=csv_format["encoding"])
                return action(_CSVFacts(schema, path, csv_format))
        if self._sql_server is None or not self._sql_server.configured or self._sessions is None:
            from JBGProjectRuns import RunRequestRefused
            raise RunRequestRefused("no SQL Server is configured on this server")
        config = self._sql_server.probe_config()
        config.connection.data_catalog = dataset.catalog
        config.connection.data_table = dataset.table
        # PermissionError("SQL sign-in required") without the user's sign-in.
        layer = self._sessions.data_layer_for(principal, config, _QuietLogger())
        reached()
        return action(_SQLFacts(layer, dataset.catalog, dataset.table))

    # --- Validation -----------------------------------------------------------------

    # --- SQL catalogs and tables for the Dataset tab's lists (293a) --------------------

    def _server_layer(self, principal, catalog: str | None = None):
        if self._sql_server is None or not self._sql_server.configured or self._sessions is None:
            from JBGProjectRuns import RunRequestRefused
            raise RunRequestRefused("no SQL Server is configured on this server")
        config = self._sql_server.probe_config()
        if catalog is not None:
            from JBGDatasets import _plain_sql_names
            _plain_sql_names(catalog, "schema.table")         # the catalog must be plain
            config.connection.data_catalog = catalog
        # PermissionError("SQL sign-in required") without the user's sign-in.
        return self._sessions.data_layer_for(principal, config, _QuietLogger())

    def sql_catalogs(self, principal) -> dict:
        """Catalogs the user's login can open, and the server's default catalog."""
        layer = self._server_layer(principal)
        catalogs = [name for name in layer.get_catalogs_as_options() if name]
        return {"catalogs": catalogs, "default": self._sql_server.probe_catalog or None}

    def sql_tables(self, principal, catalog: str) -> dict:
        """Tables (schema.table) of ``catalog`` that the user's login can see."""
        layer = self._server_layer(principal, catalog)
        tables = [name for name in layer.get_tables_as_options() if name]
        # 303o: tables in JBG_SOURCE_SCHEMA first, so the first is suggested.
        schema = (getattr(self._sql_server, "source_schema", "") or "").strip().lower()
        if schema:
            tables.sort(key=lambda name: not name.lower().startswith(schema + "."))
        return {"catalog": catalog, "tables": tables}

    def table_choices(self, principal, project_id: str, catalog: str, role: str) -> dict:
        """293b: the catalog's tables for the Dataset tab. For a prediction dataset
        only tables compatible with the active training dataset are offered; all
        tables' columns come from one INFORMATION_SCHEMA query."""
        from JBGDatasetRoles import IncompatibleDataset, check_compatible
        tables = self.sql_tables(principal, catalog)["tables"]
        owner = principal.principal_key
        project = self._projects.require(owner, project_id)
        if role != DatasetRole.PREDICTION.value:
            return {"tables": tables, "filtered": False}
        training, roles = self._active_training(owner, project_id)
        if training is None:
            return {"tables": tables, "filtered": False}
        training_kinds = self.kinds(principal, project, training)
        layer = self._server_layer(principal, catalog)
        rows = layer.get_data_list_from_query(
            f"SELECT TABLE_SCHEMA, TABLE_NAME, COLUMN_NAME, DATA_TYPE "
            f"FROM {_quote(catalog)}.INFORMATION_SCHEMA.COLUMNS")
        columns = {}
        for schema, table, column, data_type in rows:
            kind = "number" if str(data_type).lower() in NUMERIC_SQL_TYPES else "text"
            columns.setdefault(f"{schema}.{table}", {})[column] = kind
        compatible = []
        for name in tables:
            try:
                check_compatible(roles, training_kinds, columns.get(name, {}))
                compatible.append(name)
            except IncompatibleDataset:
                continue
        return {"tables": compatible, "filtered": True}

    # --- Roles and compatibility (293a) -----------------------------------------------

    def _active_training(self, owner, project_id, excluding=None):
        """The project's active training dataset and its roles, if both exist."""
        for item in self._datasets.list_for_project(owner, project_id):
            if item.active_training and item.dataset_id != excluding:
                roles = self._datasets.get_roles(owner, project_id, item.dataset_id)
                return (item, roles) if roles is not None else (None, None)
        return None, None

    def kinds(self, principal, project, dataset) -> dict:
        return self._with_facts(principal, project, dataset, lambda facts: facts.kinds())

    def check_candidate(self, principal, project_id: str, candidate) -> None:
        """Before registering a prediction dataset: it must be compatible with the
        active training dataset (when that has roles). Raises IncompatibleDataset."""
        from JBGDatasetRoles import check_compatible
        owner = principal.principal_key
        project = self._projects.require(owner, project_id)
        training, roles = self._active_training(owner, project_id)
        if training is None:
            return
        check_compatible(roles, self.kinds(principal, project, training),
                         self.kinds(principal, project, candidate))

    def get_roles(self, principal, project_id: str, dataset_id: str):
        owner = principal.principal_key
        self._dataset(owner, project_id, dataset_id)
        return self._datasets.get_roles(owner, project_id, dataset_id)

    def set_roles(self, principal, project_id: str, dataset_id: str, mapping,
                  categorical_limit: int = 30):
        """Check the roles against the dataset's real columns, then store them."""
        from JBGDatasetRoles import DatasetRoles
        owner = principal.principal_key
        project, dataset = self._dataset(owner, project_id, dataset_id)
        if dataset.role is DatasetRole.PREDICTION:
            raise ValueError("prediction datasets use the roles of the training dataset")
        roles = DatasetRoles.from_mapping(mapping, categorical_limit)
        columns = self._with_facts(principal, project, dataset, lambda facts: list(facts.columns))
        roles.check(columns, require_class=True)
        return self._datasets.set_roles(owner, project_id, dataset_id, roles)

    # --- Validation -----------------------------------------------------------------

    def validate(self, principal, project_id: str, dataset_id: str) -> dict:
        """The same check list for SQL and CSV. Training and mixed datasets are
        checked with their own roles (if set); prediction datasets against the
        active training dataset."""
        from JBGDatasetRoles import IncompatibleDataset, check_compatible
        owner = principal.principal_key
        project, dataset = self._dataset(owner, project_id, dataset_id)
        roles, compatibility = None, None
        is_sql = str(getattr(dataset.source, "value", dataset.source)) == "sql"     # 298i
        if dataset.role is DatasetRole.PREDICTION:
            training, training_roles = self._active_training(owner, project_id, dataset_id)
            if training is not None:
                try:
                    compatibility = (training_roles, self.kinds(principal, project, training))
                except (PermissionError, LookupError):
                    raise
                except Exception:
                    compatibility = (training_roles, None)
        else:
            stored = self._datasets.get_roles(owner, project_id, dataset_id)
            if stored is not None:
                text = stored.by_role("text") + stored.by_role("categorical")
                roles = {"id": stored.id_column, "class": stored.class_column,
                         "numeric": stored.by_role("numeric"), "text": text,
                         "date": stored.by_role("date")}

        outcome = {code: None for code, _, _ in CHECKS + (COMPATIBILITY_CHECK, DATE_CHECK)}
        details = {}                    # 303q: code -> (message, parameters) under the check

        def run_checks(facts):
            outcome["source_reachable"] = True              # the source answered
            outcome["source_readable"] = bool(facts.columns)
            if not facts.columns:
                return
            outcome["has_rows"] = facts.rows > 0
            if compatibility is not None and outcome["has_rows"]:
                training_roles, training_kinds = compatibility
                try:
                    if training_kinds is None:
                        raise IncompatibleDataset()
                    check_compatible(training_roles, training_kinds, facts.kinds())
                    outcome["compatible_structure"] = True
                except IncompatibleDataset:
                    outcome["compatible_structure"] = False
            if roles is None or not outcome["has_rows"]:
                return
            columns = set(facts.columns)
            outcome["id_column"] = (roles["id"] in columns and facts.id_unique(roles["id"])
                                    and (not is_sql or facts.id_type_ok(roles["id"])))
            known_class = roles["class"] in columns and roles["class"] != roles["id"]
            outcome["class_column"] = known_class and (
                dataset.role is DatasetRole.PREDICTION or facts.class_ok(roles["class"]))
            if not outcome["class_column"]:                                  # 303q
                column = roles["class"] or ""
                details["class_column"] = (
                    (CLASS_NONE, {}) if not column else
                    (CLASS_NOT_FOUND, {"column": column}) if column not in columns else
                    (CLASS_IS_ID, {"column": column}) if column == roles["id"] else
                    (CLASS_COUNT, {"column": column, "count": facts.class_count(column)}))
            features = roles["numeric"] + roles["text"] + roles["date"]
            outcome["feature_columns"] = bool(features) and len(set(features)) == len(features) \
                and all(c in columns and c not in (roles["id"], roles["class"]) for c in features)
            if not outcome["feature_columns"]:                               # 303q
                missing = [c for c in features if c not in columns]
                overlap = [c for c in features if c in (roles["id"], roles["class"])]
                repeated = sorted({c for c in features if features.count(c) > 1})
                details["feature_columns"] = (
                    (FEATURES_NONE, {}) if not features else
                    (FEATURES_NOT_FOUND, {"columns": ", ".join(missing)}) if missing else
                    (FEATURES_OVERLAP, {"columns": ", ".join(overlap)}) if overlap else
                    (FEATURES_REPEATED, {"columns": ", ".join(repeated)}))
            if outcome["feature_columns"]:
                outcome["feature_types"] = all(facts.numeric_ok(c) for c in roles["numeric"])
                if roles["date"]:
                    outcome["date_types"] = all(facts.date_ok(c) for c in roles["date"])

        state = {"reached": False}
        try:
            self._with_facts(principal, project, dataset, run_checks,
                             reached=lambda: state.update(reached=True))
        except (PermissionError, LookupError):
            raise
        except Exception as error:
            from JBGProjectRuns import RunRequestRefused
            if isinstance(error, RunRequestRefused):
                raise
            # The first check not yet answered failed. 303q: it says it could not
            # be completed (it said the column was wrong), and the server log
            # gets the error type, and its text when sensitive logging is on.
            outcome["source_reachable"] = state["reached"]
            if state["reached"]:
                for code, _, _ in CHECKS[1:]:
                    if outcome[code] is None:
                        outcome[code] = False
                        details[code] = (CHECK_ERROR, {})
                        _log_check_error(code, error)
                        break

        checks, valid = [], True
        shown = CHECKS[:3] + ((COMPATIBILITY_CHECK,) if compatibility is not None else ()) \
            + (CHECKS[3:] if roles is not None else ()) \
            + ((DATE_CHECK,) if roles is not None and roles["date"] else ())
        for code, passed_text, failed_text in shown:
            result = outcome[code]
            if result is None:
                checks.append({"code": code, "status": "skipped", "message": None})
                valid = False
            else:
                detail, parameters = details.get(code, (None, {})) if not result else (None, {})
                checks.append({"code": code, "status": "passed" if result else "failed",
                               "message": passed_text if result else failed_text,
                               "detail": detail, "detail_parameters": parameters})
                valid = valid and result
        state = DatasetValidationState.VALID if valid else DatasetValidationState.INVALID
        self._datasets.set_validation(owner, project_id, dataset_id, state)
        return {"dataset_id": dataset_id, "validation_state": state.value,
                "roles_checked": roles is not None,
                "compatibility_checked": compatibility is not None, "checks": checks}

    # --- Preview ----------------------------------------------------------------------

    def preview(self, principal, project_id: str, dataset_id: str) -> dict[str, Any]:
        owner = principal.principal_key
        project, dataset = self._dataset(owner, project_id, dataset_id)

        def read(facts):
            if not facts.columns:
                raise DatasetUnreadable("the dataset could not be read")
            rows = [[_json_value(value) for value in row] for row in facts.first_rows()]
            return {"dataset_id": dataset_id, "columns": facts.column_types(),
                    "row_count": facts.rows, "rows": rows}
        try:
            return self._with_facts(principal, project, dataset, read)
        except (PermissionError, LookupError, DatasetUnreadable):
            raise
        except Exception as error:
            from JBGProjectRuns import RunRequestRefused
            if isinstance(error, RunRequestRefused):
                raise
            raise DatasetUnreadable("the dataset could not be read") from None

    # --- Profile and class distribution (289b) -------------------------------------

    def _summary(self, principal, project_id, dataset_id, compute):
        owner = principal.principal_key
        project, dataset = self._dataset(owner, project_id, dataset_id)

        def run(facts):
            if not facts.columns:
                raise DatasetUnreadable("the dataset could not be read")
            basis = facts.basis()
            result = compute(facts)
            basis["rows_used"] = getattr(facts, "rows_used", basis.get("rows_used"))
            return basis, result
        try:
            return self._with_facts(principal, project, dataset, run)
        except (PermissionError, LookupError, DatasetUnreadable, DatasetTooLarge):
            raise
        except Exception as error:
            from JBGProjectRuns import RunRequestRefused
            if isinstance(error, RunRequestRefused):
                raise
            raise DatasetUnreadable("the dataset could not be read") from None

    def profile(self, principal, project_id: str, dataset_id: str) -> dict[str, Any]:
        basis, columns = self._summary(principal, project_id, dataset_id,
                                       lambda facts: facts.profile())
        used = basis.get("rows_used") or 0
        for column in columns:
            column["missing_share"] = round(column["missing"] / used, 6) if used else None
        return {"dataset_id": dataset_id, "basis": basis, "columns": columns}

    def fake_data_spec(self, principal, project_id: str, dataset_id: str) -> dict[str, Any]:
        """301o (asked 2026-11-26): a JSON specification for generating fake data
        (JBGFakeDataSpec). CSV files are read whole, SQL tables through a random
        sample of at most SAMPLE_TARGET rows, as the profile does for large ones."""
        from JBGFakeDataSpec import build_spec
        owner = principal.principal_key
        project, dataset = self._dataset(owner, project_id, dataset_id)
        roles = self._datasets.get_roles(owner, project_id, dataset_id)
        mapping = roles.as_mapping() if roles is not None else {}
        class_column = roles.class_column if roles is not None else None
        limit = getattr(roles, "categorical_limit", None) or 30

        def read(facts):
            columns = list(facts.columns)
            if isinstance(facts, _CSVFacts):
                return facts.sample_frame(columns, max(1, facts.rows), "first", None), facts.rows
            return (_sql_sample(facts, columns, min(SAMPLE_TARGET, max(1, facts.rows)),
                                "random", None), facts.rows)
        frame, total = self._with_facts(principal, project, dataset, read)
        return build_spec(frame, roles=mapping, class_column=class_column or None,
                          dataset_name=dataset.name, source=dataset.source.value,
                          rows_total=total, categorical_limit=int(limit))

    def visualisation(self, principal, project_id: str, dataset_id: str, *, method: str,
                      clusters: int, sample_size: int, sampling: str, outliers: str = "none",
                      outlier_share: float = 2.0, boundaries: bool = False) -> dict[str, Any]:
        """301d (asked 2026-11-24): a 2D picture of a sample of the dataset, from its
        column roles (numeric and categorical columns). Computed on request and
        kept for the same dataset, roles and settings."""
        from JBGDatasetVisualisation import VisualisationRefused, check_settings, visualise
        check_settings(method, clusters, sample_size, sampling, outliers, outlier_share)
        owner = principal.principal_key
        project, dataset = self._dataset(owner, project_id, dataset_id)
        roles = self._datasets.get_roles(owner, project_id, dataset_id)
        if roles is None or not (roles.by_role("numeric") or roles.by_role("categorical")):
            raise VisualisationRefused("roles")
        class_column = roles.class_column or None
        numeric, categorical = roles.by_role("numeric"), roles.by_role("categorical")
        shown = roles.by_role("text") + roles.by_role("date")          # 301j: hover only
        columns = list(dict.fromkeys([c for c in (roles.id_column, class_column) if c]
                                     + shown + numeric + categorical))
        key = (owner, dataset_id, str(getattr(dataset, "updated_at", "")), dataset.registration_id,
               tuple(columns), class_column, method, int(clusters), int(sample_size), sampling,
               outliers, float(outlier_share), bool(boundaries))                      # 301g
        cache = self.__dict__.setdefault("_pictures", {})
        if key in cache:
            return cache[key]

        def sample(facts):
            missing = [c for c in columns if c not in facts.columns]
            if missing:
                raise VisualisationRefused("columns")
            if isinstance(facts, _CSVFacts):
                return facts.sample_frame(columns, sample_size, sampling, class_column)
            return _sql_sample(facts, columns, sample_size, sampling, class_column)
        frame = self._with_facts(principal, project, dataset, sample)
        picture = visualise(frame, id_column=roles.id_column or None, class_column=class_column,
                            numeric=numeric, categorical=categorical, method=method,
                            clusters=int(clusters), outliers=outliers,
                            outlier_share=float(outlier_share), boundaries=bool(boundaries),
                            shown=shown)
        picture.update(dataset_id=dataset_id, sampling=sampling, sample_size=int(sample_size))
        if len(cache) >= 16:
            cache.pop(next(iter(cache)))
        cache[key] = picture
        return picture

    def class_distribution(self, principal, project_id: str, dataset_id: str,
                           column: str) -> dict[str, Any]:
        def compute(facts):
            if column not in facts.columns:
                raise ColumnUnavailable("column unavailable")
            return facts.classes(column)
        basis, (ordered, missing) = self._summary(principal, project_id, dataset_id, compute)
        used = basis.get("rows_used") or 0
        classes = [{"value": value, "count": count,
                    "share": round(count / used, 6) if used else None}
                   for value, count in ordered[:MAX_CLASSES]]
        return {"dataset_id": dataset_id, "column": column, "basis": basis,
                "classes": classes, "more_classes": len(ordered) > MAX_CLASSES,
                "missing": missing}
