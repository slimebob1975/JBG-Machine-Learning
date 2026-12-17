"""Dark Numbers per category, weighted together (revision 303w).

Asked 2026-12-12: a dataset that covers several categories (such as 24 funds)
gets one common Dark Number set from the common model. With "Compute a
weighted average by stratifying over" set to a categorical column, the Dark
Numbers are also computed for each category on its own: two temporary models
of the same pipeline, with the common run's hyperparameters, are trained on
the category's rows (the cross-trained one on its rows of the common training
part, the retrained one on all its rows), and the four estimates are computed
from them as for the common model. The temporary models are not saved.

Each category is weighted by its share of the rows. A category whose estimate
is undefined is left out of that estimate's average, and the weights of the
others are renormalised.

303x (asked 2026-12-14): a category is left out of the whole weighted average,
with weight 0 % and the reason in its fold, when it has too few known positives
for the correction folds (``min_positives``: every fold needs enough relabelled
rows to measure a 5 % rediscovery, and as many unseen positives), or when a
model's ``c`` could not be estimated directly or rests on a rediscovery below
5 % (``c_problem``). Too few positives are found before any model is trained. A summed value is the sum of the categories' values
(their spreads added as variances); an average value is weighted like D.

The result is one JSON file next to the Dark Number CSV files. Category names
are data: they stay in the run's own folder, served only to its owner, and are
never written to the run log or the metadata database.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

SCHEMA_VERSION = 1
FILE_PREFIX = "dark_number_strata_"     # not "dark_numbers_": that prefix is the main table's
MAX_STRATA = 200
# Why a category has no result. The interface turns these into texts.
REASONS = ("no_target", "one_class", "failed", "few_positives", "c_not_estimable",
           "low_rediscovery")
# 303x: the rediscovery below which c is statistically unstable; the same level
# as JBGHandler.DARK_NUMBER_LOW_RECOVERY_WARNING_THRESHOLD (a test keeps them equal).
REDISCOVERY_MIN = 0.05
TEST_PART_SOURCE = "not applied (test part)"
INTERVAL_LABELS = ("D_cv_test", "D_cv_full", "D_re_full", "D_comb")


def stratum_groups(labels) -> list:
    """The categories of ``labels`` (a Series aligned to the rows), in the order
    of their names, each with the index of its rows. Rows without a category
    form no category of their own."""
    import pandas as pd
    texts = labels.astype(object).where(pd.notna(labels), None)
    groups = {}
    for index, value in zip(texts.index, texts):
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        groups.setdefault(str(value).strip(), []).append(index)
    return [(name, groups[name]) for name in sorted(groups, key=lambda name: (name.lower(), name))]


def min_positives(flip_fraction: float, folds: int, rediscovery: float = REDISCOVERY_MIN) -> int:
    """303x: the known positives a category's training part needs for its
    correction folds. In each of the ``folds`` folds the model is trained on
    (folds - 1) / folds of the positives, ``flip_fraction`` of which are
    relabelled, and the remaining 1 / folds are unseen. Both must hold at least
    1 / rediscovery rows (20 at 5 %), so that one rediscovered row is at most the
    level where c becomes unstable."""
    per_fold = math.ceil(1.0 / rediscovery - 1e-9)
    if not 0 < flip_fraction < 1 or folds < 2:
        return per_fold * max(folds, 1)
    relabelled = math.ceil(per_fold * folds / (flip_fraction * (folds - 1)) - 1e-9)
    return max(relabelled, per_fold * folds)


def c_problem(records: list):
    """303x: why a category's c cannot be used, or None. Each model's c (not
    the test part, which uses none) must be estimated directly, with a mean
    rediscovery of at least REDISCOVERY_MIN (the in-sample c is 1 / rediscovery),
    304a: or at least an upper 90 % limit of it that reaches REDISCOVERY_MIN.
    Returns (reason, details)."""
    for row in records or []:
        source = str(row.get("corr_source") or "")
        if source == TEST_PART_SOURCE:
            continue
        model = str(row.get("corr_model") or "")
        if source != "direct" or str(row.get("corr_quality") or "") == "not_estimable":
            return "c_not_estimable", {"model": model}
        in_sample = _number(row.get("corr_in_sample"))
        if in_sample is None or in_sample <= 0:
            continue
        rediscovery = 1.0 / in_sample
        # 304a (agreed 2026-12-17): left out only when clearly below 5 %, that
        # is when the upper 90 % limit over the folds is below it too. Runs
        # before 304a have no limit and keep the plain comparison.
        high = _number(row.get("corr_rediscovery_high"))
        if (high if high is not None else rediscovery) < REDISCOVERY_MIN:
            return "low_rediscovery", {"model": model, "rediscovery": rediscovery,
                                       "rediscovery_high": high}
    return None


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def table_records(frame) -> list:
    """A category's Dark Number table as JSON-safe records."""
    records = []
    for row in frame.to_dict(orient="records"):
        clean = {}
        for key, value in row.items():
            if isinstance(value, float) and not math.isfinite(value):
                value = None
            elif hasattr(value, "item"):                     # numpy scalars
                value = value.item()
                if isinstance(value, float) and not math.isfinite(value):
                    value = None
            clean[str(key)] = value
        records.append(clean)
    return records


def matrix_records(frame):
    """303y: a category's confusion matrices in the shape the run's matrix CSV
    is read in (JBGRunResults.detail): the actual class first (an unnamed
    column), then the estimate ("Model type"), then one column per predicted
    class. None when there is no matrix."""
    if frame is None or getattr(frame, "empty", True):
        return None
    rows = []
    for actual, values in zip(frame.index, frame.itertuples(index=False)):
        row = [str(actual)]
        for value in values:
            if hasattr(value, "item"):
                value = value.item()
            row.append("" if value is None or (isinstance(value, float) and not math.isfinite(value))
                       else value)
        rows.append(row)
    return {"columns": [""] + [str(column) for column in frame.columns], "rows": rows}


def table_detail(records: list):
    """303y: a category's calculation table in the shape the run's Dark Number
    CSV is read in, so the Results tab shows it the same way. The alphas are
    written as the engine writes them in the CSV."""
    if not records:
        return None
    columns = list(records[0].keys())
    rows = []
    for record in records:
        row = []
        for column in columns:
            value = record.get(column)
            if column == "alphas" and isinstance(value, list):
                value = "[" + ", ".join(str(v) for v in value) + "]"
            row.append("N/A" if value is None else value)
        rows.append(row)
    return {"columns": columns, "rows": rows, "total_rows": len(rows)}


def summary(records: list) -> list:
    """A category's estimates per target class, as the Results tab shows them."""
    if not records:
        return []
    import pandas as pd
    from JBGDarkNumberReporting import build_dark_number_intervals
    frame = pd.DataFrame(records)
    for column in ("Model type", "type", "target", "corr_source"):
        if column in frame:
            frame[column] = frame[column].map(lambda value: "" if value is None else str(value))
    return build_dark_number_intervals(frame)


def weighted(strata: list, value_method: str = "sum") -> list:
    """The weighted average over the categories, per target class and estimate,
    in the shape of ``summary``. Each category's weight is its share of the rows,
    renormalised over the categories where the estimate is defined."""
    keys, points = [], {}
    for stratum in strata:
        weight = _number(stratum.get("weight")) or 0.0
        for interval in stratum.get("summary") or []:
            key = (interval["formula"], interval["target"])
            if key not in points:
                keys.append(key)
                points[key] = {label: [] for label in INTERVAL_LABELS}
            for point in interval["points"]:
                if point["label"] in points[key]:
                    points[key][point["label"]].append((weight, point))
    result = []
    for formula, target in keys:
        made = []
        for label in INTERVAL_LABELS:
            found = points[(formula, target)][label]
            defined = [(w, p) for w, p in found if p.get("value") is not None and w > 0]
            point = {"label": label, "value": None, "source": "weighted", "reason": "",
                     "capped": any(p.get("capped") for _, p in defined),
                     "memorises": any(p.get("memorises") for _, p in defined),
                     "oof_quality": "", "strata": len(defined), "strata_total": len(strata),
                     "worth": None, "worth_sd": None, "worth_low": None, "worth_high": None}
            total = sum(w for w, _ in defined)
            if total > 0:
                point["value"] = sum(w * p["value"] for w, p in defined) / total
                point["covered"] = total
            else:
                point["reason"] = "undefined in every category"
            worths = [(w, p) for w, p in found if p.get("worth") is not None and w > 0]
            if worths:
                if value_method == "average":
                    share = sum(w for w, _ in worths)
                    mean = sum(w * p["worth"] for w, p in worths) / share
                    spread = [w / share * p["worth_sd"] for w, p in worths
                              if p.get("worth_sd") is not None]
                else:
                    mean = sum(p["worth"] for _, p in worths)
                    spread = [p["worth_sd"] for _, p in worths if p.get("worth_sd") is not None]
                sd = math.sqrt(sum(s * s for s in spread)) if spread else None
                point.update(worth=mean, worth_sd=sd,
                             worth_low=None if sd is None else mean - sd,
                             worth_high=None if sd is None else mean + sd,
                             worth_strata=len(worths))
            made.append(point)
        incomplete = [f"{p['label']}: {p['reason']}" for p in made if p["reason"]]
        inversions = [f"{a['label']} > {b['label']}" for a, b in zip(made, made[1:])
                      if a["value"] is not None and b["value"] is not None and a["value"] > b["value"]]
        result.append({"target": target, "formula": formula, "points": made,
                       "status": "incomplete" if incomplete else "broken" if inversions else "ordered",
                       "inversions": inversions, "incomplete": incomplete})
    return result


def scope_of(model_type: str):
    """303z: the estimate (D_cv_test, D_cv_full, D_re_full, D_comb) of a row of
    the engine's Dark Number table, as build_dark_number_intervals names it."""
    from JBGDarkNumberReporting import INTERVAL_SCOPES
    text = str(model_type or "")
    return next((scope for scope, prefix in INTERVAL_SCOPES if text.startswith(prefix)), None)


def _model_names(table):
    """Each row's estimate name: the engine writes it on the first row of a
    block only."""
    column = table["Model type"].astype(object)
    return column.where(column.map(lambda v: v is not None and str(v) != ""), None).ffill()


def with_weighted_d(table, weighted_intervals: list):
    """303z: a copy of the common Dark Number table whose D is the weighted
    average's, estimate by estimate, so the value can be found on all rows in
    the same way as the common value (JBGDarkNumberValue.add_values). An
    estimate without a weighted D gets none (and no value)."""
    import pandas as pd
    found = {(i["formula"], i["target"], p["label"]): p.get("value")
             for i in weighted_intervals for p in i["points"]}
    copy = table.copy()
    names = _model_names(copy) if "Model type" in copy else None
    shares = []
    for position in range(len(copy)):
        row = copy.iloc[position]
        key = (str(row.get("type")), str(row.get("target")),
               scope_of(names.iloc[position] if names is not None else ""))
        value = found.get(key)
        shares.append(float("nan") if value is None else float(value))
    copy["dark_number"] = pd.Series(shares, index=copy.index, dtype=float)
    return copy


def weighted_value_records(valued) -> list:
    """303z: the values found on all rows for the weighted Dark Numbers."""
    names = _model_names(valued)
    records = []
    for position in range(len(valued)):
        row = valued.iloc[position]
        records.append({"formula": str(row.get("type")), "target": str(row.get("target")),
                        "label": scope_of(names.iloc[position]),
                        "value": _number(row.get("value")), "value_sd": _number(row.get("value_sd")),
                        "value_how": str(row.get("value_how") or "")})
    return records


def strata_path(dark_numbers_csv) -> Path:
    """The strata file next to the Dark Number table (same run and time stamp)."""
    path = Path(dark_numbers_csv)
    name = path.name
    stamp = name[len("dark_numbers_"):] if name.startswith("dark_numbers_") else name
    return path.with_name(FILE_PREFIX + Path(stamp).stem + ".json")


def write(path, *, column: str, value_method: str, strata: list,
          weighted_values: list | None = None) -> Path:
    document = {"schema_version": SCHEMA_VERSION, "column": column,
                "weights": "rows", "value_method": value_method,
                # 303z: the weighted Dark Numbers' value on all rows (None: none found).
                "weighted_values": weighted_values,
                "strata": [{key: stratum.get(key) for key in
                            ("category", "rows", "weight", "status", "reason", "details",
                             "table", "matrix")}
                           for stratum in strata]}
    path = Path(path)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def read(folder: Path):
    """The run's strata, with each category's summary and the weighted average,
    or None when the run was not stratified."""
    folder = Path(folder)
    if not folder.is_dir():
        return None
    found = sorted(folder.glob(FILE_PREFIX + "*.json"), key=lambda p: (len(p.name), p.name))
    if not found:
        return None
    try:
        document = json.loads(found[0].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(document, dict) or not isinstance(document.get("strata"), list):
        return None
    strata = []
    for stratum in document["strata"]:
        if not isinstance(stratum, dict):
            continue
        entry = dict(stratum)
        # 303x: a category left out keeps its own numbers in its fold, at weight 0.
        entry["summary"] = (summary(stratum.get("table") or [])
                            if stratum.get("status") in ("ok", "excluded") else [])
        if stratum.get("status") != "ok":
            entry["weight"] = 0.0
        # 303y: the category's calculation table and confusion matrices, shown
        # in its fold (runs before 303y have no matrices).
        entry["calculations"] = table_detail(entry.pop("table", None) or [])
        matrix = entry.get("matrix")
        entry["matrix"] = matrix if isinstance(matrix, dict) and matrix.get("rows") else None
        strata.append(entry)
    used = sum(_number(s.get("weight")) or 0.0 for s in strata)
    for entry in strata:                         # the weight it has in the average
        entry["effective_weight"] = (_number(entry.get("weight")) or 0.0) / used if used else 0.0
    method = document.get("value_method") if document.get("value_method") in ("sum", "average") else "sum"
    average = weighted(strata, method)
    basis = "categories"
    values = document.get("weighted_values")
    if isinstance(values, list):
        # 303z (asked 2026-12-16): the value is found on ALL rows, as the common
        # value is, with the weighted D; not summed over the categories kept.
        basis = "all"
        found = {(v.get("formula"), v.get("target"), v.get("label")): v
                 for v in values if isinstance(v, dict)}
        for interval in average:
            for point in interval["points"]:
                entry = found.get((interval["formula"], interval["target"], point["label"])) or {}
                mean, sd = _number(entry.get("value")), _number(entry.get("value_sd"))
                point.update(worth=mean, worth_sd=sd, worth_how=entry.get("value_how") or "",
                             worth_low=None if mean is None or sd is None else mean - sd,
                             worth_high=None if mean is None or sd is None else mean + sd)
                point.pop("worth_strata", None)
    total_rows = sum(int(_number(s.get("rows")) or 0) for s in strata)
    for entry in strata:                         # 303z: the share of all the rows too
        entry["row_share"] = (int(_number(entry.get("rows")) or 0) / total_rows) if total_rows else 0.0
    return {"column": str(document.get("column") or ""), "value_method": method,
            "value_basis": basis, "strata": strata, "weighted": average,
            "with_result": sum(1 for s in strata if s.get("status") == "ok"),
            "left_out": sum(1 for s in strata if s.get("status") != "ok")}
