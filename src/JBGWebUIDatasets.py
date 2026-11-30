"""Dataset tab of the web interface (revision 291a).

Plain forms and links, no JavaScript: adding (CSV upload or SQL table),
activating, SQL sign-in for the server, preview, profile, class distribution
and validation. Views are part of the address (``?dataset=...&view=profile``),
so they can be bookmarked. The tab uses the same services as the JSON API and
adds no rules of its own. Messages are fixed codes; input, passwords and
driver messages are never echoed. Preview values go to the page only.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import Depends, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse

VIEWS = ("preview", "profile", "classes", "roles", "visualisation")          # 301d
ROLE_CHOICES = (("id", "ID column"), ("class", "Class column"), ("numeric", "Numeric feature"),
                ("text", "Text feature"), ("categorical", "Categorical feature"),
                ("date", "Date feature"), ("group", "Group column"), ("ignored", "Ignored"))
# Fixed texts from JBGDatasetRoles, shown on the roles view when saving fails.
ROLE_ERRORS = (
    "a column with a role does not exist in the dataset",
    "exactly one column must be the ID column",
    "exactly one column must be the class column",
    "at least one column must be a feature",
    "the categorical limit must be a whole number between 2 and 1000",
    "unknown column role",
    "at most one column can be the group column",                          # 298g
)

MESSAGES = {
    "added": ("ok", "Dataset added."),
    # 301i (asked 2026-11-26): an ID column added under Column roles.
    "added_no_id": ("ok", "Dataset added. No column can be the ID column (filled in and unique "
                          "on every row). An ID column can be added under Column roles."),
    "id_added": ("ok", "The ID column JBG_RadId was added, numbered from 1. Save the column roles."),
    # 301n: a prediction file for a model trained with JBG_RadId.
    "added_with_id": ("ok", "Dataset added. JBG_RadId was added, numbered from 1, since the "
                            "training dataset's ID column is JBG_RadId."),
    "id_not_needed": ("error", "A column can already be the ID column."),
    "id_exists": ("error", "The dataset already has a JBG_RadId column."),
    "id_failed": ("error", "The ID column could not be added."),
    # 301k (asked 2026-11-26): sheets of an Excel workbook as datasets.
    "excel_not_xlsx": ("error", "The file could not be read as an Excel workbook (.xlsx). "
                                "Save an older .xls file as .xlsx first."),
    "excel_too_large": ("error", "The workbook is larger than 25 MB."),
    "excel_gone": ("error", "The workbook is no longer available. Choose the file again."),
    "excel_none_chosen": ("error", "Choose at least one sheet."),
    "excel_added": ("ok", "The chosen sheets were added as datasets."),
    "excel_partly": ("error", "Some sheets were not added. The list says why."),
    "spec_failed": ("error", "The specification could not be made."),             # 301o
    "activated": ("ok", "Dataset activated for training."),
    "signed_in": ("ok", "Signed in to SQL Server."),
    "signed_out": ("ok", "Signed out of SQL Server."),
    "duplicate": ("error", "A dataset with that name already exists."),
    "too_large": ("error", "The file is larger than 25 MB."),
    "bad_csv": ("error", "The file was not accepted. Check that it is a CSV file with a header row."),
    "bad_sql": ("error", "The input was not accepted. Check the name, catalog and table (schema.table)."),
    "cannot_activate": ("error", "This dataset cannot be used for training."),
    "signin_failed": ("error", "SQL sign-in failed."),
    "no_sql_server": ("error", "No SQL Server is configured on this server."),
    "unavailable": ("error", "The dataset is no longer available."),
    "incompatible": ("error", "The dataset is not compatible with the training dataset."),
    "signin_needed": ("error", "Sign in to SQL Server first."),
    "roles_saved": ("ok", "Column roles saved. Validate the dataset again."),
    "role_changed": ("ok", "The dataset's role is changed."),
    "cannot_change_role": ("error", "Only training and mixed datasets can switch role."),
    "renamed": ("ok", "Dataset renamed."),                                   # 300r
    "bad_name": ("error", "The name was not accepted (1-200 characters)."),
}

# 301k: why a sheet was not added.
EXCEL_ERRORS = {
    "no_sheet": "The sheet is not in the workbook.",
    "empty_sheet": "The sheet has no rows below its header.",
    "duplicate": "A dataset with that name exists in the project.",
    "too_large": "The sheet is larger than 25 MB as CSV.",
    "incompatible": "The sheet does not fit the training dataset's columns.",
    "bad_sheet": "The sheet could not be read as a table with a header row.",
}
READ_ERRORS = {
    "signin_required": "Sign in to SQL Server to read this dataset.",
    "unreadable": "The dataset could not be read.",
    "too_large": "The table is too large for a quick profile.",
    "no_sql_server": "No SQL Server is configured on this server.",
}


class _QuietLogger:
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def add_dataset_tab(app, *, principal_dependency, render, redirect, active_project,
                    datasets, inspection, configurations, sessions, sql_server,
                    recommendation=None) -> None:
    from JBGDatasetInspection import DatasetTooLarge, DatasetUnreadable
    from JBGDatasetRoles import IncompatibleDataset
    from JBGDatasetService import (DatasetConflict, DatasetUnavailable, UploadTooLarge,
                                   WrongSourceType)
    from JBGProjectRuns import RunRequestRefused
    from JBGProjectService import ProjectUnavailable

    def read(action, *args, **kwargs):
        """Run a read; return (result, error code)."""
        try:
            return action(*args, **kwargs), None
        except PermissionError:
            return None, "signin_required"
        except RunRequestRefused:
            return None, "no_sql_server"
        except DatasetTooLarge:
            return None, "too_large"
        except (DatasetUnreadable, LookupError, ValueError):
            return None, "unreadable"

    def optional(action, *args):
        """Lists are an aid: any failure shows the form without them (293b)."""
        try:
            return action(*args)
        except Exception:
            return None

    def page(request, principal, *, dataset="", view="preview", column="", validation=None,
             status_code=200, incompatible=None, roles_error=None, roles_draft=None,
             roles_from="", from_run="", excel=""):
        owner = principal.principal_key
        project = active_project(request, owner)
        context = {"no_project": project is None, "datasets": [], "selected": None,
                   "view": view if view in VIEWS else "preview", "column": column,
                   "validation": validation, "configurations": [], "data": None,
                   "read_error": None, "read_errors": READ_ERRORS, "sql": None,
                   "tab_messages": MESSAGES, "incompatible": incompatible,
                   "role_choices": ROLE_CHOICES, "roles_error": roles_error,
                   "catalogs": None, "catalog": "", "add_role": "training", "table_choice": None,
                   "excel_errors": EXCEL_ERRORS}
        if project is not None:
            pid = project["project_id"]
            if excel:                                                       # 301k
                from JBGDatasetService import ExcelUnavailable
                try:
                    state = datasets.excel_state(owner, pid, excel)
                    stem = Path(state["filename"]).stem
                    for sheet in state["sheets"]:
                        sheet["suggested"] = f"{stem} – {sheet['sheet']}"[:200]
                    context["excel"] = state
                except ExcelUnavailable:
                    context["excel_gone"] = True
            try:
                items = datasets.list(owner, pid)
            except ProjectUnavailable:
                items = []
            context["datasets"] = items
            context["configurations"] = configurations.list(owner, pid)
            selected = next((d for d in items if d["dataset_id"] == dataset), None)
            context["selected"] = selected
            if project["source"] == "sql":
                context["sql"] = {"configured": bool(sql_server and sql_server.configured),
                                  "signed_in": sessions.is_signed_in(principal),
                                  "windows": sessions.uses_windows_authentication(principal)}
                if context["sql"]["signed_in"]:
                    # 293b: catalogs and tables come from the user's login.
                    listed = optional(inspection.sql_catalogs, principal)
                    if listed:
                        context["catalogs"] = listed["catalogs"]
                        chosen = request.query_params.get("catalog") or listed["default"] or ""
                        context["catalog"] = chosen if chosen in listed["catalogs"] else ""
                    role = request.query_params.get("add_role", "training")
                    context["add_role"] = role if role in ("training", "prediction", "mixed") else "training"
                    if context["catalog"]:
                        context["table_choice"] = optional(inspection.table_choices, principal,
                                                           pid, context["catalog"], context["add_role"])
            # 293b2: the views stay available below a validation result.
            if selected is not None:
                v = context["view"]
                if v == "visualisation":                                   # 301d
                    from JBGDatasetVisualisation import (CLUSTERS_MAX, MDS_MAX, SAMPLE_DEFAULT,
                                                         SAMPLE_MAX, SAMPLE_MIN)
                    context["picture"] = {
                        "url": f"/api/projects/{pid}/datasets/{dataset}/visualisation",
                        "clusters_max": CLUSTERS_MAX, "sample_min": SAMPLE_MIN,
                        "sample_max": SAMPLE_MAX, "sample_default": SAMPLE_DEFAULT,
                        "mds_max": MDS_MAX}
                if v == "preview":
                    context["data"], context["read_error"] = read(
                        inspection.preview, principal, pid, dataset)
                elif v == "profile":
                    context["data"], context["read_error"] = read(
                        inspection.profile, principal, pid, dataset)
                elif v == "roles":
                    if selected["role"] != "prediction":
                        profile, context["read_error"] = read(inspection.profile, principal, pid, dataset)
                        stored, _ = read(inspection.get_roles, principal, pid, dataset)
                        context["data"] = profile
                        context["roles"] = roles_draft or (stored.as_mapping() if stored else {})
                        # 301i: a CSV dataset where no column can be the ID (filled in
                        # and unique on every row) is offered a JBG_RadId column.
                        if profile and selected["source"] == "csv":
                            used = profile["basis"].get("rows_used") or 0
                            context["id_missing"] = used > 0 and not any(
                                c.get("missing") == 0 and c.get("distinct") == used
                                for c in profile["columns"])
                        context["roles_stored"] = stored is not None
                        from JBGDatasetRoles import INTEGER_SQL_TYPES
                        context["sql_integer_types"] = sorted(INTEGER_SQL_TYPES)       # 298i
                        context["categorical_limit"] = (roles_draft or {}).get(
                            "__limit__", stored.categorical_limit if stored else 30)
                        if stored is None and not roles_draft and profile:
                            from JBGDatasetRoles import (roles_from_configuration,
                                                         suggest_roles, with_class_column)
                            names = [c["name"] for c in profile["columns"]]
                            # 298a: the column last shown on the Classes view
                            # (carried in the address) is the class column.
                            chosen = column if column in names else ""
                            suggested = suggest_roles(
                                profile["columns"], profile["basis"].get("rows_used") or 0,
                                context["categorical_limit"], chosen, selected["source"])
                            context["roles"] = suggested
                            context["roles_suggested"] = True
                            context["roles_class_chosen"] = chosen
                            # 293b2: a dataset registered before decision A has no
                            # roles; suggest those of the project's latest
                            # configuration that has any. Nothing is saved.
                            for item in sorted(context["configurations"],
                                               key=lambda c: c["updated_at"], reverse=True):
                                settings = optional(configurations.stored_settings, owner, pid,
                                                    item["configuration_id"])
                                mapping = roles_from_configuration(settings, names) if settings else {}
                                if mapping:
                                    if chosen:
                                        mapping = with_class_column(mapping, chosen, suggested)
                                    context["roles"] = mapping
                                    context["roles_suggested_from"] = item["name"]
                                    context["roles_suggested"] = False
                                    break
                        # 297d: the roles of another dataset of the project, to copy.
                        sources = []
                        for item in items:
                            if item["dataset_id"] == dataset or item["role"] == "prediction":
                                continue
                            roles = optional(inspection.get_roles, principal, pid,
                                             item["dataset_id"])
                            if roles is not None:
                                sources.append((item, roles))
                        context["roles_sources"] = [item for item, _ in sources]
                        source = next((pair for pair in sources
                                       if pair[0]["dataset_id"] == roles_from), None)
                        if source is not None and not roles_draft and profile:
                            from JBGDatasetRoles import copy_roles
                            # 300c: an SQL profile gives the SQL type ("int",
                            # "decimal", ...), a CSV profile "number"/"text";
                            # every numeric SQL column looked "not a number".
                            from JBGDatasetInspection import NUMERIC_SQL_TYPES
                            types = {c["name"]: str(c["type"]) for c in profile["columns"]}
                            kinds = {name: "number" if t.lower() == "number"
                                     or t.lower() in NUMERIC_SQL_TYPES else "text"
                                     for name, t in types.items()}
                            mapping, missing, not_numeric = copy_roles(source[1], kinds)
                            not_numeric = [f"{name} ({types[name]})" for name in not_numeric]
                            context["roles"] = mapping
                            context["categorical_limit"] = source[1].categorical_limit
                            context["roles_copied_from"] = source[0]["name"]
                            context["roles_from"] = roles_from
                            context["roles_missing"] = missing
                            context["roles_not_numeric"] = not_numeric
                            for key in ("roles_suggested_from", "roles_suggested",
                                        "roles_class_chosen"):
                                context.pop(key, None)
                        # 299j: a feature investigation's recommendation fills the
                        # form (the columns it left out become Ignored); nothing
                        # is saved until "Save column roles".
                        if from_run and recommendation is not None and stored is not None \
                                and not roles_draft:
                            found = recommendation(owner, pid, from_run)
                            if found is not None and found[2] == dataset \
                                    and found[1].get("reason") is None:
                                context["roles"] = found[1]["roles"]
                                context["roles_recommended"] = found[1]["ignore"]
                                context["roles_recommended_run"] = from_run
                else:
                    columns, context["read_error"] = read(inspection.preview, principal, pid, dataset)
                    context["column_names"] = [c["name"] for c in columns["columns"]] if columns else []
                    # 298a: before roles are saved, the column shown here
                    # becomes the class column on the Column roles view.
                    context["roles_stored"] = (selected["role"] == "prediction" or optional(
                        inspection.get_roles, principal, pid, dataset) is not None)
                    if column and context["read_error"] is None:
                        context["data"], context["read_error"] = read(
                            inspection.class_distribution, principal, pid, dataset, column)
        return render(request, principal, "dataset.html", "dataset", status_code=status_code,
                      **context)

    def project_id(request, principal):
        project = active_project(request, principal.principal_key)
        return None if project is None else project["project_id"]

    @app.get("/ui/dataset", response_class=HTMLResponse, include_in_schema=False)
    def dataset_tab(request: Request, dataset: str = "", view: str = "preview", column: str = "",
                    roles_from: str = "", recommendation: str = "", excel: str = "",
                    principal=Depends(principal_dependency)):
        return page(request, principal, dataset=dataset, view=view, column=column,
                    roles_from=roles_from, from_run=recommendation, excel=excel)

    @app.post("/ui/dataset/excel", include_in_schema=False)
    def read_excel(request: Request, file: UploadFile = File(...),
                   principal=Depends(principal_dependency)):
        """301k (asked 2026-11-26): step 1, the workbook's sheets."""
        from JBGExcelImport import ExcelRefused
        pid = project_id(request, principal)
        if pid is None:
            return redirect("/ui/dataset")
        try:
            state = datasets.read_excel(principal.principal_key, pid, stream=file.file,
                                        filename=file.filename)
        except UploadTooLarge:
            return redirect("/ui/dataset", message="excel_too_large")
        except (ExcelRefused, ValueError):
            return redirect("/ui/dataset", message="excel_not_xlsx")
        finally:
            file.file.close()
        return redirect("/ui/dataset", excel=state["token"])

    @app.post("/ui/dataset/excel/{token}", include_in_schema=False)
    async def add_excel_sheets(request: Request, token: str,
                               principal=Depends(principal_dependency)):
        """301k: step 2, each ticked sheet as a CSV dataset with its name and role."""
        from JBGDatasetService import ExcelUnavailable
        pid = project_id(request, principal)
        if pid is None:
            return redirect("/ui/dataset")
        form = await request.form()
        try:
            state = datasets.excel_state(principal.principal_key, pid, token)
        except ExcelUnavailable:
            return redirect("/ui/dataset", message="excel_gone")
        choices = [{"sheet": sheet["sheet"], "name": str(form.get(f"name_{i}", "")).strip(),
                    "role": str(form.get(f"role_{i}", "training"))}
                   for i, sheet in enumerate(state["sheets"]) if form.get(f"sheet_{i}")]
        if not choices:
            return redirect("/ui/dataset", excel=token, message="excel_none_chosen")
        try:
            results = datasets.add_excel_sheets(principal.principal_key, pid, token, choices,
                                                principal=principal)
        except ExcelUnavailable:
            return redirect("/ui/dataset", message="excel_gone")
        failed = any("error" in r for r in results)
        return redirect("/ui/dataset", excel=token,
                        message="excel_partly" if failed else "excel_added")

    @app.post("/ui/dataset/csv", include_in_schema=False)
    def upload_csv(request: Request, file: UploadFile = File(...), name: str = Form(""),
                   role: str = Form("training"), principal=Depends(principal_dependency)):
        pid = project_id(request, principal)
        try:
            if pid is None:
                return redirect("/ui/dataset")
            created = datasets.upload_csv(principal.principal_key, pid, name=name, role=role,
                                          stream=file.file, filename=file.filename,
                                          principal=principal)
        except UploadTooLarge:
            return redirect("/ui/dataset", message="too_large")
        except DatasetConflict:
            return redirect("/ui/dataset", message="duplicate")
        except IncompatibleDataset as error:
            # Shown directly, naming the owner's own missing columns.
            return page(request, principal, incompatible=error, status_code=409)
        except (WrongSourceType, ValueError, TypeError, ProjectUnavailable):
            return redirect("/ui/dataset", message="bad_csv")
        finally:
            file.file.close()
        upload = created.get("upload") or {}
        no_id = not upload.get("id_candidates", ["?"])                                # 301i
        message = "added_with_id" if upload.get("id_added") else (                  # 301n
            "added_no_id" if no_id else "added")
        return redirect("/ui/dataset", dataset=created["dataset_id"], message=message)

    @app.post("/ui/dataset/sql", include_in_schema=False)
    def register_sql(request: Request, name: str = Form(""), role: str = Form("training"),
                     catalog: str = Form(""), table: str = Form(""),
                     principal=Depends(principal_dependency)):
        pid = project_id(request, principal)
        if pid is None:
            return redirect("/ui/dataset")
        try:
            created = datasets.create_sql(principal.principal_key, pid, name=name, role=role,
                                          catalog=catalog, table=table, principal=principal)
        except DatasetConflict:
            return redirect("/ui/dataset", message="duplicate")
        except IncompatibleDataset as error:
            return page(request, principal, incompatible=error, status_code=409)
        except PermissionError:
            return redirect("/ui/dataset", message="signin_needed")
        except RunRequestRefused:
            return redirect("/ui/dataset", message="no_sql_server")
        except (WrongSourceType, ValueError, TypeError, ProjectUnavailable):
            return redirect("/ui/dataset", message="bad_sql")
        return redirect("/ui/dataset", dataset=created["dataset_id"], message="added")

    @app.post("/ui/dataset/{dataset_id}/activate", include_in_schema=False)
    def activate(request: Request, dataset_id: str, principal=Depends(principal_dependency)):
        pid = project_id(request, principal)
        if pid is None:
            return redirect("/ui/dataset")
        try:
            datasets.activate(principal.principal_key, pid, dataset_id)
        except (DatasetUnavailable, ProjectUnavailable):
            return redirect("/ui/dataset", message="unavailable")
        except (ValueError, TypeError):
            return redirect("/ui/dataset", dataset=dataset_id, message="cannot_activate")
        return redirect("/ui/dataset", dataset=dataset_id, message="activated")

    @app.get("/ui/dataset/{dataset_id}/visualisation-export", include_in_schema=False)
    def export_visualisation(request: Request, dataset_id: str, method: str = "pca",
                             clusters: int = 3, sample_size: int = 1000,
                             sampling: str = "stratified", outliers: str = "none",
                             outlier_share: float = 2.0, boundaries: bool = False,
                             principal=Depends(principal_dependency)):
        """301x (asked 2026-11-27): the picture's points as a table, in the export
        format chosen under Settings, with the dataset and the settings first.
        The same settings give the same picture, which the server keeps."""
        from JBGWebUI import EXPORT_COOKIE, EXPORT_FORMATS, request_language, translator
        from JBGWebUIExport import _response, table
        pid = project_id(request, principal)
        if pid is None:
            return redirect("/ui/dataset")
        _ = translator(request_language(request))
        try:
            picture = inspection.visualisation(
                principal, pid, dataset_id, method=method, clusters=clusters,
                sample_size=sample_size, sampling=sampling, outliers=outliers,
                outlier_share=outlier_share, boundaries=boundaries)
            name = datasets.get(principal.principal_key, pid, dataset_id)["name"]
        except Exception:
            return redirect("/ui/dataset", dataset=dataset_id, view="visualisation",
                            message="unavailable")
        methods = {"pca": "PCA", "tsne": "t-SNE", "mds": "MDS"}
        samplings = {"stratified": _("Random, the same share of each class"),
                     "random": _("Random sample"), "first": _("The first rows")}
        detectors = {"none": _("None"), "iforest": "Isolation Forest", "lof": "Local Outlier Factor"}
        info = [[_("Dataset"), name], [_("Method"), methods.get(method, method)],
                [_("Clusters (K-means)"), clusters or _("None")],
                [_("Rows in the sample"), picture["rows"]], [_("Sample"), samplings.get(sampling, sampling)],
                [_("Outliers"), detectors.get(outliers, outliers)]]
        if outliers != "none":
            info.append([_("Share of outliers (%)"), outlier_share])
        if picture.get("explained"):
            info.append([_("Share of the variance explained"),
                         ", ".join(f"{100 * v:.1f} %" for v in picture["explained"])])
        hover = picture["hover_columns"]
        rows = [[p["x"], p["y"], p["class"] or "", "" if p["cluster"] is None else p["cluster"] + 1,
                 "" if p.get("outlier") is None else p["outlier"], p.get("outlier_score")]
                + list(p["values"]) for p in picture["points"]]
        tables = [table(_("Information"), [_("About the export"), _("Value")], info),
                  table(_("Points"), [_("Axis 1"), _("Axis 2"), _("Class"), _("Cluster"),
                                      _("Outlier"), _("Outlier score")] + list(hover), rows)]
        chosen = request.cookies.get(EXPORT_COOKIE, "")
        form = chosen if chosen in EXPORT_FORMATS else "xlsx"
        return _response(tables, form, f"{_('Visualisation')} {name} {methods.get(method, method)}")

    @app.get("/ui/dataset/{dataset_id}/fake-data-spec", include_in_schema=False)
    def download_fake_data_spec(request: Request, dataset_id: str,
                                principal=Depends(principal_dependency)):
        """301o (asked 2026-11-26): the dataset's specification for fake data, as JSON."""
        import json
        from urllib.parse import quote
        from fastapi.responses import Response
        pid = project_id(request, principal)
        if pid is None:
            return redirect("/ui/dataset")
        try:
            spec = inspection.fake_data_spec(principal, pid, dataset_id)
        except (DatasetUnavailable, ProjectUnavailable, LookupError):
            return redirect("/ui/dataset", message="unavailable")
        except PermissionError:
            return redirect("/ui/dataset", dataset=dataset_id, view="profile",
                            message="signin_needed")
        except (ValueError, OSError):
            return redirect("/ui/dataset", dataset=dataset_id, view="profile",
                            message="spec_failed")
        name = f"{spec['dataset']} - specifikation.json"
        plain = "".join(c if c.isascii() and (c.isalnum() or c in "._- ") else "_" for c in name)
        return Response(json.dumps(spec, ensure_ascii=False, indent=2).encode("utf-8"),
                        media_type="application/json", headers={
                            "Content-Disposition": f'attachment; filename="{plain}"; '
                                                   f"filename*=UTF-8''{quote(name)}"})

    @app.get("/ui/dataset/{dataset_id}/download", include_in_schema=False)
    def download_csv(request: Request, dataset_id: str, principal=Depends(principal_dependency)):
        """299b: the dataset's current CSV file, with any corrected classes."""
        from urllib.parse import quote
        from fastapi.responses import Response
        pid = project_id(request, principal)
        if pid is None:
            return redirect("/ui/dataset")
        try:
            content, name = datasets.csv_file(principal.principal_key, pid, dataset_id)
        except (DatasetUnavailable, ProjectUnavailable):
            return redirect("/ui/dataset", message="unavailable")
        plain = "".join(c if c.isascii() and (c.isalnum() or c in "._- ") else "_" for c in name)
        return Response(content, media_type="text/csv", headers={
            "Content-Disposition": f'attachment; filename="{plain}"; '
                                   f"filename*=UTF-8''{quote(name)}"})

    @app.post("/ui/dataset/{dataset_id}/id-column", include_in_schema=False)
    def add_id_column(request: Request, dataset_id: str, principal=Depends(principal_dependency)):
        """301i (asked 2026-11-26): JBG_RadId, when no column can be the ID."""
        from JBGDatasetService import IdColumnRefused
        pid = project_id(request, principal)
        if pid is None:
            return redirect("/ui/dataset")
        try:
            datasets.add_id_column(principal.principal_key, pid, dataset_id)
        except (DatasetUnavailable, ProjectUnavailable):
            return redirect("/ui/dataset", message="unavailable")
        except IdColumnRefused as refused:
            code = {"has_id_candidate": "id_not_needed", "exists": "id_exists"}.get(
                str(refused), "id_failed")
            return redirect("/ui/dataset", dataset=dataset_id, view="roles", message=code)
        except (ValueError, OSError, UnicodeError):
            return redirect("/ui/dataset", dataset=dataset_id, view="roles", message="id_failed")
        return redirect("/ui/dataset", dataset=dataset_id, view="roles", message="id_added")

    @app.post("/ui/dataset/{dataset_id}/rename", include_in_schema=False)
    def rename(request: Request, dataset_id: str, name: str = Form(""),
               principal=Depends(principal_dependency)):
        """300r (asked 2026-11-23): a new display name; the file or table stays."""
        pid = project_id(request, principal)
        if pid is None:
            return redirect("/ui/dataset")
        try:
            datasets.rename(principal.principal_key, pid, dataset_id, name=name)
        except DatasetConflict:
            return redirect("/ui/dataset", dataset=dataset_id, message="duplicate")
        except (DatasetUnavailable, ProjectUnavailable):
            return redirect("/ui/dataset", message="unavailable")
        except (ValueError, TypeError):
            return redirect("/ui/dataset", dataset=dataset_id, message="bad_name")
        return redirect("/ui/dataset", dataset=dataset_id, message="renamed")

    @app.post("/ui/dataset/{dataset_id}/role", include_in_schema=False)
    def change_role(request: Request, dataset_id: str, role: str = Form(""),
                    principal=Depends(principal_dependency)):
        """298f: switch between training and mixed (a mixed CSV dataset chosen
        by mistake could not be changed back)."""
        pid = project_id(request, principal)
        if pid is None:
            return redirect("/ui/dataset")
        try:
            datasets.change_role(principal.principal_key, pid, dataset_id, role)
        except (DatasetUnavailable, ProjectUnavailable):
            return redirect("/ui/dataset", message="unavailable")
        except (ValueError, TypeError):
            return redirect("/ui/dataset", dataset=dataset_id, message="cannot_change_role")
        return redirect("/ui/dataset", dataset=dataset_id, message="role_changed")

    @app.post("/ui/dataset/{dataset_id}/validate", response_class=HTMLResponse,
              include_in_schema=False)
    def validate(request: Request, dataset_id: str, principal=Depends(principal_dependency)):
        pid = project_id(request, principal)
        if pid is None:
            return redirect("/ui/dataset")
        # 293a: the dataset's own roles; prediction datasets against training.
        result, error = read(inspection.validate, principal, pid, dataset_id)
        if error is not None:
            if error == "unreadable":
                return redirect("/ui/dataset", message="unavailable")
            return page(request, principal, dataset=dataset_id,
                        validation={"error": error})
        # Shown directly (post and render): the check list is not stored.
        return page(request, principal, dataset=dataset_id, validation=result)

    @app.post("/ui/dataset/{dataset_id}/roles", response_class=HTMLResponse,
              include_in_schema=False)
    async def save_roles(request: Request, dataset_id: str,
                         principal=Depends(principal_dependency)):
        pid = project_id(request, principal)
        if pid is None:
            return redirect("/ui/dataset")
        form = await request.form()
        mapping = {key[5:]: value for key, value in form.multi_items()
                   if key.startswith("role:") and value != "ignored"}
        try:
            limit = int(str(form.get("categorical_limit", "30")).strip())
        except ValueError:
            limit = 0                                       # refused below with a fixed text
        try:
            inspection.set_roles(principal, pid, dataset_id, mapping, limit)
        except (DatasetUnavailable, ProjectUnavailable):
            return redirect("/ui/dataset", message="unavailable")
        except PermissionError:
            return redirect("/ui/dataset", dataset=dataset_id, view="roles", message="signin_needed")
        except ValueError as error:
            draft = dict(mapping, __limit__=limit)
            message = str(error) if str(error) in ROLE_ERRORS else "unknown column role"
            return page(request, principal, dataset=dataset_id, view="roles",
                        roles_error=message, roles_draft=draft, status_code=422)
        return redirect("/ui/dataset", dataset=dataset_id, view="roles", message="roles_saved")

    @app.post("/ui/sql/session", include_in_schema=False)
    def sign_in(request: Request, method: str = Form("sql"), username: str = Form(""),
                password: str = Form(""), back: str = Form(""),
                principal=Depends(principal_dependency)):
        from JBGSQLSessions import SQLCredentials
        target = back if back.startswith("/ui/") and "//" not in back else "/ui/dataset"
        if sql_server is None or not sql_server.configured:
            return redirect(target, message="no_sql_server")
        try:
            credentials = (SQLCredentials.windows_login() if method == "windows"
                           else SQLCredentials.sql_login(username, password))
            sessions.sign_in(principal, credentials, sql_server.probe_config(), _QuietLogger())
        except Exception:
            return redirect(target, message="signin_failed")
        return redirect(target, message="signed_in")

    @app.post("/ui/sql/session/sign-out", include_in_schema=False)
    def sign_out(request: Request, principal=Depends(principal_dependency)):
        sessions.sign_out(principal)
        return redirect("/ui/dataset", message="signed_out")
