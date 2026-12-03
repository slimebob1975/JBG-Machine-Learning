"""Run tab of the web interface (revision 294a).

Start a training run from the active training dataset and the selected
configuration (both in the context bar) after a preflight check list; follow
the run live; cancel it; see the overview's results when it has finished.
The page works without JavaScript (reload to update); ``jbg.js`` polls the
run's overview every few seconds and reloads the page once the run has ended.
"""
from __future__ import annotations

from fastapi import Depends, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse

TERMINAL = ("succeeded", "failed", "cancelled", "interrupted")
STAGES = {
    "queued": "Queued", "awaiting_credentials": "Waiting for SQL sign-in",
    "preparing": "Preparing", "executing": "Running", "finalizing": "Finishing",
    "succeeded": "Finished", "failed": "Failed", "cancelled": "Cancelled",
    "interrupted": "Interrupted",
    # 295d: the stored statuses of runs that have not ended, as the run lists show them
    # (they showed the raw words "pending" and "running").
    "pending": "Queued", "running": "Running",
    "load_model": "Loading the model", "fetch_data": "Fetching data",
    "load_dataset": "Loading the dataset", "separate_dataset": "Splitting the data",
    "convert_to_numbers": "Converting text and categories",
    "train_model": "Training and comparing models", "evaluate_model": "Evaluating",
    "feature_importance": "Feature importance", "retrain_model": "Training the final model",
    "display_mispredicted": "Finding mispredictions", "make_predictions": "Predicting",
    "send_completetion_email": "Sending the notification",
    "feature_investigation": "Investigating features",          # 299i
}
# (code, passed text, failed text, blocking)
PREFLIGHT = (
    ("dataset", "An active training dataset is chosen.", "No active training dataset (Dataset tab).", True),
    ("roles", "The dataset has column roles.", "The dataset has no column roles (Dataset tab).", True),
    ("configuration", "A configuration is selected.", "No configuration is selected (Configuration tab).", True),
    ("trains", "The configuration trains a model.", "The configuration does not train a model.", True),
    ("train_only", "The configuration only trains (CSV).",
     "CSV runs cannot also predict: untick “Predict unlabelled rows” (Configuration tab).", True),
    # 298g: only shown when the configuration keeps groups apart.
    ("groups", "The dataset has a group column for keeping groups apart.",
     "The configuration keeps groups apart, but the dataset has no group column (Dataset tab, Column roles).",
     True),
    ("signed_in", "Signed in to SQL Server.", "Not signed in to SQL Server (Dataset tab).", True),
    # 303f: only shown when the configuration names an algorithm this server lacks.
    ("algorithms", "Every chosen algorithm is installed on this server.",
     "The configuration chooses neural-network algorithms that are not installed on this server (Configuration tab).",
     True),
    ("validated", "The dataset is validated.", "The dataset has not been validated yet.", False),
)
# 298f: where a failed check is put right (the configuration's sections open
# from the address, 298e).
FIX_LINKS = {
    "dataset": "/ui/dataset", "roles": "/ui/dataset", "configuration": "/ui/configuration",
    "trains": "/ui/configuration#section-run_type",
    "train_only": "/ui/configuration#section-run_type", "signed_in": "/ui/dataset",
    "groups": "/ui/dataset",
    "validated": "/ui/dataset",
    "algorithms": "/ui/configuration#section-algorithms",
}

def _unavailable_algorithms(settings) -> list:
    """303f: chosen algorithm codes whose library this server lacks ("ALL"
    is expanded to the installed ones when the configuration is loaded)."""
    import JBGMeta
    chosen = (settings.get("mode") or {}).get("algorithm") or []
    if isinstance(chosen, str):
        chosen = [chosen]
    members = JBGMeta.Algorithm.__members__
    return [code for code in chosen if code in members and not members[code].available]

MESSAGES = {
    "started": ("ok", "The run has started."),
    "cancel_requested": ("ok", "Cancelling the run."),
    "refused": ("error", "The run could not be started. Check the list above."),
    "run_unavailable": ("error", "The run is no longer available."),             # 303k
    "run_in_progress": ("error", "A run is queued or running in the project. Wait until it has finished."),
    "not_fitting": ("error", "The column roles do not fit the dataset."),
    "signin_needed": ("error", "Sign in to SQL Server first."),
    "unavailable": ("error", "The run is no longer available."),
    "investigation_started": ("ok", "The feature investigation has started."),        # 299i
    "groups_not_supported": ("error", "The feature investigation cannot keep groups apart "
                             "yet, and the dataset has a group column."),
    "id_not_integer": ("error", "The ID column of an SQL dataset must hold whole numbers "
                       "(int, bigint, smallint or tinyint). Choose another ID column on the "
                       "Dataset tab (Column roles)."),
}


# 300d (asked 2026-11-16): a run of the project is queued, waiting for SQL
# sign-in or running, so no other run can be started meanwhile.
BUSY_STATUSES = frozenset({"pending", "awaiting_credentials", "running"})
BUSY_TEXT = "A run is queued or running in the project. Wait until it has finished."


def run_in_progress(runs, owner: str, project_id: str) -> bool:
    try:
        return any(r.get("status") in BUSY_STATUSES
                   for r in runs.list_project_runs(owner, project_id))
    except Exception:
        return False


def with_dataset_names(items: list, datasets, owner: str, project_id: str, *,
                       configurations=None) -> list:
    """300a (asked 2026-11-18): each listed run gets its dataset's name, so runs
    of one configuration on several tables can be told apart. 300r: and its
    configuration's current name, when a configuration service is given."""
    try:
        names = {d["dataset_id"]: d["name"] for d in datasets.list(owner, project_id)}
    except Exception:
        names = {}
    for item in items:
        item["dataset_name"] = names.get(item.get("dataset_id"), "")
    if configurations is not None:
        with_configuration_names(items, configuration_names(configurations, owner, project_id))
    return items


def configuration_names(configurations, owner: str, project_id: str) -> dict:
    """300r (agreed 2026-11-23): configuration ID -> current name."""
    try:
        return {c["configuration_id"]: c["name"]
                for c in configurations.list(owner, project_id)}
    except Exception:
        return {}


def with_configuration_names(items: list, names: dict) -> list:
    """300r (agreed 2026-11-23): runs show their configuration's current name.
    A run whose configuration is deleted keeps the name it was started with."""
    for item in items:
        if isinstance(item, dict) and names.get(item.get("configuration_id")):
            item["configuration_name"] = names[item["configuration_id"]]
    return items


def add_run_tab(app, *, principal_dependency, render, redirect, active_project, runs,
                project_runs, datasets, configurations, sessions, inspection,
                models=None, results=None, logs=None, projects=None) -> None:
    from JBGApplicationContracts import RunReference
    from JBGProjectRuns import (IdColumnNotInteger, InvestigationRefused,
                                RunDoesNotMatchDataset, RunRequestRefused, keeps_groups_apart)

    def preflight(request, principal, project):
        """Fixed check list; the start button needs every blocking check."""
        owner, pid = principal.principal_key, project["project_id"]
        try:
            items = datasets.list(owner, pid)
        except Exception:
            items = []
        active = next((d for d in items if d["active_training"]), None)
        roles = None
        if active is not None:
            try:
                roles = inspection.get_roles(principal, pid, active["dataset_id"])
            except Exception:
                roles = None
        configuration = None
        configuration_id = request.cookies.get("jbg_configuration")
        if configuration_id:
            try:
                configuration = configurations.get(owner, pid, configuration_id)
            except Exception:
                configuration = None
        outcome = {
            "dataset": active is not None,
            "roles": roles is not None,
            "configuration": configuration is not None,
            "trains": bool(configuration and configuration["settings"]["mode"].get("train")),
            "train_only": None if project["source"] != "csv" else bool(
                configuration and not configuration["settings"]["mode"].get("predict")),
            "groups": None if not (configuration and keeps_groups_apart(
                configuration["settings"])) else bool(roles and roles.group_column),
            "signed_in": None if project["source"] != "sql" else sessions.is_signed_in(principal),
            "validated": bool(active and active["validation_state"] == "valid"),
            "algorithms": False if configuration and _unavailable_algorithms(
                configuration["settings"]) else None,
        }
        links = dict(FIX_LINKS)
        if active is not None:
            links["roles"] = links["validated"] = f"/ui/dataset?dataset={active['dataset_id']}"
            links["roles"] += "&view=roles"
            links["groups"] = links["roles"]
        if configuration is not None:
            links["algorithms"] = (f"/ui/configuration?configuration="
                                   f"{configuration['configuration_id']}#section-algorithms")
            links["trains"] = links["train_only"] = (
                f"/ui/configuration?configuration={configuration['configuration_id']}#section-run_type")
        checks = [{"code": code, "passed": outcome[code], "blocking": blocking,
                   "message": passed if outcome[code] else failed,
                   "link": None if outcome[code] else links.get(code)}
                  for code, passed, failed, blocking in PREFLIGHT if outcome[code] is not None]
        ready = all(c["passed"] for c in checks if c["blocking"])
        # 299i: the feature investigation needs the same, except the run type
        # (it only trains) and with no group column (it cannot keep groups apart).
        needed = [c for c in checks if c["blocking"]
                  and c["code"] not in ("trains", "train_only", "groups")]
        failing = next((c for c in needed if not c["passed"]), None)
        if failing is not None:
            investigate = {"ready": False, "reason": failing["message"]}
        elif roles is not None and roles.group_column:
            investigate = {"ready": False, "reason": "The feature investigation cannot keep "
                           "groups apart yet, and the dataset has a group column."}
        else:
            investigate = {"ready": True, "reason": ""}
        return checks, ready, configuration, investigate

    @app.get("/ui/run", response_class=HTMLResponse, include_in_schema=False)
    def run_tab(request: Request, run: str = "", principal=Depends(principal_dependency)):
        """296a: the Training tab (the path stays /ui/run for bookmarks)."""
        owner = principal.principal_key
        project = active_project(request, owner)
        context = {"no_project": project is None, "checks": [], "ready": False, "recent": [],
                   "overview": None, "selected_run": None, "stages": STAGES,
                   "terminal": TERMINAL, "tab_messages": MESSAGES, "labels": [],
                   "has_log": False, "back": "/ui/run"}
        if project is not None:
            (context["checks"], context["ready"], context["configuration"],
             context["investigate"]) = preflight(request, principal, project)
            context["recent"] = with_dataset_names(
                [r for r in runs.list_project_runs(owner, project["project_id"])
                 if r.get("kind", "training") != "prediction"],
                datasets, owner, project["project_id"], configurations=configurations)
            # 300d: nothing new can start while a run of the project is in progress.
            context["busy"] = run_in_progress(runs, owner, project["project_id"])
            if context["busy"]:
                context["ready"] = False
                context["investigate"] = {"ready": False, "reason": BUSY_TEXT}
            chosen = run or (context["recent"][0]["run_id"] if context["recent"] else "")
            if chosen and any(r["run_id"] == chosen for r in context["recent"]):
                try:
                    context["overview"] = runs.overview(owner, RunReference(chosen))
                    context["selected_run"] = chosen
                except Exception:
                    context["overview"] = None
                context.update(run_extras(owner, chosen))
                context["live_pipeline"] = live_pipeline(request, owner, project, chosen,
                                                         context["recent"], context.get("overview"))
        context["all_runs"] = all_runs(owner, project)                          # 303k
        return render(request, principal, "run.html", "run", **context)

    def all_runs(owner, project):
        """303k (asked 2026-12-03): the owner's latest runs in every project and
        the shared queue, so that a run waiting behind another project's (or
        another user's) run can be understood."""
        queue_overview = getattr(runs, "queue_overview", None)
        if queue_overview is None:
            return None
        try:
            overview = queue_overview(owner)
        except Exception:
            return None
        names = {}
        if projects is not None:
            try:
                names = {p["project_id"]: p["name"] for p in projects.list(owner)}
            except Exception:
                names = {}
        current = project["project_id"] if project else None
        by_project = {}
        for item in overview["items"]:
            item["project_name"] = names.get(item.get("project_id"), "")
            item["other_project"] = item.get("project_id") != current
            by_project.setdefault(item.get("project_id"), []).append(item)
        for project_id, items in by_project.items():
            if project_id in names:
                with_dataset_names(items, datasets, owner, project_id,
                                   configurations=configurations)
        return overview

    @app.post("/ui/run/{run_id}/open", include_in_schema=False)
    def open_run_in_its_project(request: Request, run_id: str,
                                principal=Depends(principal_dependency)):
        """303k: open a run from "All my runs": switch to its project first."""
        owner = principal.principal_key
        try:
            project_id = runs.project_of(owner, run_id)
            if not project_id or projects is None:
                raise KeyError(run_id)
            projects.get(owner, project_id)
        except Exception:
            return redirect("/ui/run", message="run_unavailable")
        target = f"/ui/run?run={run_id}"
        response = RedirectResponse(target, status_code=303)
        if request.cookies.get("jbg_project") != project_id:
            # As when opening a project (294a2): configuration and model belong
            # to the previous project.
            response.delete_cookie("jbg_configuration", path="/ui")
            response.delete_cookie("jbg_model", path="/ui")
            response.set_cookie("jbg_project", project_id, httponly=True, samesite="lax",
                                path="/ui")
        return response

    def live_pipeline(request, owner, project, run_id, recent, overview):
        """302b (asked 2026-11-27): the run's own pipeline (its configuration
        version) while it runs, each step marked done, active or waiting as the
        run goes; jbg.js follows it without reloading."""
        import json
        from JBGConfigSchema import configuration_schema
        from JBGConfigurationService import _server_template, user_view
        from JBGWebUI import request_language, translator
        from JBGWebUIPipeline import (STAGE_ORDER, STAGE_STEPS, UNUSED, live_states,
                                      pipeline_steps, split_steps)
        if not overview or overview.get("status") in TERMINAL or configurations is None:
            return None
        item = next((r for r in recent if r["run_id"] == run_id), None)
        if item is None or not item.get("configuration_id"):
            return None
        try:
            settings = configurations.stored_settings(owner, project["project_id"],
                                                      item["configuration_id"],
                                                      version=item.get("configuration_version"))
            language = request_language(request)
            translate = translator(language)
            steps = pipeline_steps(configuration_schema(project["source"], translate,
                                                        _server_template()),
                                   user_view(settings), translate=translate, language=language,
                                   dataset_name=item.get("dataset_name") or "", roles=None)
        except Exception:
            return None
        stage = ((overview.get("stage") or {}).get("name")) or ""
        states = live_states(stage)
        for step in steps:
            # 302g: a configured-out step stays visibly unused; a task-runner
            # stage that owns the surrounding work must not mark it active/done.
            step["live"] = "" if step["state"] == UNUSED else states.get(step["key"], "")
        return dict(split_steps(steps), stage_steps=json.dumps(STAGE_STEPS),
                    stage_order=json.dumps(list(STAGE_ORDER)))

    def run_extras(owner, run_id):
        """Class names (295a) and whether a log exists (296a), both owner-only."""
        extras = {"labels": [], "has_log": False}
        if results is not None:
            try:
                extras["labels"] = results.class_labels(owner, run_id)
            except Exception:
                extras["labels"] = []
        if logs is not None:
            try:
                logs.path(owner, run_id)
                extras["has_log"] = True
            except Exception:
                extras["has_log"] = False
        return extras

    @app.post("/ui/run", include_in_schema=False)
    def start(request: Request, principal=Depends(principal_dependency)):
        project = active_project(request, principal.principal_key)
        configuration_id = request.cookies.get("jbg_configuration", "")
        if project is None or not configuration_id:
            return redirect("/ui/run", message="refused")
        if run_in_progress(runs, principal.principal_key, project["project_id"]):
            return redirect("/ui/run", message="run_in_progress")                # 300d
        try:
            created = project_runs.submit(principal, project["project_id"],
                                          configuration_id=configuration_id)
        except RunDoesNotMatchDataset:
            return redirect("/ui/run", message="not_fitting")
        except IdColumnNotInteger:
            return redirect("/ui/run", message="id_not_integer")
        except PermissionError:
            return redirect("/ui/run", message="signin_needed")
        except (RunRequestRefused, LookupError, ValueError, TypeError, OSError):
            return redirect("/ui/run", message="refused")
        return redirect("/ui/run", run=created["run_id"], message="started")

    @app.post("/ui/run/investigate", include_in_schema=False)
    def investigate(request: Request, principal=Depends(principal_dependency)):
        """299i: start a feature investigation with the active training dataset
        and the chosen configuration (its feature investigation settings)."""
        project = active_project(request, principal.principal_key)
        configuration_id = request.cookies.get("jbg_configuration", "")
        if project is None or not configuration_id:
            return redirect("/ui/run", message="refused")
        if run_in_progress(runs, principal.principal_key, project["project_id"]):
            return redirect("/ui/run", message="run_in_progress")                # 300d
        try:
            created = project_runs.submit(principal, project["project_id"],
                                          configuration_id=configuration_id, investigation=True)
        except InvestigationRefused:
            return redirect("/ui/run", message="groups_not_supported")
        except RunDoesNotMatchDataset:
            return redirect("/ui/run", message="not_fitting")
        except IdColumnNotInteger:
            return redirect("/ui/run", message="id_not_integer")
        except PermissionError:
            return redirect("/ui/run", message="signin_needed")
        except (RunRequestRefused, LookupError, ValueError, TypeError, OSError):
            return redirect("/ui/run", message="refused")
        return redirect("/ui/run", run=created["run_id"], message="investigation_started")

    @app.post("/ui/run/{run_id}/cancel", include_in_schema=False)
    def cancel(request: Request, run_id: str, back: str = Form("/ui/run"),
               principal=Depends(principal_dependency)):
        target = back if back in ("/ui/run", "/ui/prediction") else "/ui/run"
        try:
            runs.cancel(principal.principal_key, RunReference(run_id))
        except Exception:
            return redirect(target, message="unavailable")
        return redirect(target, run=run_id, message="cancel_requested")

    @app.post("/ui/run/{run_id}/stop", include_in_schema=False)
    def stop(request: Request, run_id: str, back: str = Form("/ui/run"),
             principal=Depends(principal_dependency)):
        """299g: "Stop now": end the worker at once after "Cancel the run"."""
        target = back if back in ("/ui/run", "/ui/prediction") else "/ui/run"
        try:
            runs.stop(principal.principal_key, RunReference(run_id))
        except Exception:
            return redirect(target, run=run_id, message="stop_failed")
        return redirect(target, run=run_id, message="stopped")

    @app.get("/ui/runs/{run_id}/log", response_class=HTMLResponse, include_in_schema=False)
    def run_log(request: Request, run_id: str, principal=Depends(principal_dependency)):
        """296a: the end of a run's worker log in the browser; the whole log
        downloads from /api/runs/{id}/log. Owner only."""
        text, truncated = None, False
        if logs is not None:
            try:
                text, truncated = logs.tail(principal.principal_key, run_id)
            except Exception:
                text = None
        return render(request, principal, "run_log.html", "run", run_id=run_id,
                      log_text=text, truncated=truncated,
                      status_code=200 if text is not None else 404)
