"""Configuration tab of the web interface (revision 292a).

The form is generated from the configuration schema (290a): groups become
collapsible sections, advanced fields sit in a further collapsible part, and
every field kind has its control. Settings appear for the algorithms selected
in the saved version. No JavaScript: plain forms.

Form values are converted back by the schema's kinds (a missing checkbox is
"off"; empty numbers are "no value" only where allowed; decimal commas are
accepted). Conversion errors are shown per field; a configuration the Config
loader refuses is shown again with the submitted values kept. Saving uses the
286c version check.
"""
from __future__ import annotations

from fastapi import Depends, Form, Request
from fastapi.responses import HTMLResponse

CONFIGURATION_COOKIE = "jbg_configuration"

MESSAGES = {
    "created": ("ok", "Configuration created."),
    "saved": ("ok", "Configuration saved."),
    "selected": ("ok", "Configuration selected."),
    # 301v: copied to another project.
    "copied": ("ok", "The configuration is copied. Open the other project to see it."),
    "copy_duplicate": ("error", "The other project has a configuration with that name. Choose another name."),
    "copy_refused": ("error", "The configuration could not be copied there."),
    "renamed": ("ok", "Configuration renamed."),                             # 300r
    "duplicate": ("error", "A configuration with that name already exists."),
    "bad_name": ("error", "The name was not accepted (1-200 characters)."),
    "unavailable": ("error", "The configuration is no longer available."),
}
FIELD_ERRORS = {
    "integer": "Enter a whole number.",
    "number": "Enter a number.",
    "range": "The value is outside the allowed range.",
    "required": "A value is required.",
    "choice": "Choose one of the options.",
    "list": "Enter whole numbers separated by commas.",
    # 301a: a share slider left at the class's current share.
    "unchanged": "Move the slider towards 50 %, or untick the sampling methods.",
}


SHARE_FIELDS = {"over": ("mode.oversampling_share", "oversamplers", "NOG"),
                "under": ("mode.undersampling_share", "undersamplers", "NUG")}


def unchanged_shares(settings: dict, shares: dict) -> list:
    """301a (agreed 2026-11-24): the roles ("over", "under") whose chosen
    sampling would do nothing: a method that uses the share is ticked, but the
    slider is still at the class's current share."""
    from JBGSampling import OVERSAMPLERS_WITH_SHARE, UNDERSAMPLERS_WITH_SHARE, share_unchanged
    if not shares:
        return []
    mode = settings.get("mode") or {}
    found = []
    for role, (key, listed, none) in SHARE_FIELDS.items():
        chosen = set(mode.get(listed) or [])
        uses = OVERSAMPLERS_WITH_SHARE if role == "over" else UNDERSAMPLERS_WITH_SHARE
        if ("ALL" in chosen or chosen & uses) and \
                share_unchanged(mode.get(key.split(".", 1)[1]), shares, role):
            found.append(role)
    return found


def _number(text: str, kind: str):
    text = text.strip().replace(" ", "")
    if kind == "integer":
        return int(text)
    return float(text.replace(",", "."))          # decimal comma, as typed in Swedish


def convert_form(schema: dict, form) -> tuple[dict, dict]:
    """Turn submitted form values into the user view; return (settings, errors)."""
    settings, errors = {}, {}
    for field in schema["fields"]:
        key, kind = field["key"], field["kind"]
        if kind == "parameters":
            continue
        section, name = key.split(".", 1)
        form_key = "f:" + key
        if field.get("inactive") and form_key not in form:
            continue        # 299h: not shown, not posted: the stored value stays
        raw = form.get(form_key)
        value = None
        try:
            if kind == "boolean":
                value = raw is not None
            elif kind == "multi_choice":
                values = form.getlist(form_key)
                allowed = {option["value"] for option in field["options"]}
                if field.get("allows_all") and ("ALL" in values or (values and set(values) == allowed)):
                    # 293c rules 1, 3 and 5: "All" (or every box) is sent as ALL only.
                    value = ["ALL"]
                elif any(v not in allowed for v in values):
                    raise LookupError("choice")
                else:
                    value = values or (None if field["nullable"] else [])
            elif kind == "columns":
                # Checkbox lists send one value each; the text fallback sends
                # one comma-separated value. Both become one list of names.
                value = [part.strip() for v in form.getlist(form_key)
                         for part in str(v).split(",") if part.strip()]
            elif kind == "choice":
                allowed = {option["value"] for option in field["options"]}
                if raw not in allowed:
                    raise LookupError("choice")
                value = raw
            elif kind in ("integer", "number", "share", "percent"):   # 301a, 303t: in percent
                text = (raw or "").strip()
                if not text:
                    if not field["nullable"]:
                        raise LookupError("required")
                else:
                    try:
                        value = _number(text, kind)
                    except ValueError:
                        raise LookupError(kind) from None
                    if ("minimum" in field and value < field["minimum"]) or \
                            ("maximum" in field and value > field["maximum"]):
                        raise LookupError("range")
            elif kind == "integer_list":
                text = (raw or "").strip()
                try:
                    value = [int(part) for part in text.replace(";", ",").split(",") if part.strip()]
                except ValueError:
                    raise LookupError("list") from None
                if not value and field["nullable"]:
                    value = None
            else:                                       # text, column
                value = (raw or "").strip()
        except LookupError as error:
            errors[key] = str(error.args[0])
            continue
        settings.setdefault(section, {})[name] = value

    parameters = {}
    for algorithm, specs in schema["model_parameters"].items():
        for spec in specs:
            form_key = f"p:{algorithm}:{spec['name']}"
            raw = (form.get(form_key) or "").strip()
            if not raw:
                continue                                 # the default applies
            try:
                if spec["kind"] == "choice":
                    match = [o for o in spec["options"] if str(o) == raw]
                    if not match:
                        raise LookupError("choice")
                    value = match[0]
                else:
                    try:
                        value = _number(raw, "integer" if spec["kind"] == "int" else "number")
                    except ValueError:
                        raise LookupError("integer" if spec["kind"] == "int" else "number") from None
                    if not (spec["minimum"] <= value <= spec["maximum"]):
                        raise LookupError("range")
            except LookupError as error:
                errors[form_key] = str(error.args[0])
                continue
            parameters.setdefault(algorithm, {})[spec["name"]] = value
    settings.setdefault("mode", {})["model_parameters"] = parameters
    return settings, errors


# 298b: every group in pipeline order (the schema's order), replacing 293c's
# essentials first. 298c (asked 2026-11-11): every section starts closed; a
# section with a refused value opens, and jbg.js reopens the sections that
# were open when the form was saved.
OPEN_GROUPS = ()


# 298d: the lists of sampling methods and the single, older fields they fall
# back to when empty (JBGSampling.sampling_names in Config).
SAMPLING_FALLBACKS = (("oversamplers", "oversampler"), ("undersamplers", "undersampler"))


def effective_sampling(settings: dict, stored: dict | None) -> dict:
    """The settings as a run uses them: an empty sampling list shows the
    single method the engine falls back to (from the complete ``stored``
    settings; by default no sampling), so the form shows it ticked. Saving
    then stores it in the list."""
    mode = dict(settings.get("mode") or {})
    fallback = (stored or {}).get("mode") or {}
    for listed, single in SAMPLING_FALLBACKS:
        if not mode.get(listed) and fallback.get(single):
            mode[listed] = [fallback[single]]
    return dict(settings, mode=mode)


def combinations(schema: dict, values: dict) -> int:
    """Spot-check combinations: algorithms x scalers x reductions x
    oversamplers x undersamplers ("ALL" counts every option)."""
    total = 1
    for field in schema["fields"]:
        if not field.get("allows_all"):
            continue
        section, name = field["key"].split(".", 1)
        chosen = (values.get(section) or {}).get(name)
        if chosen and "ALL" in chosen:
            total *= len(field["options"])
        elif chosen:
            total *= len(chosen)
    return total


def add_configuration_tab(app, *, principal_dependency, render, redirect, active_project,
                          configurations, datasets, inspection) -> None:
    from JBGConfigSchema import configuration_schema
    from JBGConfigurationService import (ConfigurationChanged, ConfigurationNameConflict,
                                         ConfigurationUnavailable, InvalidConfiguration,
                                         _server_template)
    from JBGProjectService import ProjectUnavailable
    from JBGWebUI import request_language, translator

    def page(request, principal, *, configuration="", values=None, field_errors=None,
             form_message=None, status_code=200):
        owner = principal.principal_key
        project = active_project(request, owner)
        context = {"no_project": project is None, "items": [], "selected": None,
                   "schema": None, "values": values, "field_errors": field_errors or {},
                   "form_message": form_message, "combinations": None,
                   "open_groups": OPEN_GROUPS,
                   "field_error_texts": FIELD_ERRORS, "tab_messages": MESSAGES,
                   # 295b2: the configuration chosen for runs (shown, not just opened).
                   "chosen_id": request.cookies.get(CONFIGURATION_COOKIE)}
        if project is not None:
            pid = project["project_id"]
            try:
                items = configurations.list(owner, pid)
            except ProjectUnavailable:
                items = []
            context["items"] = items
            selected = next((c for c in items if c["configuration_id"] == configuration), None)
            context["selected"] = selected
            if selected is not None:
                try:                                                       # 301v
                    context["copy_targets"] = configurations.copy_targets(owner, pid)
                except Exception:
                    context["copy_targets"] = []
                language = request_language(request)
                context["schema"] = configuration_schema(project["source"], translator(language),
                                                         _server_template())
                context["unsaved"] = values is not None          # 299d: a refused save
                if values is None:
                    try:
                        stored = configurations.stored_settings(owner, pid,
                                                                selected["configuration_id"])
                    except Exception:
                        stored = None
                    context["values"] = effective_sampling(selected["settings"], stored)
                    # 301a: the removed undersampling presets as Random with a share.
                    from JBGSampling import convert_undersampling_presets
                    context["values"] = dict(context["values"], mode=convert_undersampling_presets(
                        context["values"].get("mode") or {}))
                context["combinations"] = combinations(context["schema"], context["values"])
                # 298c: the Dark Numbers formula, and where the target classes come from.
                from JBGWebUIDarkNumbers import calculation_type, formula_cards
                cards = formula_cards(translator(language))
                context["dark_cards"] = cards
                context["dark_type"] = calculation_type(cards, context["values"])
                active, roles = training_roles(principal, pid)
                # 301z: the Dark Number value column is one of the numeric columns.
                context["value_columns"] = roles.by_role("numeric") if roles is not None else []
                # 302b: with "Pass on metadata", also the columns the model does not use.
                context["value_meta_columns"] = roles.by_role("ignored") if roles is not None else []
                # 303w: stratify the Dark Numbers over a categorical or group column.
                context["stratify_columns"] = (roles.by_role("categorical") + roles.by_role("group")
                                               if roles is not None else [])
                context["class_source"] = (
                    {"project_id": pid, "dataset_id": active["dataset_id"],
                     "column": roles.class_column, "dataset": active["name"]}
                    if roles is not None and roles.class_column else None)
                # 298g: the group column is the dataset's "group" column role.
                context["group_column"] = roles.group_column if roles is not None else None
                # 298e: the pipeline picture in the left panel.
                from JBGWebUIPipeline import CROSS_VALIDATED, pipeline_steps
                steps = pipeline_steps(context["schema"], context["values"],
                                       translate=translator(language), language=language,
                                       dataset_name=active["name"] if active else "",
                                       roles=roles)
                first = next(i for i, s in enumerate(steps) if s["key"] in CROSS_VALIDATED)
                last = max(i for i, s in enumerate(steps) if s["key"] in CROSS_VALIDATED)
                context["pipeline"] = {"before": steps[:first], "cv": steps[first:last + 1],
                                       "after": steps[last + 1:]}
        return render(request, principal, "configuration.html", "configuration",
                      status_code=status_code, **context)

    def class_shares_for(principal, pid) -> dict:
        """301a: the shares of the active training dataset's smallest and
        largest classes, and the standard values; empty when they cannot be
        read (then the save is not checked)."""
        from JBGSampling import class_shares
        active, roles = training_roles(principal, pid)
        if active is None or roles is None or not roles.class_column:
            return {}
        try:
            distribution = inspection.class_distribution(principal, pid, active["dataset_id"],
                                                         roles.class_column)
        except Exception:
            return {}
        return class_shares({str(c["value"]): c["count"]
                             for c in distribution.get("classes") or []})

    def training_roles(principal, pid):
        """The active training dataset and its roles (either may be None).

        298c: the class column names the target classes; the classes
        themselves are read by the browser (the existing class-distribution
        endpoint) when the Dark Numbers section is opened, so a large SQL
        table does not slow down every page. 298g: the roles name the group
        column."""
        try:
            active = next((d for d in datasets.list(principal.principal_key, pid)
                           if d.get("active_training")), None)
            roles = (inspection.get_roles(principal, pid, active["dataset_id"])
                     if active else None)
        except Exception:
            return None, None
        return active, roles

    def project_id(request, principal):
        project = active_project(request, principal.principal_key)
        return None if project is None else project["project_id"]

    def remember(response, configuration_id):
        response.set_cookie(CONFIGURATION_COOKIE, configuration_id, httponly=True,
                            samesite="lax", path="/ui")
        return response

    @app.get("/ui/configuration", response_class=HTMLResponse, include_in_schema=False)
    def configuration_tab(request: Request, configuration: str = "",
                          principal=Depends(principal_dependency)):
        if not configuration:
            configuration = request.cookies.get(CONFIGURATION_COOKIE, "")
        return page(request, principal, configuration=configuration)

    @app.post("/ui/configuration", include_in_schema=False)
    def create(request: Request, name: str = Form(""), principal=Depends(principal_dependency)):
        pid = project_id(request, principal)
        if pid is None:
            return redirect("/ui/configuration")
        try:
            created = configurations.create(principal.principal_key, pid, name=name, settings={})
        except ConfigurationNameConflict:
            return redirect("/ui/configuration", message="duplicate")
        except (ValueError, TypeError, ProjectUnavailable):
            return redirect("/ui/configuration", message="bad_name")
        return remember(redirect("/ui/configuration", configuration=created["configuration_id"],
                                 message="created"), created["configuration_id"])

    @app.post("/ui/configuration/{configuration_id}/select", include_in_schema=False)
    def select(request: Request, configuration_id: str, principal=Depends(principal_dependency)):
        pid = project_id(request, principal)
        try:
            if pid is None:
                raise ConfigurationUnavailable("configuration unavailable")
            configurations.get(principal.principal_key, pid, configuration_id)
        except (ConfigurationUnavailable, ProjectUnavailable):
            return redirect("/ui/configuration", message="unavailable")
        return remember(redirect("/ui/configuration", configuration=configuration_id,
                                 message="selected"), configuration_id)

    @app.post("/ui/configuration/{configuration_id}/copy", include_in_schema=False)
    def copy(request: Request, configuration_id: str, target_project_id: str = Form(""),
             name: str = Form(""), principal=Depends(principal_dependency)):
        """301v: the latest settings as a new configuration in another project."""
        pid = project_id(request, principal)
        if pid is None:
            return redirect("/ui/configuration")
        try:
            configurations.copy_to(principal.principal_key, pid, configuration_id,
                                   target_project_id=target_project_id, name=name)
        except ConfigurationNameConflict:
            return redirect("/ui/configuration", configuration=configuration_id,
                            message="copy_duplicate")
        except (ConfigurationUnavailable, ProjectUnavailable):
            return redirect("/ui/configuration", message="unavailable")
        except (ValueError, TypeError):
            return redirect("/ui/configuration", configuration=configuration_id,
                            message="copy_refused")
        return redirect("/ui/configuration", configuration=configuration_id, message="copied")

    @app.post("/ui/configuration/{configuration_id}/rename", include_in_schema=False)
    def rename(request: Request, configuration_id: str, name: str = Form(""),
               principal=Depends(principal_dependency)):
        """300r (asked 2026-11-23): a new name, without a new version."""
        pid = project_id(request, principal)
        if pid is None:
            return redirect("/ui/configuration")
        try:
            configurations.rename(principal.principal_key, pid, configuration_id, name=name)
        except ConfigurationNameConflict:
            return redirect("/ui/configuration", configuration=configuration_id,
                            message="duplicate")
        except (ConfigurationUnavailable, ProjectUnavailable):
            return redirect("/ui/configuration", message="unavailable")
        except (ValueError, TypeError):
            return redirect("/ui/configuration", configuration=configuration_id,
                            message="bad_name")
        return redirect("/ui/configuration", configuration=configuration_id, message="renamed")

    @app.post("/ui/configuration/{configuration_id}", response_class=HTMLResponse,
              include_in_schema=False)
    async def save(request: Request, configuration_id: str,
                   principal=Depends(principal_dependency)):
        pid = project_id(request, principal)
        if pid is None:
            return redirect("/ui/configuration")
        project = active_project(request, principal.principal_key)
        form = await request.form()
        language = request_language(request)
        schema = configuration_schema(project["source"], translator(language), _server_template())
        settings, errors = convert_form(schema, form)
        try:
            expected = int(form.get("expected_version", ""))
        except ValueError:
            expected = 0
        if errors:
            return page(request, principal, configuration=configuration_id,
                        values=_merged(settings, schema), field_errors=errors,
                        form_message="fields", status_code=422)
        # 301a (agreed 2026-11-24): ticked sampling with a slider left at the
        # class's current share would do nothing. Ask the user to move it or
        # untick, or use the standard values.
        shares = class_shares_for(principal, pid)
        unchanged = unchanged_shares(settings, shares)
        if unchanged and form.get("sampling_standard"):
            for role in unchanged:
                key = SHARE_FIELDS[role][0].split(".", 1)[1]
                settings["mode"][key] = round(shares["standard_" + role], 1)
        elif unchanged:
            return page(request, principal, configuration=configuration_id,
                        values=_merged(settings, schema),
                        field_errors={SHARE_FIELDS[role][0]: "unchanged" for role in unchanged},
                        form_message="sampling", status_code=422)
        try:
            configurations.save(principal.principal_key, pid, configuration_id,
                                settings=settings, expected_version=expected)
        except ConfigurationChanged:
            return page(request, principal, configuration=configuration_id,
                        values=_merged(settings, schema), form_message="changed",
                        status_code=409)
        except InvalidConfiguration:
            return page(request, principal, configuration=configuration_id,
                        values=_merged(settings, schema), form_message="invalid",
                        status_code=422)
        except (ConfigurationUnavailable, ProjectUnavailable):
            return redirect("/ui/configuration", message="unavailable")
        return remember(redirect("/ui/configuration", configuration=configuration_id,
                                 message="saved"), configuration_id)


def _merged(settings: dict, schema: dict) -> dict:
    """Submitted values for redisplay; fields that failed fall back to empty."""
    values = {}
    for field in schema["fields"]:
        section, name = field["key"].split(".", 1)
        values.setdefault(section, {})[name] = settings.get(section, {}).get(name)
    values["mode"]["model_parameters"] = settings.get("mode", {}).get("model_parameters", {})
    return values
