"""Owner-bound configuration service for the HTTP API (revision 286c).

Agreed (BACKLOG item 2, decision 5): the server owns the SQL host, ODBC driver,
credentials, model paths, SMTP server, the source type and the data location;
a client cannot set them, and sending them changes nothing. Everything else
(algorithms, column roles, sampling, validation, Dark Numbers, ...) belongs to
the user. Every configuration is validated with the existing Config loader
before it is stored, so an invalid configuration can never be saved.

The data location is not part of a configuration: a run adds the chosen
dataset when it starts (BACKLOG item 3). CSV configurations are therefore
validated with a placeholder dataset reference that is never stored.

Clients see and send a "user view": the sections without server-owned keys.
On save, keys that are not sent keep their current values.
"""
from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
from typing import Any

from JBGApplicationContracts import DataSourceKind
from JBGConfigurations import (Configuration, ConfigurationRepository,
                               ConfigurationVersionConflict, DuplicateConfigurationName)
from JBGDatasets import DatasetRepository
from JBGProjectService import ProjectService

USER_SECTIONS = ("connection", "mode", "io", "debug", "mail")
SERVER_OWNED = {
    "connection": frozenset({"odbc_driver", "host", "trusted_connection", "sql_username",
                             "sql_password", "data_catalog", "data_table",
                             # 293c: column roles belong to the dataset (decision A).
                             "id_column", "class_column", "data_numerical_columns",
                             "data_text_columns"}),
    "io": frozenset({"model_path", "model_name"}),
    # 293a2/293c: belong to the dataset with its column roles (decision A).
    "mode": frozenset({"categorical_limit", "category_text_columns",
                       "excluded_predictor_columns",
                       # 298d: only the lists of sampling methods are settings; the
                       # single, older fields keep their stored value (the engine's
                       # fallback when a list is empty).
                       "oversampler", "undersampler",
                       # 298g: from the dataset's "group" column role at run time.
                       "validation_group_column",
                       # 298h: from the dataset's "date" column roles at run time.
                       "date_columns"}),
    "mail": frozenset({"smtp_server"}),
}
_PLACEHOLDER_ID = "00000000-0000-4000-8000-000000000000"


class ConfigurationUnavailable(LookupError):
    """Unknown configuration (or version), or one of another user's project."""


class ConfigurationNameConflict(ValueError):
    """The project already has a configuration with that name."""


class ConfigurationChanged(ValueError):
    """Someone saved a newer version; reload before saving."""


class InvalidConfiguration(ValueError):
    """The settings are not a valid JBG configuration (fixed message, no values)."""


def _server_template() -> dict:
    """Server defaults for a new configuration (no credentials, no data location)."""
    from Config import Config
    template = Config()._config_to_json(username="")
    # 298d: no group column until the user chooses one (the engine's default,
    # "iafId", is a column of the Voila GUI's own data; unchanged there).
    template["mode"]["validation_group_column"] = ""
    return template


def with_later_defaults(settings: dict) -> dict:
    """300o (reported 2026-11-20): a configuration saved before a setting
    existed gets that setting's default (Config.LATER_KEYS), as a run already
    did when it loaded the configuration. The Configuration tab showed such a
    setting empty and refused to save it."""
    from Config import Config
    filled = copy.deepcopy(settings)
    for section, defaults in Config.LATER_KEYS.items():
        values = filled.get(section)
        if isinstance(values, dict):
            for key, default in defaults.items():
                values.setdefault(key, copy.deepcopy(default))
    return filled


def user_view(settings: dict) -> dict:
    """The part of a stored configuration that belongs to the user."""
    settings = with_later_defaults(settings)                               # 300o
    view = {}
    for section in USER_SECTIONS:
        owned = SERVER_OWNED.get(section, frozenset())
        view[section] = {key: value for key, value in settings[section].items()
                         if key not in owned}
    return view


def _merge(base: dict, changes: Any) -> dict:
    """Apply user changes to ``base``; server-owned keys are ignored silently."""
    if not isinstance(changes, dict):
        raise InvalidConfiguration("configuration settings must be a JSON object")
    merged = copy.deepcopy(base)
    for section, values in changes.items():
        if section in ("schema_version", "name", "data_source"):
            continue                                         # server-owned, ignored
        if section not in USER_SECTIONS:
            raise InvalidConfiguration("unknown configuration section")
        if not isinstance(values, dict):
            raise InvalidConfiguration("configuration sections must be JSON objects")
        owned = SERVER_OWNED.get(section, frozenset())
        for key, value in values.items():
            if key in owned:
                continue                                     # server-owned, ignored
            if key not in merged[section]:
                raise InvalidConfiguration("unknown configuration setting")
            merged[section][key] = value
    return merged


def _normalized(settings: dict, project) -> dict:
    """Apply server-owned values, validate with Config, return the stored form."""
    from Config import Config
    template = _server_template()
    candidate = copy.deepcopy(settings)
    candidate["schema_version"] = template["schema_version"]
    candidate["name"] = project.project_id               # the stable identity
    for section, keys in SERVER_OWNED.items():
        for key in keys:
            candidate[section][key] = template[section][key]
    candidate["data_source"] = dict(template["data_source"], kind=project.source.value)

    probe = copy.deepcopy(candidate)
    if project.source is DataSourceKind.CSV:
        # Validation only: a CSV configuration needs a dataset reference, which
        # a run supplies later. The placeholder is never stored.
        probe["data_source"].update(dataset_id=_PLACEHOLDER_ID, artifact_id=_PLACEHOLDER_ID)
    try:
        with tempfile.TemporaryDirectory(prefix="jbg_cfg_") as folder:
            path = Path(folder) / "configuration.json"
            path.write_text(json.dumps(probe), encoding="utf-8")
            loaded = Config.load_config_from_json(path)
    except Exception:
        # Loader messages may contain values or temporary paths: never echo them.
        raise InvalidConfiguration("configuration is invalid") from None

    stored = loaded._config_to_json(username="")        # normalized, password blank
    # 293c: keep "ALL" as entered; the loader expands it whenever the
    # configuration is used, so later codes are included too.
    from Config import Config as _Config
    for key in _Config.ALL_EXPANDABLE:
        value = candidate["mode"].get(key)
        if isinstance(value, list) and _Config.ALL_CODE in value:
            stored["mode"][key] = [_Config.ALL_CODE]
    for section, keys in SERVER_OWNED.items():
        for key in keys:
            stored[section][key] = template[section][key]
    stored["data_source"] = candidate["data_source"]
    stored["name"] = project.project_id
    return stored


def configuration_response(configuration: Configuration) -> dict[str, Any]:
    return {"configuration_id": configuration.configuration_id,
            "project_id": configuration.project_id, "name": configuration.name,
            "version": configuration.version, "settings": user_view(configuration.settings),
            "created_at": configuration.created_at.isoformat(),
            "updated_at": configuration.updated_at.isoformat()}


class ConfigurationService:
    def __init__(self, repository: ConfigurationRepository, projects: ProjectService, *,
                 datasets: DatasetRepository | None = None) -> None:
        if not isinstance(repository, ConfigurationRepository):
            raise TypeError("ConfigurationRepository required")
        if not isinstance(projects, ProjectService):
            raise TypeError("ProjectService required")
        if datasets is not None and not isinstance(datasets, DatasetRepository):
            raise TypeError("DatasetRepository required")
        self._repository = repository
        self._projects = projects
        self._datasets = datasets

    def list(self, owner: str, project_id: str) -> list[dict[str, Any]]:
        self._projects.require(owner, project_id)
        return [configuration_response(c)
                for c in self._repository.list_for_project(owner, project_id)]

    def get(self, owner: str, project_id: str, configuration_id: str,
            version: int | None = None) -> dict[str, Any]:
        self._projects.require(owner, project_id)
        try:
            return configuration_response(self._repository.get_owned(
                owner, project_id, configuration_id, version=version))
        except KeyError:
            raise ConfigurationUnavailable("configuration unavailable") from None

    def stored_settings(self, owner: str, project_id: str, configuration_id: str,
                        version: int | None = None) -> dict:
        """Complete stored schema-v2 settings, for run submission (item 3)."""
        self._projects.require(owner, project_id)
        try:
            return self._repository.get_owned(owner, project_id, configuration_id,
                                              version=version).settings
        except KeyError:
            raise ConfigurationUnavailable("configuration unavailable") from None

    def stored_configuration(self, owner: str, project_id: str, configuration_id: str,
                             version: int | None = None) -> Configuration:
        """The stored record (settings and version number), for run submission."""
        self._projects.require(owner, project_id)
        try:
            return self._repository.get_owned(owner, project_id, configuration_id,
                                              version=version)
        except KeyError:
            raise ConfigurationUnavailable("configuration unavailable") from None

    def _active_roles(self, owner, project_id):
        if self._datasets is not None:
            try:
                active = [d for d in self._datasets.list_for_project(owner, project_id, limit=1000)
                          if d.active_training]
                if active:
                    return self._datasets.get_roles(owner, project_id, active[0].dataset_id)
            except KeyError:
                self._projects.require(owner, project_id)
        return None

    def export_json(self, owner: str, project_id: str, configuration_id: str,
                    version: int | None = None, *, include_dataset: bool = False) -> str:
        """302h: export an owner-checked, saved configuration revision."""
        from JBGPortableConfiguration import export_configuration
        project = self._projects.require(owner, project_id)
        record = self.stored_configuration(owner, project_id, configuration_id, version)
        return export_configuration(name=record.name, version=record.version,
                                    source=project.source.value,
                                    settings=with_later_defaults(record.settings),
                                    dataset_roles=self._active_roles(owner, project_id) if include_dataset else None)

    def _prepare_import(self, owner: str, project_id: str, *, name: str,
                        document: dict, column_mapping=None) -> tuple[dict, list[str]]:
        """302i: validate without writing, using only destination defaults.

        Stored roles can be checked without connecting to SQL or reading CSV.
        Class support, actual column types and data-dependent feasibility still
        require the normal dataset/run validation. Warnings are not a run permit.
        """
        from JBGPortableConfiguration import (decode_configuration, InvalidPortableConfiguration,
                                              dataset_reference, remap_settings)
        project = self._projects.require(owner, project_id)
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 200:
            raise InvalidConfiguration("configuration name must contain 1-200 characters")
        roles = self._active_roles(owner, project_id)
        try:
            changes = decode_configuration(document, source=project.source.value)
            warnings = remap_settings(changes, dataset_reference(document), roles, column_mapping)
        except InvalidPortableConfiguration as error:
            raise InvalidConfiguration(str(error)) from None
        template = _server_template()
        stored = _normalized(_merge(template, changes), project)
        mode = stored["mode"]
        if project.source is DataSourceKind.CSV and mode["train"] and mode["predict"]:
            warnings.append("csv_training_with_prediction")
        if roles is None:
            warnings.append("dataset_roles_unavailable")
        else:
            if (mode.get("grouped_cross_validation")
                    or mode.get("holdout_split_mode") == "person_disjoint") and not roles.group_column:
                warnings.append("group_column_required")
            # The value column can be excluded from predictors, so the role
            # mapping alone cannot establish that it is absent or nonnumeric.
            if (mode.get("dark_number_value_column")
                    and mode["dark_number_value_column"] not in roles.as_mapping()):
                warnings.append("dark_number_value_column_unverified")
            if (mode.get("dark_number_stratify_by")                        # 303w
                    and mode["dark_number_stratify_by"] not in roles.as_mapping()):
                warnings.append("dark_number_stratify_by_unverified")
        if mode.get("calculate_dark_numbers") and mode.get("dark_number_target"):
            warnings.append("dark_number_target_unverified")
        return stored, warnings

    def preview_import(self, owner: str, project_id: str, *, name: str,
                       document: dict, column_mapping=None) -> dict:
        """Validate and show the normalized target settings, without saving."""
        stored, warnings = self._prepare_import(owner, project_id, name=name, document=document, column_mapping=column_mapping)
        return {"name": name.strip(), "settings": user_view(stored), "warnings": warnings,
                "dataset_validation": "pending"}

    def import_json(self, owner: str, project_id: str, *, name: str,
                    document: dict, column_mapping=None) -> dict:
        """Import only as a new configuration; never replace or start a run."""
        stored, warnings = self._prepare_import(owner, project_id, name=name, document=document, column_mapping=column_mapping)
        result = self._create_stored(owner, project_id, name, stored)
        return dict(result, warnings=warnings, dataset_validation="pending")

    def create(self, owner: str, project_id: str, *, name: str,
               settings: dict) -> dict[str, Any]:
        project = self._projects.require(owner, project_id)
        template = _server_template()
        if project.source is DataSourceKind.CSV:
            # 294a: CSV training runs cannot also predict, so CSV
            # configurations start with prediction switched off.
            template["mode"]["predict"] = False
        stored = _normalized(_merge(template, settings), project)
        return self._create_stored(owner, project_id, name, stored)

    def _create_stored(self, owner: str, project_id: str, name: str, stored: dict) -> dict:
        try:
            created = self._repository.create(owner, project_id, name, stored)
        except DuplicateConfigurationName:
            raise ConfigurationNameConflict("configuration name already exists") from None
        return configuration_response(created)

    def copy_targets(self, owner: str, project_id: str) -> list[dict[str, Any]]:
        """301v: the owner's other projects a configuration can be copied to:
        those with the same source (CSV or SQL), since some settings depend on it."""
        source = self._projects.require(owner, project_id).source.value
        return [p for p in self._projects.list(owner, limit=500)
                if p["project_id"] != project_id and p.get("source") == source]

    def copy_to(self, owner: str, project_id: str, configuration_id: str, *,
                target_project_id: str, name: str) -> dict[str, Any]:
        """301v (asked as "copy a configuration to another project"): the
        configuration's latest settings as a new configuration in another of
        the owner's projects of the same source. The copy starts at version 0
        with its own history; the original is not changed."""
        source = self._projects.require(owner, project_id).source
        target = self._projects.require(owner, target_project_id)
        if target.project_id == project_id or target.source is not source:
            raise InvalidConfiguration("the target project must be another project of the same source")
        settings = with_later_defaults(self.stored_settings(owner, project_id, configuration_id))
        return self.create(owner, target_project_id, name=name, settings=settings)

    def save(self, owner: str, project_id: str, configuration_id: str, *,
             settings: dict, expected_version: int) -> dict[str, Any]:
        project = self._projects.require(owner, project_id)
        current = with_later_defaults(
            self.stored_settings(owner, project_id, configuration_id))        # 300o
        stored = _normalized(_merge(current, settings), project)
        try:
            saved = self._repository.save(owner, project_id, configuration_id, stored,
                                          expected_version=expected_version)
        except ConfigurationVersionConflict:
            raise ConfigurationChanged("configuration changed; reload before saving") from None
        except KeyError:
            raise ConfigurationUnavailable("configuration unavailable") from None
        return configuration_response(saved)

    def rename(self, owner: str, project_id: str, configuration_id: str, *,
               name: str) -> dict[str, Any]:
        """300r: a new name, without a new version; runs show the current name."""
        self._projects.require(owner, project_id)
        try:
            renamed = self._repository.rename(owner, project_id, configuration_id, name)
        except DuplicateConfigurationName:
            raise ConfigurationNameConflict("configuration name already exists") from None
        except KeyError:
            raise ConfigurationUnavailable("configuration unavailable") from None
        return configuration_response(renamed)
