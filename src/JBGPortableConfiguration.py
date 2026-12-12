"""Versioned, data-only interchange for saved web configurations (302h).

The envelope is independent of Config's internal schema and database revisions.
Only recognised web ML settings and optional descriptive roles travel; dataset
and environment bindings do not.
"""
from __future__ import annotations

import copy
import json
from datetime import datetime, timezone

from JBGSampling import convert_undersampling_presets
from JBGVersion import APP_VERSION

FORMAT = "jbg-configuration"
SCHEMA_VERSION = 1  # ordinary configuration-only export
DATASET_SCHEMA_VERSION = 2
# Freeze the v1 allowlist: a future GUI field must be reviewed before it travels.
# A regression test compares it with the current web schema.
PORTABLE_FIELDS = {
    "mode": frozenset("""
        algorithm calculate_dark_numbers calculate_feature_importance
        dark_number_alpha dark_number_c_max dark_number_c_warning
        dark_number_flip_fraction dark_number_flip_repeats dark_number_method
        dark_number_sampling_policy dark_number_standard_estimator
        dark_number_stratify_by dark_number_target dark_number_value_column dark_number_value_counted
        dark_number_value_iterations
        dark_number_value_method dark_number_value_sample_rows
        dark_number_value_selection decision_policy
        experimental_perturbed_dark_number_fallback feature_importance_repeats
        feature_search_catboost_class_weight feature_search_catboost_iterations
        feature_search_inner_folds feature_search_linear_c
        feature_search_linear_max_iterations feature_search_max_evaluations
        feature_search_min_gain feature_search_model_type
        feature_search_non_linear_alpha feature_search_non_linear_hidden_layers
        feature_search_non_linear_learning_rate
        feature_search_non_linear_max_iterations feature_search_outer_folds
        feature_search_oversampling feature_search_preset feature_search_reduction
        feature_search_refine_rounds feature_search_scaler feature_search_sizes
        feature_search_top_sets feature_search_tree_class_weight
        feature_search_tree_estimator feature_search_tree_max_depth
        feature_search_tree_min_samples_leaf feature_search_tree_n_estimators
        feature_search_tree_positive_threshold feature_search_trials
        feature_selection grouped_cross_validation hex_encode holdout_split_mode
        max_iterations mispredicted model_benchmark_150 model_parameters ngram_range
        num_selected_features oversamplers oversampling_share predict preprocessor
        probability_threshold scoring test_size threshold_diagnostics train
        undersamplers undersampling_share use_categorization use_metas
        use_stop_words
    """.split()),
    "io": frozenset({"verbose"}),
    "debug": frozenset({"on", "data_limit"}),
}


def export_configuration(*, name: str, version: int, source: str, settings: dict, dataset_roles=None) -> str:
    """Encode a saved configuration (with later defaults already filled).

    Materialize legacy sampler fallbacks before filtering server-owned fields.
    Keep ALL selectors, nulls and parameter overrides in their stored form.
    """
    mode = convert_undersampling_presets(settings["mode"])
    for plural, scalar, default in (("oversamplers", "oversampler", "NOG"),
                                    ("undersamplers", "undersampler", "NUG")):
        if not mode.get(plural):
            mode[plural] = [mode.get(scalar) or default]
    sections = {"mode": mode, "io": settings["io"], "debug": settings["debug"]}
    portable = {section: {key: copy.deepcopy(values[key])
                          for key in sorted(PORTABLE_FIELDS[section]) if key in values}
                for section, values in sections.items()}
    envelope = {
        "format": FORMAT,
        "schema_version": SCHEMA_VERSION,
        "application_version": APP_VERSION,
        "metadata": {"name": name, "configuration_version": version,
                     "exported_at": datetime.now(timezone.utc).isoformat()},
        "source_type": source,
        "configuration": portable,
    }
    if dataset_roles is not None:
        envelope["schema_version"] = DATASET_SCHEMA_VERSION
        envelope["dataset_reference"] = {"columns": dataset_roles.as_mapping(),
                                         "categorical_limit": dataset_roles.categorical_limit}
    payload = json.dumps(envelope, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if len(payload.encode("utf-8")) > 256 * 1024:
        _invalid("portable configuration exceeds 256 KiB")
    return payload


class InvalidPortableConfiguration(ValueError):
    """Fixed, value-free errors for untrusted interchange documents."""


def _invalid(message):
    raise InvalidPortableConfiguration(message)


def decode_configuration(document: dict, *, source: str) -> dict:
    """Validate the v1/v2 envelope and return a detached set of portable settings.

    This is deliberately stricter than the ordinary partial settings API. A
    snapshot must contain every v1 field; no unrecognised keys, credential
    fields or silent default substitution. The target supplies all other fields.
    Config's loader remains responsible for cross-field/engine validation.
    """
    if not isinstance(document, dict):
        _invalid("portable configuration must be a JSON object")
    try:
        encoded = json.dumps(document, allow_nan=False, ensure_ascii=False)
        size = len(encoded.encode("utf-8"))
    except (TypeError, ValueError, OverflowError, RecursionError):
        _invalid("portable configuration must contain finite JSON values")
    if size > 256 * 1024:
        _invalid("portable configuration exceeds 256 KiB")
    if document.get("format") != FORMAT:
        _invalid("unknown portable configuration format")
    if type(document.get("schema_version")) is not int or document["schema_version"] not in (SCHEMA_VERSION, DATASET_SCHEMA_VERSION):
        _invalid("unsupported portable configuration schema version")
    expected = {"format", "schema_version", "application_version", "metadata",
                "source_type", "configuration"}
    if document["schema_version"] == DATASET_SCHEMA_VERSION:
        expected.add("dataset_reference")
    if set(document) != expected:
        _invalid("unknown or missing portable configuration envelope fields")
    if not isinstance(document["application_version"], str):
        _invalid("invalid portable configuration metadata")
    metadata = document["metadata"]
    if (not isinstance(metadata, dict) or set(metadata) != {"name", "configuration_version", "exported_at"}
            or not isinstance(metadata["name"], str)
            or type(metadata["configuration_version"]) is not int
            or metadata["configuration_version"] < 0
            or not isinstance(metadata["exported_at"], str)):
        _invalid("invalid portable configuration metadata")
    if document["source_type"] not in ("csv", "sql") or document["source_type"] != source:
        _invalid("portable configuration source does not match the project")
    dataset_reference(document)
    settings = document["configuration"]
    if not isinstance(settings, dict) or set(settings) != set(PORTABLE_FIELDS):
        _invalid("unknown or missing portable configuration sections")
    for section, keys in PORTABLE_FIELDS.items():
        values = settings[section]
        if not isinstance(values, dict) or set(values) != keys:
            _invalid("unknown or missing portable configuration fields")

    # The existing field registry supplies types, options and bounds. Check
    # before Config's loader, which intentionally coerces legacy JSON values.
    from JBGConfigSchema import FIELDS
    from JBGModelSettings import validate as validate_parameters
    for section, values in settings.items():
        for key, value in values.items():
            field = f"{section}.{key}"
            spec = FIELDS[field]
            kind = spec["kind"]
            # The field identifier is allowlisted, never an uploaded value.
            error = f"invalid portable configuration setting: {field}"
            if value is None and spec.get("nullable") and kind != "multi_choice":
                continue
            if kind == "boolean":
                valid = type(value) is bool
            elif kind == "integer":
                valid = type(value) is int
            elif kind in ("number", "share", "percent"):                  # 303t
                valid = type(value) in (int, float)
            elif kind in ("text", "column", "choice"):
                valid = isinstance(value, str)
            elif kind == "integer_list":
                valid = isinstance(value, list) and bool(value) and all(type(v) is int for v in value)
            elif kind == "multi_choice":
                valid = isinstance(value, list) and bool(value) and all(isinstance(v, str) for v in value)
                if valid:
                    valid = len(value) == len(set(value)) and ("ALL" not in value or value == ["ALL"])
            elif kind == "parameters":
                valid = isinstance(value, dict)
                if valid:
                    try:
                        validate_parameters(value)
                    except (ValueError, TypeError, OverflowError):
                        valid = False
            else:
                valid = False
            if not valid:
                _invalid(error)
            if kind in ("choice", "multi_choice"):
                options = {code for code, _ in spec["options"]()}
                if spec.get("allows_all"):
                    options.add("ALL")
                if any(v not in options for v in ([value] if kind == "choice" else value)):
                    _invalid(error)
            if kind in ("integer", "number", "share", "percent"):          # 303t
                if (("minimum" in spec and value < spec["minimum"])
                        or ("maximum" in spec and value > spec["maximum"])):
                    _invalid(error)
    return copy.deepcopy(settings)


def dataset_reference(document):
    """Optional v2 role snapshot; never a connection or dataset identity."""
    if document.get("schema_version") != DATASET_SCHEMA_VERSION:
        return None
    from JBGDatasetRoles import DatasetRoles
    ref = document.get("dataset_reference")
    if not isinstance(ref, dict) or set(ref) != {"columns", "categorical_limit"}:
        _invalid("invalid portable dataset reference")
    try:
        return DatasetRoles.from_mapping(ref["columns"], ref["categorical_limit"])
    except (ValueError, TypeError):
        _invalid("invalid portable dataset reference")


def remap_settings(settings, reference, destination, mapping):
    """Apply explicit column renames to configuration-owned fields only.

    Dataset roles are compared, never written. Mapping is injective over the
    source role names (including implicit identity mappings).
    """
    if mapping is None:
        mapping = {}
    if not isinstance(mapping, dict) or len(mapping) > 2001 or any(
            not isinstance(k, str) or not isinstance(v, str) or not 1 <= len(v) <= 200
            for k, v in mapping.items()):
        _invalid("invalid portable column mapping")
    source = reference.as_mapping() if reference else {}
    target = destination.as_mapping() if destination else {}
    value = settings["mode"].get("dark_number_value_column")
    stratum = settings["mode"].get("dark_number_stratify_by")                 # 303w
    names = set(source) | ({value} if value else set()) | ({stratum} if stratum else set())
    if set(mapping) - names or (mapping and not destination):
        _invalid("invalid portable column mapping")
    renamed = [mapping.get(k, k) for k in names]
    if len(set(renamed)) != len(renamed):
        _invalid("portable column mapping is not one-to-one")
    for key, new in mapping.items():
        if new not in target or (key in source and source[key] != target[new]):
            _invalid("portable column mapping does not match destination roles")
    if value in mapping:
        settings["mode"]["dark_number_value_column"] = mapping[value]
    if stratum in mapping:
        settings["mode"]["dark_number_stratify_by"] = mapping[stratum]
    warnings = []
    if reference and destination:
        from JBGDatasetRoles import ROLES
        if any([mapping.get(k, k) for k in reference.by_role(role)] != destination.by_role(role)
               for role in ROLES if role != "ignored"):
            warnings.append("portable_roles_differ")
        if reference.categorical_limit != destination.categorical_limit:
            warnings.append("portable_categorical_limit_differs")
    return warnings
