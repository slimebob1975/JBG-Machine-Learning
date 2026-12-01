"""Versioned, data-only interchange for saved web configurations (302h).

The envelope is independent of Config's internal schema and database revisions.
Only recognised web ML settings travel; dataset and environment bindings do not.
"""
from __future__ import annotations

import copy
import json
from datetime import datetime, timezone

from JBGSampling import convert_undersampling_presets
from JBGVersion import APP_VERSION

FORMAT = "jbg-configuration"
SCHEMA_VERSION = 1
# Freeze the v1 allowlist: a future GUI field must be reviewed before it travels.
# A regression test compares it with the current web schema.
PORTABLE_FIELDS = {
    "mode": frozenset("""
        algorithm calculate_dark_numbers calculate_feature_importance
        dark_number_alpha dark_number_c_max dark_number_c_warning
        dark_number_flip_fraction dark_number_flip_repeats dark_number_method
        dark_number_sampling_policy dark_number_standard_estimator
        dark_number_target dark_number_value_column dark_number_value_iterations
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


def export_configuration(*, name: str, version: int, source: str, settings: dict) -> str:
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
    return json.dumps(envelope, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
