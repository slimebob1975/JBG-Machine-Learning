"""Schema of the user-owned configuration settings, for generated forms (290a).

Agreed 2026-11-05:
1. Option values are derived from code wherever they exist there (JBGMeta code
   lists, the Dark Numbers enums in Config, JBGModelSettings.REGISTRY, the
   feature-search presets). About a dozen choice fields are validated with
   inline literals in Config or at run time; their values are declared below
   and a test checks them against that code, so Config.py stays untouched.
2. Grouping, labels and help texts for every user-owned field live in FIELDS;
   a test fails if a configuration field has no entry. Swedish texts come from
   the interface catalogue (src/web/i18n/sv.po), with its completeness test.
3. Labels follow the user's language; technical option names (algorithm and
   method names, SMOTE, PCA, ...) are never translated.
4. The schema guides the form only; the Config loader validates every save.
"""
from __future__ import annotations

from typing import Callable

# Group key -> English label, in display order. 298b (agreed 2026-11-11):
# the order of the engine's pipeline, as in the Voila GUI: text processing,
# feature selection and the split before the cross-validated pipeline
# (scaling, oversampling, undersampling, dimensionality reduction, the
# algorithm), then the decision, evaluation, Dark Numbers and predictions.
# Column roles belong to the dataset (decision A) and have no group.
GROUPS = (
    ("run_type", "Run type"),
    ("text_processing", "Text processing"),
    ("feature_selection", "Feature selection"),
    ("splitting", "Data split"),
    ("scaling", "Scaling"),
    ("oversampling", "Oversampling"),
    ("undersampling", "Undersampling"),
    ("reduction", "Dimensionality reduction"),
    ("algorithms", "Algorithms"),
    ("decision", "Decision"),
    ("evaluation", "Evaluation"),
    ("dark_numbers", "Dark Numbers"),
    ("predictions", "Predictions"),
    ("advanced", "Advanced"),
)
# 298b: the configuration schema's version (2: the groups above).
SCHEMA_VERSION = 2
# 299h (agreed 2026-11-13): settings web runs do not use. They are marked
# "inactive": the form does not show them and, as they are not posted, saving
# leaves their stored values as they are (Voila reads them).
# 299i: the feature investigation is a run of the web interface, so its
# settings are used again. Only Voila's mode (manual, assisted, reuse) and its
# saved profile stay inactive: in web runs the column roles choose the
# variables, and a past investigation run takes the place of a saved profile.
# 299l (agreed 2026-11-16): the Algorithms section lists the algorithms in
# groups, sorted by name within each; what is saved is unchanged (the codes,
# "ALL" expanded on load). An algorithm not listed here goes to "Other".
ALGORITHM_GROUPS = (
    ("Linear", ("LDA", "LSVC", "LRN", "PAC", "PCN", "REC", "SGDE")),
    ("Non-linear", ("GPC", "QDA", "SVC")),
    ("Neighbours and centroids", ("KNN", "NCT", "RADN")),
    ("Naive Bayes", ("BNB", "CNB", "GNB", "MNB")),
    ("Trees", ("DTC",)),
    ("Ensemble: bagging and forests", ("BGC", "ETC", "RFCL", "SRF1")),
    ("Ensemble: boosting", ("ABC", "CBST", "GBC", "HIST")),
    ("Ensemble: voting and stacking", ("FUTS", "FUTV", "SLSV", "VOTG")),
    ("Imbalanced data", ("BABC", "BARF", "EAEC", "RUBC")),
    ("Robust to mislabelling", ("RCNT", "RLRN", "RTCL")),
    ("Neural networks", ("FLAX", "KERA", "MLP2", "MLPC", "TORA", "TORS", "TOSA", "TOSS",
                         "TOTA", "TOTS")),
    ("Special", ("DUMY", "STCL")),
)


def option_groups(options: list, groups, translate) -> list:
    """299l: options (value, label dicts) in their groups, by label within a
    group; options in no group come last under "Other"."""
    by_value = {option["value"]: option for option in options}
    placed, result = set(), []
    for label, values in groups:
        members = sorted((by_value[v] for v in values if v in by_value),
                         key=lambda option: option["label"].lower())
        placed.update(option["value"] for option in members)
        if members:
            result.append({"label": translate(label), "options": members})
    rest = sorted((o for o in options if o["value"] not in placed),
                  key=lambda option: option["label"].lower())
    if rest:
        result.append({"label": translate("Other"), "options": rest})
    return result


INACTIVE_FIELDS = frozenset({"mode.feature_selection_mode", "mode.feature_selection_profile_id"})

# Values declared here because Config (or the run) checks them inline.
INLINE_OPTIONS = {
    "mode.feature_selection_mode": ("manual", "assisted", "reuse"),
    "mode.feature_search_model_type": ("Linear", "Non-linear", "Tree", "Combination", "CatBoost"),
    "mode.feature_search_tree_estimator": ("Extra Trees", "Random Forest"),
    "mode.feature_search_tree_class_weight": ("None", "balanced", "balanced_subsample"),
    "mode.feature_search_catboost_class_weight": ("None", "Balanced"),
    "mode.feature_search_reduction": ("NOR", "PCA"),
    "mode.feature_search_oversampling": ("NOG", "RND", "SME"),
    "mode.feature_search_scaler": ("STA", "MAX"),
    "mode.dark_number_sampling_policy": ("PIPELINE", "NONE", "SMOTE", "CLEAN_SMOTE", "UNDER"),
    "mode.decision_policy": ("default", "fixed"),            # checked at run time
    "mode.holdout_split_mode": ("stratified_rows", "person_disjoint"),   # run time
}
# Words among those values that are interface text, not technical names.
OPTION_LABELS = {
    # 299y (DN-02): sampling in the Dark Number correction test.
    "PIPELINE": "As the pipeline (as before)", "NONE": "None",
    "SMOTE": "SMOTE", "CLEAN_SMOTE": "SMOTE from unflipped rows (clean SMOTE)",
    "UNDER": "Undersampling (1 : 1)",
    "manual": "Manual", "assisted": "Assisted search", "reuse": "Reuse a saved result",
    "default": "Default (most likely class)", "fixed": "Fixed probability threshold",
    "stratified_rows": "Stratified rows", "person_disjoint": "Groups kept apart",
    "None": "None",
    # 301z: the Dark Number value settings.
    "value_sum": "Sum", "value_average": "Average", "value_uniform": "Uniformly",
    "value_weighted": "Weighted by the model's probability",
}


def _meta(name: str) -> Callable[[], list]:
    def options():
        import JBGMeta
        return [(member.name, member.full_name) for member in getattr(JBGMeta, name)]
    return options


def _undersamplers() -> list:
    """301a: the undersampling methods without the removed presets (R02-R20)."""
    from JBGSampling import UNDERSAMPLING_PRESETS
    return [option for option in _meta("Undersampling")() if option[0] not in UNDERSAMPLING_PRESETS]


def _share_samplers(name: str) -> tuple:
    """301a: the methods of a sampling section that use its share slider."""
    from JBGSampling import OVERSAMPLERS_WITH_SHARE, UNDERSAMPLERS_WITH_SHARE
    import JBGMeta
    codes = OVERSAMPLERS_WITH_SHARE if name == "Oversampling" else UNDERSAMPLERS_WITH_SHARE
    return tuple(member.full_name for member in getattr(JBGMeta, name) if member.name in codes)


def _dark(name: str) -> Callable[[], list]:
    def options():
        import Config
        return [(member.name, member.display_name) for member in getattr(Config, name)]
    return options


def _presets() -> list:
    from JBGFeatureSearchPresets import PRESETS
    return [(name, name) for name in (*PRESETS, "Custom")]


def _inline(key: str) -> Callable[[], list]:
    return lambda: [(value, OPTION_LABELS.get(value, value)) for value in INLINE_OPTIONS[key]]


# key -> (group, kind, label, help, extras). Kinds: boolean, integer, number,
# text, choice, multi_choice, column, columns, integer_list, parameters.
F = {}


def _f(key, group, kind, label, help=None, **extras):
    F[key] = {"group": group, "kind": kind, "label": label, "help": help, **extras}


_f("mode.train", "run_type", "boolean", "Train a model")
_f("mode.predict", "run_type", "boolean", "Predict unlabelled rows")
_f("mode.mispredicted", "run_type", "boolean", "Show mispredictions")
# 293c: column roles (and the derived excluded columns) belong to the dataset
# and are set on the Dataset tab.
_f("mode.preprocessor", "scaling", "multi_choice", "Scalers", options=_meta("Preprocess"),
   allows_all=True)
_f("mode.use_metas", "run_type", "boolean", "Pass on metadata")
_f("mode.use_categorization", "text_processing", "boolean", "Categorize text columns")
_f("mode.use_stop_words", "text_processing", "boolean", "Filter stop words")
_f("mode.ngram_range", "text_processing", "choice", "N-grams", options=_meta("NgramRange"))
_f("mode.hex_encode", "text_processing", "boolean", "Encrypt text features")
_f("mode.feature_selection", "reduction", "multi_choice", "Dimensionality reduction",
   options=_meta("Reduction"), allows_all=True)
_f("mode.num_selected_features", "reduction", "integer", "Number of features",
   "Empty selects automatically.", nullable=True, minimum=1)
_f("mode.feature_selection_mode", "feature_selection", "choice", "Feature selection mode",
   options=_inline("mode.feature_selection_mode"))
_f("mode.feature_selection_profile_id", "feature_selection", "text", "Saved feature profile",
   advanced=True)
_INVESTIGATION = (
    ("preset", "choice", "Search preset", _presets),
    ("model_type", "choice", "Model type", _inline("mode.feature_search_model_type")),
    ("scaler", "choice", "Scaler", _inline("mode.feature_search_scaler")),
    ("oversampling", "choice", "Oversampling", _inline("mode.feature_search_oversampling")),
    ("reduction", "choice", "Reduction", _inline("mode.feature_search_reduction")),
    ("trials", "integer", "Trials", None), ("sizes", "integer_list", "Subset sizes", None),
    ("inner_folds", "integer", "Inner folds", None), ("outer_folds", "integer", "Outer folds", None),
    ("top_sets", "integer", "Top sets", None), ("refine_rounds", "integer", "Refinement rounds", None),
    ("max_evaluations", "integer", "Maximum evaluations", None),
    ("min_gain", "number", "Minimum gain", None),
    ("linear_c", "number", "Linear: inverse regularization (C)", None),
    ("linear_max_iterations", "integer", "Linear: maximum iterations", None),
    ("non_linear_max_iterations", "integer", "Non-linear: maximum iterations", None),
    ("non_linear_alpha", "number", "Non-linear: alpha", None),
    ("non_linear_hidden_layers", "integer_list", "Non-linear: hidden layers", None),
    ("non_linear_learning_rate", "number", "Non-linear: learning rate", None),
    ("tree_estimator", "choice", "Tree: estimator", _inline("mode.feature_search_tree_estimator")),
    ("tree_class_weight", "choice", "Tree: class weighting",
     _inline("mode.feature_search_tree_class_weight")),
    ("tree_positive_threshold", "number", "Tree: positive threshold", None),
    ("tree_n_estimators", "integer", "Tree: number of trees", None),
    ("tree_max_depth", "integer", "Tree: maximum depth", None),
    ("tree_min_samples_leaf", "integer", "Tree: minimum samples per leaf", None),
    ("catboost_class_weight", "choice", "CatBoost: class weighting",
     _inline("mode.feature_search_catboost_class_weight")),
    ("catboost_iterations", "integer", "CatBoost: iterations", None),
)
for _name, _kind, _label, _options in _INVESTIGATION:
    _extras = {"subgroup": "Feature investigation"}
    if _options is not None:
        _extras["options"] = _options
    _f(f"mode.feature_search_{_name}", "feature_selection", _kind, _label, **_extras)
_f("mode.oversamplers", "oversampling", "multi_choice", "Oversampling methods", nullable=True,
   options=_meta("Oversampling"), allows_all=True)
_f("mode.undersamplers", "undersampling", "multi_choice", "Undersampling methods", nullable=True,
   options=_undersamplers, allows_all=True)
# 301a (specified 2026-11-24): one share slider per sampling section. The
# browser sets its range from the active training dataset's classes.
_f("mode.oversampling_share", "oversampling", "share",
   "The smallest class's share after oversampling", None, role="over",
   applies_to=_share_samplers("Oversampling"),
   nullable=True, minimum=0.0, maximum=50.0)
_f("mode.undersampling_share", "undersampling", "share",
   "The largest class's share after undersampling", None, role="under",
   applies_to=_share_samplers("Undersampling"),
   nullable=True, minimum=50.0, maximum=100.0)
# 298d (asked 2026-11-11): only the lists are shown. The single, older
# fields (mode.oversampler, mode.undersampler) stay in the stored settings,
# unchanged, and are the engine's fallback when a list is empty.
_f("mode.algorithm", "algorithms", "multi_choice", "Algorithms", options=_meta("Algorithm"),
   allows_all=True)
_f("mode.model_parameters", "algorithms", "parameters", "Algorithm settings",
   "Settings per selected algorithm; empty uses the defaults.")
_f("mode.scoring", "algorithms", "choice", "Scoring metric", options=_meta("ScoreMetric"))
_f("mode.max_iterations", "algorithms", "integer", "Maximum iterations", minimum=1)
_f("mode.test_size", "splitting", "number", "Holdout share", "Share of rows kept for testing.",
   minimum=0.0, maximum=1.0)
_f("mode.holdout_split_mode", "splitting", "choice", "Holdout split",
   options=_inline("mode.holdout_split_mode"))
_f("mode.grouped_cross_validation", "splitting", "boolean", "Keep groups apart in cross-validation")
# 298g: the group column is a column role of the dataset (decision A); runs
# set mode.validation_group_column from it.
_f("mode.decision_policy", "decision", "choice", "Decision policy",
   options=_inline("mode.decision_policy"))
_f("mode.probability_threshold", "decision", "number", "Probability threshold",
   "Used with the fixed decision policy (binary classes).", minimum=0.0, maximum=1.0)
_f("mode.threshold_diagnostics", "decision", "boolean", "Threshold diagnostics")
_f("mode.model_benchmark_150", "evaluation", "boolean", "Out-of-fold benchmark", advanced=True)
_f("mode.calculate_feature_importance", "evaluation", "boolean", "Feature importance")
_f("mode.feature_importance_repeats", "evaluation", "integer", "Feature importance repeats",
   minimum=2, maximum=30)
_f("mode.calculate_dark_numbers", "dark_numbers", "boolean", "Estimate Dark Numbers")
_f("mode.dark_number_method", "dark_numbers", "choice", "Method", options=_dark("DarkNumberMethod"))
_f("mode.dark_number_alpha", "dark_numbers", "choice", "Alpha", options=_dark("DarkNumberAlpha"))
_f("mode.dark_number_target", "dark_numbers", "text", "Target class")
_f("mode.dark_number_flip_fraction", "dark_numbers", "number", "Flip fraction",
   minimum=0.0, maximum=1.0)
_f("mode.dark_number_flip_repeats", "dark_numbers", "integer", "Repeats in the correction test",
   minimum=1, maximum=10)
_f("mode.dark_number_c_max", "dark_numbers", "number", "Upper bound for c",
   minimum=1.0, maximum=100.0)
_f("mode.dark_number_c_warning", "dark_numbers", "number", "Warn of overtraining when c is above",
   minimum=1.0, maximum=100.0)
# 300y (asked 2026-11-24): on by default, always reported on the results.
_f("mode.dark_number_standard_estimator", "dark_numbers", "boolean",
   "Use logistic regression when c cannot be used",
   "Replaces only the algorithm in the pipeline, when c is above the upper bound or cannot be "
   "estimated. The results say when it was used.")
# 301z (asked 2026-11-27): the value of each Dark Number from a numeric column.
_f("mode.dark_number_value_column", "dark_numbers", "column", "Value column",
   "A numeric column of the training dataset, such as an amount. Empty: no value is estimated.",
   nullable=True,
   after_formula=True)
_f("mode.dark_number_value_method", "dark_numbers", "choice", "Value of the hidden rows",
   options=lambda: [("sum", "Sum"), ("average", "Average")],
   after_formula=True)
_f("mode.dark_number_value_selection", "dark_numbers", "choice", "Hidden rows chosen",
   options=lambda: [("uniform", "Uniformly"), ("weighted", "Weighted by the model's probability")],
   after_formula=True)
_f("mode.dark_number_value_sample_rows", "dark_numbers", "integer", "Rows to sample",
   "Empty: all rows of the other classes, which gives an exact value for a sum. A sample is mainly for averages and very large datasets: for a sum it only widens the spread.", nullable=True, minimum=10,
   after_formula=True)
_f("mode.dark_number_value_iterations", "dark_numbers", "integer", "Sampling iterations",
   "Where no exact formula serves: an average, or fewer rows than all.", minimum=10, maximum=100000,
   after_formula=True)
# 303t (agreed 2026-12-09): an assumed share of each hidden case's value.
_f("mode.dark_number_value_counted", "dark_numbers", "percent", "Share of the value counted",
   "For instance the share of an amount found to be paid in error. A hidden case's share cannot be "
   "seen, so this is an assumption: best the known cases' amount-weighted share (their total share "
   "amount divided by their total amount). 100 %: the whole value.",
   minimum=0.0, maximum=100.0, after_formula=True)
# 303w (asked 2026-12-12): per category, with temporary models, weighted together.
_f("mode.dark_number_stratify_by", "dark_numbers", "column",
   "Compute a weighted average by stratifying over",
   "A categorical column, such as a fund. The Dark Numbers are then also computed for each "
   "category on its own, with temporary models of the same pipeline and hyperparameters trained "
   "on the category's rows, and weighted together by the categories' shares of the rows. This "
   "takes about as long again per category. Empty: no stratification.",
   nullable=True)
_f("mode.dark_number_sampling_policy", "dark_numbers", "choice", "Sampling in the correction test",
   options=_inline("mode.dark_number_sampling_policy"))
_f("mode.experimental_perturbed_dark_number_fallback", "dark_numbers", "boolean",
   "Experimental fallback", advanced=True)
_f("connection.class_catalog", "predictions", "text", "Prediction catalog",
   "Empty uses the server's default.", sources=("sql",))
_f("connection.class_table", "predictions", "text", "Prediction table",
   "Empty uses the server's default (schema.table).", sources=("sql",))
_f("io.verbose", "advanced", "boolean", "Detailed log")
_f("debug.on", "advanced", "boolean", "Debug mode", advanced=True)
_f("debug.data_limit", "advanced", "integer", "Row limit", "Empty reads all rows.",
   nullable=True, minimum=1)
_f("mail.notification_email", "advanced", "text", "Notification e-mail")
FIELDS = F


def _mark_unavailable(options, translate):
    """303f: neural-network algorithms whose library this server lacks."""
    import JBGMeta
    for option in options:
        member = JBGMeta.Algorithm.__members__.get(option["value"])
        if member is not None and not member.available:
            option["unavailable"] = True
            option["label"] += " – " + translate("not installed on this server")


def _translate_options(options, translate):
    # Only interface words are translated; technical names stay as they are.
    return [{"value": value, "label": translate(label) if label in OPTION_LABELS.values()
             else label} for value, label in options]


def configuration_schema(source: str, translate: Callable[[str], str], defaults: dict) -> dict:
    """The form schema for ``source`` ("sql" or "csv"), labels via ``translate``."""
    from JBGModelSettings import REGISTRY
    if source not in ("sql", "csv"):
        raise ValueError("source must be 'sql' or 'csv'")
    fields = []
    for key, entry in FIELDS.items():
        if source not in entry.get("sources", ("sql", "csv")):
            continue
        section, name = key.split(".", 1)
        field = {"key": key, "group": entry["group"], "kind": entry["kind"],
                 "label": translate(entry["label"]),
                 "help": translate(entry["help"]) if entry["help"] else None,
                 "default": defaults[section][name],
                 "nullable": entry.get("nullable", False),
                 "advanced": entry.get("advanced", False)}
        if key in INACTIVE_FIELDS:
            field["inactive"] = True                     # 299h, 299i
        if entry.get("allows_all"):
            field["allows_all"] = True                   # 293c: an "All" (ALL) choice
        for extra in ("minimum", "maximum"):
            if extra in entry:
                field[extra] = entry[extra]
        if "role" in entry:                                      # 301a: a share slider
            field["role"] = entry["role"]
            field["applies_to"] = [translate(name) for name in entry.get("applies_to", ())]
        if "subgroup" in entry:
            field["subgroup"] = translate(entry["subgroup"])
        if entry.get("after_formula"):                             # 301z2: last in the section
            field["after_formula"] = True
        if "options" in entry:
            field["options"] = _translate_options(entry["options"](), translate)
            if key == "mode.algorithm":
                _mark_unavailable(field["options"], translate)                # 303f
                field["option_groups"] = option_groups(field["options"], ALGORITHM_GROUPS,
                                                       translate)            # 299l
        fields.append(field)
    used = {field["group"] for field in fields}
    parameters = {
        algorithm: [{"name": name, "label": translate(p.label), "kind": p.kind,
                     "default": p.default, "minimum": p.minimum, "maximum": p.maximum,
                     "options": list(p.options)} for name, p in settings.items()]
        for algorithm, settings in REGISTRY.items()}
    return {"schema_version": SCHEMA_VERSION, "source": source,
            "groups": [{"key": key, "label": translate(label)} for key, label in GROUPS
                       if key in used],
            "fields": fields, "model_parameters": parameters}


def interface_texts() -> set[str]:
    """Every text this schema shows, for the translation completeness test."""
    from JBGModelSettings import REGISTRY
    texts = {label for _, label in GROUPS} | set(OPTION_LABELS.values())
    for entry in FIELDS.values():
        texts.add(entry["label"])
        if entry["help"]:
            texts.add(entry["help"])
        if "subgroup" in entry:
            texts.add(entry["subgroup"])
    texts |= {p.label for settings in REGISTRY.values() for p in settings.values()}
    return texts
