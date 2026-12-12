"""285m: safe, versioned run overview for the FastAPI GUI.

The engine currently persists only an allowlisted classifier summary. Do not
interpret log text as metrics or expose raw progress messages. Progress phase
is a coarse UI estimate, not a claim about the active ML task.

297a: ``stage.inner`` ({kind, done, total}) while a running run has an inner
progress bar, for example the algorithm combinations of a spot check.
"""
from __future__ import annotations

from math import isfinite
from typing import Any

from JBGApplicationContracts import RunStatus


# 297a: the engine's inner progress bars (``start_inline_progress``), by the
# description it gives them, as the kinds the interface may show. Others are
# not recorded.
INNER_PROGRESS = {
    "Checking & Training models": "models",
    "Fetching data": "fetch_data",
    "Validation progress": "validation",
    "Feature importance": "feature_importance",
    "Shadow fits": "shadow_fits",
    "Feature subsets": "feature_subsets",       # 299i: a feature investigation
    "Correction-factor folds": "correction_folds",  # 300g: the Dark Number flip test
}
# 300s: the final training of the chosen pipeline, recorded by the worker itself
# (not through an engine bar): a grid search as seconds elapsed of the estimated
# seconds. 303m: without an estimate, the seconds so far (done of done) of an
# ordinary fit, a grid search or a grid search restarted after a memory
# shortage. "final_fit" (0 or 1 of 1) is what workers before 303m record.
ELAPSED_KINDS = frozenset({"fit_elapsed", "search_elapsed", "search_restarted"})
FINAL_FIT_KINDS = frozenset({"final_fit", "grid_search"}) | ELAPSED_KINDS
INNER_KINDS = frozenset(INNER_PROGRESS.values()) | FINAL_FIT_KINDS


# 303r: what an inner progress belongs to. Only correction_folds has one: the
# Dark Number estimate's target class, its model, its number among the run's
# estimates, and its folds and repetitions.
CONTEXT_MODELS = frozenset({"cross_trained", "retrained", "other"})
CLASS_NAME_LIMIT = 40


def inner_context(kind, context) -> dict[str, Any] | None:
    """The reviewed context fields, or None when ``context`` does not fit."""
    if kind != "correction_folds" or not isinstance(context, dict):
        return None
    counts = {}
    for name in ("estimate", "estimates", "folds", "repeats"):
        value = context.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 100000:
            return None
        counts[name] = value
    if counts["estimate"] > counts["estimates"]:
        return None
    label = context.get("class")
    model = context.get("model")
    if not isinstance(label, str) or model not in CONTEXT_MODELS:
        return None
    label = "".join(ch for ch in label if ch.isprintable()).strip()[:CLASS_NAME_LIMIT]
    found = {"class": label, "model": model, **counts}
    # 303w: a category's estimate (Dark Numbers per category) says which of
    # how many categories; counts only, never the category's name.
    if "stratum" in context or "strata" in context:
        for name in ("stratum", "strata"):
            value = context.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 100000:
                return None
            found[name] = value
        if found["stratum"] > found["strata"]:
            return None
    return found


def _inner(events) -> dict[str, Any] | None:
    """The inner progress, if it was recorded after the newest stage marker.
    303r: with its context, if one for its kind was recorded in the stage."""
    import json
    events = tuple(events)
    context = None
    for event in reversed(events):
        message = event.message
        if isinstance(message, str) and message.startswith("jbg_stage:"):
            break
        if isinstance(message, str) and message.startswith("jbg_inner_context:"):
            try:
                found = json.loads(message[len("jbg_inner_context:"):])
                context = (found.get("kind"), inner_context(found.get("kind"), found))
            except (ValueError, AttributeError):
                context = None
            break
    for event in reversed(events):
        message = event.message
        if not isinstance(message, str):
            continue
        if message.startswith("jbg_stage:"):
            return None                      # a later stage: the inner bar is over
        if message.startswith("jbg_inner:"):
            parts = message[len("jbg_inner:"):].split(":")
            if len(parts) != 3 or parts[0] not in INNER_KINDS:
                return None
            if not (parts[1].isdigit() and parts[2].isdigit()):
                return None
            done, total = int(parts[1]), int(parts[2])
            if total < 1 or done > total:
                return None
            found = {"kind": parts[0], "done": done, "total": total}
            if context is not None and context[0] == parts[0] and context[1] is not None:
                found["context"] = context[1]
            return found
    return None


def _percent(events) -> float | None:
    for event in reversed(tuple(events)):
        value = event.percent
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = float(value)
            if isfinite(value) and 0 <= value <= 1:
                return value
    return None


# 297e: why a run failed, as a fixed code the interface turns into a text. The
# stored error_type is a class name chosen by the worker or dispatcher (never
# message text); unknown ones are "other".
FAILURES = {
    "NoModelTrained": "no_model",                # 297b
    "SystemExit": "engine_stopped",              # the engine's abort_cleanly()
    "WorkerStartFailed": "worker_start",
    "PermissionError": "sign_in",
    "ConfigException": "model_mismatch",         # e.g. the model does not fit the data
}


def failure_code(status: RunStatus, error_type: str | None) -> str | None:
    if status is RunStatus.INTERRUPTED:
        return "interrupted"
    if status is not RunStatus.FAILED:
        return None
    return FAILURES.get(error_type, "other")


def investigation_summary(result: dict) -> dict:
    """299i: the reviewed numbers of a feature investigation's stored result."""
    def count(name):
        value = result.get(name)
        return value if type(value) is int and value >= 0 else None

    def score(name):
        value = result.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value) if -1.0 <= value <= 1.0 else None
    return {"selected_count": count("selected_count"), "original_count": count("original_count"),
            "selected_mcc": score("selected_mcc"), "baseline_mcc": score("baseline_mcc"),
            "one_vs_rest": result.get("one_vs_rest") is True}


def project_run_overview(run_id: str, status: RunStatus, events,
                         result: dict[str, Any] | None = None, *,
                         error_type: str | None = None) -> dict[str, Any]:
    """Produce JSON-native, allowlisted fields from already-authorized records."""
    if not isinstance(status, RunStatus):
        raise TypeError("status must be RunStatus")
    percent = _percent(events)
    if status is RunStatus.SUCCEEDED:
        phase = "succeeded"
        percent = 1.0
    elif status is RunStatus.FAILED:
        phase = "failed"
    elif status is RunStatus.CANCELLED:
        phase = "cancelled"
    elif status is RunStatus.INTERRUPTED:
        phase = "interrupted"
    elif status is RunStatus.PENDING:
        phase = "queued"
    elif status is RunStatus.AWAITING_CREDENTIALS:
        phase = "awaiting_credentials"
    else:
        phase = "preparing" if percent is None or percent == 0 else (
            "finalizing" if percent >= 0.9 else "executing")

    # Exact running task markers are emitted by the task runner's optional
    # stage hook. Other progress messages must never be interpreted as tasks.
    from JBGStructuredEvaluation import TASK_STAGES
    if status is RunStatus.RUNNING:
        for event in reversed(tuple(events)):
            message = event.message
            if isinstance(message, str) and message.startswith("jbg_stage:"):
                task = message[len("jbg_stage:"):]
                if task in TASK_STAGES:
                    phase = task
                    break

    summary = None
    if status is RunStatus.SUCCEEDED and isinstance(result, dict):
        # Deliberately copy only reviewed numeric fields, never arbitrary keys.
        summary = {"kind": "classification"} if result.get("kind") == "classification" else None
        if summary is not None:
            for field in ("class_count", "mispredicted_count"):
                value = result.get(field)
                summary[field] = value if (type(value) is int and value >= 0) else None

    evaluation = None
    if status is RunStatus.SUCCEEDED and isinstance(result, dict):
        from JBGStructuredEvaluation import sanitize_stored_evaluation
        evaluation = sanitize_stored_evaluation(result.get("evaluation"))
    results = {"available": status is RunStatus.SUCCEEDED, "summary": summary}
    if status is RunStatus.SUCCEEDED and isinstance(result, dict) \
            and result.get("kind") == "investigation":
        results["investigation"] = investigation_summary(result)            # 299i
    if evaluation is not None:
        results["evaluation"] = evaluation
    if status is RunStatus.SUCCEEDED and isinstance(result, dict):
        from JBGStructuredFeatureImportance import sanitize_stored_feature_importance
        importance = sanitize_stored_feature_importance(result.get("feature_importance"))
        if importance is not None:
            results["feature_importance"] = importance
    stage = {"name": phase, "precision": "exact" if status is not RunStatus.RUNNING
             or phase in TASK_STAGES else "estimated", "percent": percent}
    if status is RunStatus.RUNNING:
        inner = _inner(events)
        if inner is not None:
            stage["inner"] = inner                       # 297a: only while running
    overview = {"schema_version": 2, "run_id": run_id, "status": status.value,
                "stage": stage, "results": results}
    failure = failure_code(status, error_type)
    if failure is not None:
        overview["failure"] = failure                   # 297e: failed or interrupted only
    return overview
