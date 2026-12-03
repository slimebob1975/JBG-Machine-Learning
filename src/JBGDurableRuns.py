"""Owner-bound run service on the durable job store (revision 285c).

The durable counterpart of RunAPIPresentationService + PrincipalRunAccessService:
the same authorization on submit and the same response shapes for reads, but
jobs are stored in RunJobStore and executed by worker processes (dispatcher),
so they survive a server restart.

Responses never contain progress messages, engine error messages, data frames
or credentials. Unknown runs and other users' runs are indistinguishable.
"""
from __future__ import annotations

from typing import Any, Callable

from JBGApplicationContracts import DataSourceKind, RunReference, RunStatus
from JBGIdentity import AuthenticatedPrincipal
from JBGRunJobStore import RunJobStore
from JBGRunPreparationService import PreparedRun, RunConfiguration
from JBGRunWorker import build_job_spec
from Storage.ArtifactContract import StorageScope


def _trained_configurations(metas) -> dict:
    """300r: model ID -> configuration ID, from training runs. Prediction runs
    before 300r did not record their configuration; it is their model's
    training run's, so pages can show the configuration's current name."""
    return {meta.get("model_id"): meta.get("configuration_id") for meta in metas
            if meta.get("kind", "training") != "prediction" and meta.get("model_id")}


def _needs_configuration(meta: dict, trained: dict) -> bool:
    return (meta.get("kind") == "prediction" and not meta.get("configuration_id")
            and bool(meta.get("model_id")) and meta.get("model_id") not in trained)


class DurableRunService:
    """Submit, observe and cancel stored runs on behalf of their owners."""

    def __init__(self, store: RunJobStore, *,
                 scope_for: Callable[[AuthenticatedPrincipal], StorageScope],
                 authorize_dataset: Callable[[AuthenticatedPrincipal, PreparedRun], None]
                 | None = None,
                 on_submit: Callable[[], None] | None = None,
                 stop_worker: Callable[[RunReference], bool] | None = None) -> None:
        if not isinstance(store, RunJobStore):
            raise TypeError("RunJobStore required")
        if not callable(scope_for):
            raise TypeError("trusted scope resolver required")
        if authorize_dataset is not None and not callable(authorize_dataset):
            raise TypeError("dataset authorizer must be callable")
        if on_submit is not None and not callable(on_submit):
            raise TypeError("on_submit must be callable")
        self._store = store
        self._scope_for = scope_for
        self._authorize_dataset = authorize_dataset
        self._on_submit = on_submit
        self._stop_worker = stop_worker            # 299g: the dispatcher's stop_run

    # --- Submitting (same authorization as PrincipalRunAccessService) ------------------

    def _authorize(self, principal: AuthenticatedPrincipal, prepared: PreparedRun) -> StorageScope:
        if not isinstance(principal, AuthenticatedPrincipal):
            raise PermissionError("authenticated principal required")
        if not isinstance(prepared, PreparedRun):
            raise TypeError("prepared run required")
        scope = self._scope_for(principal)
        if not isinstance(scope, StorageScope):
            raise PermissionError("authorized storage scope unavailable")
        if prepared.dataset.source is DataSourceKind.CSV:
            if getattr(prepared.resolved_dataset, "scope", None) != scope:
                raise PermissionError("dataset unavailable")
        if prepared.dataset.source is DataSourceKind.SQL and self._authorize_dataset is None:
            raise PermissionError("SQL dataset authorization required")
        if self._authorize_dataset is not None:
            self._authorize_dataset(principal, prepared)
        return scope

    def submit(self, principal: AuthenticatedPrincipal, prepared: PreparedRun, *,
               configuration_id: str | None = None,
               run_metadata: dict | None = None) -> dict[str, Any]:
        """Authorize, store and queue a prepared run.

        CSV runs name their saved column-role configuration (``configuration_id``,
        trusted, server-side). The stored specification is derived from the
        prepared run itself, so it cannot disagree with what was authorized.
        """
        scope = self._authorize(principal, prepared)
        source = prepared.dataset.source
        configuration = prepared.configuration
        if not isinstance(configuration, RunConfiguration) or configuration.source is not source:
            raise TypeError("prepared run must carry a RunConfiguration for its source")
        config = configuration.payload
        if source is DataSourceKind.CSV:
            spec = build_job_spec(source, config, scope=scope, artifact_id=prepared.dataset.key,
                                  configuration_id=configuration_id)
        else:
            spec = build_job_spec(source, config)
        if run_metadata is not None:
            # 288a: which project, configuration version, dataset and model a
            # project run uses. Plain JSON; the store refuses secrets.
            spec["project_run"] = dict(run_metadata)
        run = self._store.create(principal.principal_key, source, spec)
        if self._on_submit is not None:
            self._on_submit()
        return self._snapshot(self._store.get(run))

    # --- Reading and cancelling (owner key, as RunAPIPresentationService) -----------------

    def _owned(self, principal: str, run: RunReference):
        if not isinstance(principal, str) or not principal.strip():
            raise PermissionError("authentication required")
        if not isinstance(run, RunReference):
            raise PermissionError("run unavailable")
        try:
            return self._store.get_owned(principal, run)
        except KeyError:
            raise PermissionError("run unavailable") from None

    @staticmethod
    def _snapshot(record) -> dict[str, Any]:
        return {"run_id": record.run.key, "status": record.status.value,
                "has_error": record.status is RunStatus.FAILED}

    def snapshot(self, principal: str, run: RunReference) -> dict[str, Any]:
        return self._snapshot(self._owned(principal, run))

    def progress(self, principal: str, run: RunReference) -> list[dict[str, Any]]:
        self._owned(principal, run)
        # Messages are not returned: they may name pipelines, columns or tables.
        return [{"run_id": run.key, "timestamp": event.timestamp.isoformat(),
                 "percent": event.percent} for event in self._store.progress(run)]

    def result(self, principal: str, run: RunReference) -> dict[str, Any]:
        record = self._owned(principal, run)
        return {"run_id": run.key, "available": record.status is RunStatus.SUCCEEDED}

    def result_details(self, principal: str, run: RunReference) -> dict[str, Any]:
        record = self._owned(principal, run)
        if record.status is not RunStatus.SUCCEEDED or record.result is None:
            return {"run_id": run.key, "available": False, "summary": None}
        return {"run_id": run.key, "available": True, "summary": record.result}

    def overview(self, principal: str, run: RunReference) -> dict[str, Any]:
        """Safe, versioned GUI overview; authorization precedes progress reads."""
        from JBGRunOverview import project_run_overview
        record = self._owned(principal, run)
        overview = project_run_overview(run.key, record.status, self._store.progress(run),
                                        record.result, error_type=record.error_type)
        # 299g: whether "Cancel the run" was chosen; the page then offers "Stop now".
        overview["cancel_requested"] = bool(record.cancel_requested)
        return overview

    def cancel(self, principal: str, run: RunReference) -> dict[str, Any]:
        """Queued jobs stop at once; a running job stops at its next checkpoint."""
        self._owned(principal, run)
        self._store.request_cancel(run)
        return self._snapshot(self._store.get(run))

    def owner_records(self, principal: str, limit: int = 2000) -> tuple:
        """299k: the owner's run records (deleted runs left out), for the Overview."""
        return self._store.list_for_owner(principal, limit)

    @property
    def can_stop(self) -> bool:
        return self._stop_worker is not None

    def stop(self, principal: str, run: RunReference) -> dict[str, Any]:
        """299g: "Stop now": end a running job's worker at once (after "Cancel
        the run" was chosen). The step in progress is lost; the run is cancelled."""
        record = self._owned(principal, run)
        if self._stop_worker is None or record.status is not RunStatus.RUNNING:
            raise PermissionError("run cannot be stopped")
        self._stop_worker(run)
        return self._snapshot(self._store.get(run))

    def list_project_runs(self, principal: str, project_id: str,
                          limit: int = 20, scan: int | None = 200) -> list[dict[str, Any]]:
        """294a: the owner's runs of one project (newest first), for the Run tab.
        301n: ``scan`` is how many of the owner's latest records are looked
        through (all projects); None looks through all of them (Run History)."""
        if not isinstance(principal, str) or not principal.strip():
            raise PermissionError("authentication required")
        runs = []
        records = []
        for record in self._store.list_for_owner(principal, scan):
            meta = record.spec.get("project_run") if isinstance(record.spec, dict) else None
            if isinstance(meta, dict) and meta.get("project_id") == project_id:
                records.append((record, meta))
        trained = _trained_configurations(m for _, m in records)
        if any(_needs_configuration(m, trained) for _, m in records):
            # 300r: a model still in use keeps its training run hidden (299e).
            try:
                everything = self._store.list_for_owner(principal, None, include_hidden=True)
            except TypeError:
                everything = ()
            trained.update(_trained_configurations(
                m for m in (r.spec.get("project_run") if isinstance(r.spec, dict) else None
                            for r in everything)
                if isinstance(m, dict) and m.get("project_id") == project_id))
        for record, meta in records:
            runs.append(dict(self._snapshot(record),
                             created_at=record.created_at.isoformat(),
                             finished_at=record.finished_at.isoformat() if record.finished_at else None,
                             configuration_name=meta.get("configuration_name"),
                             configuration_version=meta.get("configuration_version"),
                             kind=meta.get("kind", "training"),            # 295c
                             dataset_id=meta.get("dataset_id"),            # 297h
                             model_id=meta.get("model_id"),                # 299e
                             configuration_id=meta.get("configuration_id")
                             or trained.get(meta.get("model_id"))))
            if len(runs) >= limit:
                break
        return runs

    def queue_overview(self, principal: str, limit: int = 8) -> dict[str, Any]:
        """303k (asked 2026-12-03): the owner's latest runs in every project,
        each queued one with its place in the shared queue (oldest first), and
        how many of the runs ahead of it belong to other users. Other users'
        runs are only counted, never named. Prediction runs are counted in the
        queue but not listed (the Training tab cannot open them)."""
        if not isinstance(principal, str) or not principal.strip():
            raise PermissionError("authentication required")
        running = self._store.running()
        queue = list(self._store.pending(limit=10_000))
        place = {record.run.key: index for index, record in enumerate(queue, start=1)}
        others_running = sum(1 for record in running if record.owner != principal)
        items = []
        for record in self._store.list_for_owner(principal, max(limit * 4, limit)):
            meta = record.spec.get("project_run") if isinstance(record.spec, dict) else None
            meta = meta if isinstance(meta, dict) else {}
            if meta.get("kind") == "prediction":
                continue
            item = dict(run_id=record.run.key, status=record.status.value,
                        created_at=record.created_at.isoformat(),
                        project_id=meta.get("project_id"), kind=meta.get("kind", "training"),
                        dataset_id=meta.get("dataset_id"),
                        configuration_id=meta.get("configuration_id"),
                        configuration_name=meta.get("configuration_name"),
                        configuration_version=meta.get("configuration_version"))
            if record.run.key in place:
                ahead = queue[:place[record.run.key] - 1]
                item["queue_place"] = place[record.run.key]
                item["others_ahead"] = others_running + sum(
                    1 for other in ahead if other.owner != principal)
            items.append(item)
            if len(items) >= limit:
                break
        return {"items": items, "running": len(running), "queued": len(queue)}

    def project_of(self, principal: str, run_id: str) -> str | None:
        """303k: the project an owned run belongs to (KeyError when not owned)."""
        record = self._store.get_owned(principal, RunReference(run_id))
        meta = record.spec.get("project_run") if isinstance(record.spec, dict) else None
        return meta.get("project_id") if isinstance(meta, dict) else None

    def list_runs(self, principal: str, limit: int = 50) -> list[dict[str, Any]]:
        if not isinstance(principal, str) or not principal.strip():
            raise PermissionError("authentication required")
        return [self._snapshot(record) for record in self._store.list_for_owner(principal, limit)]
