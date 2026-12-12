"""Local FastAPI server with durable runs (revision 285d).

    uvicorn --factory JBGFastAPIServer:create_server_app --host 127.0.0.1

Starts and observes runs from saved configurations, stores them in the metadata
database (SQL Server from .env, else a local SQLite file) and executes them in
worker processes. Creating tables and starting the dispatcher happen when the
server starts, not on import. Local mode only: one Windows user, loopback.

JBGFastAPILocal (282b) remains the read-only, in-memory composition.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path

from JBGDurableRuns import DurableRunService
from JBGFastAPI import create_app
from JBGIdentity import AuthenticationMode, IdentitySettings, LocalIdentityProvider
from JBGMetadataStore import MetadataStoreSettings, MetadataUnavailable, ensure_metadata_database, metadata_store_settings, open_metadata_store, open_project_repository, open_configuration_repository, open_dataset_repository, open_model_catalog
from JBGRunDispatcher import RunDispatcher
from JBGServerSettings import server_settings_overview
from JBGProjectService import ProjectService
from JBGDatasetService import DatasetService
from JBGConfigurationService import ConfigurationService
from JBGProjectRuns import DEFAULT_MODEL_ROOT, ProjectRunService
from JBGSQLServer import SQLServerSettings, sql_server_settings
from JBGModelService import ModelService
from JBGDatasetInspection import DatasetInspectionService
from JBGRunResults import DEFAULT_RESULTS_ROOT, RunLogService, RunResultsService
from JBGProjectStorage import DEFAULT_CSV_ROOT
from JBGRunSubmission import RunSubmission
from JBGSavedConfigurations import ROOT, SavedConfigurations
from JBGSQLSessions import SQLSessionRegistry

DEFAULT_CSV_ARTIFACTS = ROOT / "output" / "csv_artifacts" / "objects"
DEFAULT_RUN_LOGS = ROOT / "logs" / "runs"


def _version_line() -> str:
    try:
        from JBGVersion import application_version_line
        return application_version_line()
    except Exception:
        return ""


def data_root(environment: dict | None = None) -> Path | None:
    """301x: JBG_DATA_ROOT, where the server keeps its data (an Azure Files
    share in Azure). Unset: the repository's own folders, as before."""
    if environment is None:
        from JBGMetadataStore import _environment
        environment = _environment(ROOT)
    value = (environment.get("JBG_DATA_ROOT") or "").strip()
    # 303i: ~ is the home folder (on App Service the persistent /home).
    return Path(value).expanduser() if value else None


def rebase(path, root: Path | None):
    """A default path under the repository, moved to the same place under
    ``root``; any other path (given on purpose, as by tests) is kept."""
    if root is None or path is None:
        return path
    try:
        return Path(root) / Path(path).resolve().relative_to(ROOT.resolve())
    except ValueError:
        return path


def _no_scope(principal):
    # Reads and cancellation never need a scope; submissions bring their own.
    raise PermissionError("storage scope is resolved per submission")


def create_server_app(*, settings: MetadataStoreSettings | None = None,
                      host: str = "127.0.0.1", subject: str = "developer",
                      configurations: SavedConfigurations | None = None,
                      csv_artifacts: Path | None = None,
                      run_logs: Path = DEFAULT_RUN_LOGS,
                      csv_model_root: Path | None = None,
                      csv_root: Path = DEFAULT_CSV_ROOT,
                      model_root: Path = DEFAULT_MODEL_ROOT,
                      results_root: Path = DEFAULT_RESULTS_ROOT,
                      trust_app_service_headers: bool | None = None,
                      sql_server: SQLServerSettings | None = None,
                      dispatcher_options: dict | None = None,
                      authentication: dict | None = None):
    identity, request_principal, mode = _identity(host, subject, authentication)
    if mode is AuthenticationMode.ENTRA:
        trust_app_service_headers = True          # the name shown comes from the same headers
    settings = metadata_store_settings() if settings is None else settings
    sql_server = sql_server_settings() if sql_server is None else sql_server
    # 301x: with JBG_DATA_ROOT, every default folder (logs, CSV files, models,
    # results) and the SQLite metadata store move under it.
    root = data_root()
    if root is not None:
        import dataclasses
        run_logs, csv_root, model_root, results_root = (
            rebase(p, root) for p in (run_logs, csv_root, model_root, results_root))
        csv_artifacts, csv_model_root = rebase(csv_artifacts, root), rebase(csv_model_root, root)
        settings = dataclasses.replace(settings, sqlite_path=rebase(settings.sqlite_path, root))
    # Workers must read CSV uploads from the same storage the API writes to.
    csv_artifacts = Path(csv_root) / "objects" if csv_artifacts is None else csv_artifacts
    store = open_metadata_store(settings)          # no connection until first use
    projects = open_project_repository(settings)
    saved_configs = open_configuration_repository(settings)
    datasets = open_dataset_repository(settings)
    models = open_model_catalog(settings)
    sessions = SQLSessionRegistry()
    options = {"heartbeat_seconds": 30.0, "stale_after": timedelta(minutes=5),
               "results_root": results_root}            # 295a: per-run folders
    options.update(dispatcher_options or {})
    if settings.uses_sql_server:
        options["store_from_env"] = True
        options["store_schema"] = settings.schema or None
    else:
        options["store_url"] = f"sqlite:///{settings.sqlite_path}"
    dispatcher = RunDispatcher(store, log_dir=run_logs, sessions=sessions,
                               artifacts=csv_artifacts, **options)
    submission_options = {} if csv_model_root is None else {"csv_model_root": csv_model_root}
    submission = RunSubmission(store, configurations=configurations or SavedConfigurations(),
                               sessions=sessions, on_submit=dispatcher.wake,
                               **submission_options)
    runs = DurableRunService(store, scope_for=_no_scope,
                             stop_worker=dispatcher.stop_run)       # 299g
    project_service = ProjectService(projects)
    configuration_service = ConfigurationService(saved_configs, project_service, datasets=datasets)
    inspection = DatasetInspectionService(datasets, project_service, configuration_service,
                                          sessions=sessions, sql_server=sql_server,
                                          csv_root=csv_root)

    from JBGDeletion import DeletionService                     # 299e
    deletion = DeletionService(store, catalog=models, configurations=saved_configs,
                               results_root=results_root, log_dir=run_logs,
                               model_root=model_root, active_runs=dispatcher.active_runs,
                               datasets=datasets, projects=projects, csv_root=csv_root)

    metadata_state = {"problem": None}                         # 302y

    def prepare_metadata():
        """302w: the metadata database and schema first, on SQL Server, then the
        tables. 302y: a failure is kept, not raised: the server starts and every
        page says what to do (see metadata_guard). 303o: so are settings that
        name two SQL Servers, or a metadata catalog without one."""
        if getattr(settings, "problem", ""):
            return MetadataUnavailable("settings", settings.database, settings.schema,
                                       settings.problem)
        try:
            for note in ensure_metadata_database(
                    settings, data_catalogs=(getattr(sql_server, "probe_catalog", ""),
                                             getattr(sql_server, "class_catalog", ""))):
                print(f"[JBG] {note}", flush=True)
            store.create_tables()
            projects.create_tables()
            saved_configs.create_tables()
            datasets.create_tables()
            models.create_tables()
        except MetadataUnavailable as problem:
            return problem
        except Exception as error:
            if settings.uses_sql_server:
                return MetadataUnavailable("tables", settings.database, settings.schema,
                                           type(error).__name__)
            return MetadataUnavailable("tables", str(settings.sqlite_path), "",
                                       type(error).__name__, sqlite=True)
        return None

    @asynccontextmanager
    async def lifespan(app):
        problem = metadata_state["problem"] = prepare_metadata()
        # 303v: packages loaded only when used are checked now, not when used.
        from JBGServerSettings import missing_packages
        for package in missing_packages():
            print(f"[JBG] WARNING: the package {package} is not installed; runs will log a "
                  "warning instead of the text statistics. Install requirements.txt.",
                  flush=True)
        if problem is None:
            dispatcher.start()
        else:
            print(f"[JBG] ERROR: {problem} The web interface shows what to do.", flush=True)
        try:
            yield
        finally:
            dispatcher.stop()
            store.close()
            projects.close()
            saved_configs.close()
            datasets.close()
            models.close()

    app = create_app(runs, current_principal=identity,
                     submission=submission, sessions=sessions,
                     projects=project_service,
                     datasets=DatasetService(datasets, project_service, csv_root=csv_root,
                                             compatibility=inspection.check_candidate),
                     configurations=configuration_service,
                     project_runs=ProjectRunService(
                         store, projects=project_service, datasets=datasets,
                         configurations=configuration_service, on_submit=dispatcher.wake,
                         csv_root=csv_root, model_root=model_root,
                         sessions=sessions, sql_server=sql_server),
                     sql_server=sql_server,
                     models=ModelService(models, project_service),
                     dataset_inspection=inspection,
                     run_results=RunResultsService(store, results_root=results_root),
                     run_logs=RunLogService(store, run_logs),
                     deletion=deletion,
                     trust_app_service_headers=_trust_headers(trust_app_service_headers),
                     web_ui=True, version_line=_version_line(),
                     lifespan=lifespan,
                     request_principal=request_principal,                     # 302z
                     server_settings=lambda: server_settings_overview(           # 302x
                         settings, sql_server, data_root=root,
                         max_runs=options.get("max_workers", 1), authentication=mode))
    @app.middleware("http")
    async def metadata_guard(request, call_next):
        """302y: without a metadata store, every page explains why and what to do."""
        problem = metadata_state["problem"]
        path = request.url.path
        if problem is None or path.startswith(("/ui/static/", "/ui/logo")):
            return await call_next(request)
        if path != "/" and not path.startswith("/ui"):
            from fastapi.responses import JSONResponse
            return JSONResponse({"detail": "metadata store unavailable", "step": problem.step},
                                status_code=503)
        from JBGWebUI import metadata_problem_page
        return metadata_problem_page(request, problem, version_line=_version_line())

    app.state.metadata_state = metadata_state
    app.state.jbg = {"store": store, "dispatcher": dispatcher, "sessions": sessions, "projects": projects, "configurations": saved_configs, "datasets": datasets, "models": models, "configuration_service": configuration_service, "deletion": deletion,
                     "datasets": datasets}
    return app


def _identity(host: str, subject: str, environment: dict | None):
    """302z (Azure step 2): local (development, one user, loopback) or Entra
    (each request's user from App Service authentication). Refuse the
    combinations where a user could be faked: Entra headers outside App
    Service, where any client could send them, and the single local user on
    App Service. ``environment`` defaults to .env and the real environment."""
    from JBGIdentity import AppServiceIdentityProvider, authentication_settings
    if environment is None:
        from JBGMetadataStore import ROOT, _environment
        environment = _environment(ROOT)
    mode, tenant = authentication_settings(environment)
    on_app_service = bool((environment.get("WEBSITE_SITE_NAME") or "").strip())
    if mode is AuthenticationMode.ENTRA:
        if not on_app_service:
            raise ValueError("JBG_AUTHENTICATION=entra needs Azure App Service authentication "
                             "in front of the server (WEBSITE_SITE_NAME is not set)")
        provider = AppServiceIdentityProvider(
            IdentitySettings(AuthenticationMode.ENTRA, "production", "0.0.0.0"), tenant)

        def not_local():
            raise PermissionError("Entra mode has no local user")
        return not_local, (lambda request: provider.from_headers(request.headers)), mode
    if on_app_service:
        raise ValueError("local authentication is refused on Azure App Service: "
                         "set JBG_AUTHENTICATION=entra and JBG_ENTRA_TENANT_ID")
    # 303f: JBGServe records the address it listens on. Local mode needs
    # loopback. (303i: the container-only JBG_LOCAL_CONTAINER went with the Dockerfile.)
    bind = (environment.get("JBG_BIND_HOST") or "").strip() or host
    local = LocalIdentityProvider(IdentitySettings(AuthenticationMode.LOCAL, "development", bind),
                                  subject)
    return local.current_principal, None, mode


def _trust_headers(explicit: bool | None) -> bool:
    """296a: JBG_TRUST_APP_SERVICE_HEADERS in .env (the environment wins); off by
    default. Only set it when the server runs behind Azure App Service
    authentication, which sets X-MS-CLIENT-PRINCIPAL-NAME itself."""
    if explicit is not None:
        return bool(explicit)
    from JBGMetadataStore import ROOT, _environment
    value = (_environment(ROOT).get("JBG_TRUST_APP_SERVICE_HEADERS") or "").strip().lower()
    return value in ("1", "true", "yes")
