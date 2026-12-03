# JBG on Azure App Service (Linux container)

Azure step 3 (303f). How to build the container image, configure the App
Service and check the installation. Steps 1 (running as a service, 301x) and
2 (Entra ID users, 302z) are in place. Step 4 (Entra sign-in to SQL) is still
open.

## 1. Build the image

From the repository root, on a machine with Docker:

```bash
docker build -t jbg:0.21 .                               # without neural networks
docker build -t jbg:0.21-neural --build-arg NEURAL=1 .   # with PyTorch, TensorFlow and JAX
```

- The default image leaves out PyTorch, TensorFlow/Keras and JAX/Flax. Their
  algorithms show as "not installed on this server" on the Configuration tab
  and cannot be chosen. A configuration that already names one is stopped by
  the check before the run. "All" means every installed algorithm. Every
  other algorithm is the same as on Windows.
- `NEURAL=1` adds them (PyTorch from its CPU-only index). The image is then
  several GB larger and takes longer to start. Rebuild with `NEURAL=1` if the
  neural networks are needed; do not install packages in a running server.
- The image uses the same `requirements*.txt` and `constraints-tested.txt` as
  Windows, Python 3.13 and Microsoft ODBC Driver 18 for SQL Server.
- It runs as a user without root rights, listens on port 8000 and starts
  `python src/JBGServe.py`. No `.env` file is copied into it (see
  `.dockerignore`): every setting comes from the environment.

Push it to the organisation's Azure Container Registry:

```bash
az acr login --name <registry>
docker tag jbg:0.21 <registry>.azurecr.io/jbg:0.21
docker push <registry>.azurecr.io/jbg:0.21
```

### Trying the image on your own machine

```bash
docker run --rm -p 127.0.0.1:8000:8000 -e JBG_LOCAL_CONTAINER=1 jbg:0.21
```

Then open http://127.0.0.1:8000/. Local mode (one user, `developer`) only
accepts a loopback address, and inside a container the server listens on
every address. `JBG_LOCAL_CONTAINER=1` allows that for this test, so publish
the port to `127.0.0.1` only, as above. It is refused on App Service. Without
`JBG_METADATA_DB_HOST` the metadata goes to a SQLite file inside the container
and is lost when it stops.

## 2. Create the App Service

- **Plan:** Linux, at least 4 vCPU and 16 GB memory for real training runs (the
  worker processes share the plan's memory). Scale up, never out.
- **One instance only.** The server starts and tracks its own worker
  processes, so a second instance would neither see nor stop them. Keep
  *Scale out* at 1 instance and turn off automatic scaling.
- **Always on:** on, so that running jobs and the dispatcher are not stopped
  when the site is idle.
- **Container:** the image in the registry, pulled with the App Service's
  managed identity (AcrPull on the registry).
- **Health check:** path `/api/health`.

## 3. Authentication (Entra ID)

Under *Authentication*, add the Microsoft identity provider for the
organisation's tenant, require authentication and answer unauthenticated
requests with *HTTP 302 Found redirect*. App Service then signs every user
in before a request reaches JBG and sets the `X-MS-CLIENT-PRINCIPAL` headers
that JBG reads (302z). Each user sees only their own projects, datasets,
configurations, runs and models.

## 4. Storage (Azure Files)

Mount an Azure Files share (SMB) in the App Service at `/mnt/jbgdata`, the
image's `JBG_DATA_ROOT`. Logs, uploaded CSV files, models and run results are
kept there and survive restarts and new images. Without a mount they are lost
when the container is replaced. Turn on snapshots or Azure Backup for the share.

The engine's grid-search timing calibration and neural-network checkpoints
stay inside the container (`src/output`) and start afresh with a new
container. That only affects time estimates.

## 5. App Settings

Set these under *Environment variables* (App Settings). Put passwords in Key
Vault and refer to them as `@Microsoft.KeyVault(SecretUri=...)`.

| Setting | Value |
|---|---|
| `WEBSITES_PORT` | `8000` |
| `JBG_AUTHENTICATION` | `entra` |
| `JBG_ENTRA_TENANT_ID` | the tenant (directory) ID whose users may sign in |
| `JBG_METADATA_DB_HOST` | the SQL Server for the metadata, for example `<server>.database.windows.net` |
| `JBG_METADATA_DB_NAME` | a database of its own, for example `JBG`, never a data catalog |
| `JBG_METADATA_DB_SCHEMA` | optional, for example `jbg_ai` |
| `JBG_METADATA_DB_USERNAME`, `JBG_METADATA_DB_PASSWORD` | a SQL login for the metadata (Key Vault) |
| `JBG_METADATA_DB_DRIVER` | `ODBC Driver 18 for SQL Server` |
| `DEFAULT_HOST`, `DEFAULT_ODBC_DRIVER` | the SQL Server holding the data, and `ODBC Driver 18 for SQL Server` |
| `DEFAULT_DATA_CATALOG`, `DEFAULT_CLASSIFICATION_CATALOG` | the data and results catalogs |
| `DEFAULT_N_JOBS_DESIRED` | workers per step, for example the plan's vCPU count |
| `JBG_LOG_SENSITIVE_DATA` | `0` |

Not needed: `JBG_HOST` and `JBG_DATA_ROOT` (set in the image), `JBG_PORT`
(App Service gives `WEBSITES_PORT`). Users sign in to the data's SQL Server
themselves, on the Dataset tab, as on Windows.

The metadata database is created at the first start if the login may create
databases (302w). Otherwise every page says what to create (302y). To move
existing projects from a local SQLite file, stop the server and run
`scripts/migrate_metadata_store.py` on a machine that reaches both (303b).

## 6. Checklist

1. The image is built and pushed. On the Om tab the version is the expected one.
2. The site's log stream shows `JBG web interface: http://0.0.0.0:8000/` and no
   start error. A wrong combination stops the start with a clear message:
   local mode on App Service, Entra mode without `JBG_ENTRA_TENANT_ID`.
3. Settings → Server shows: Sign-in to JBG *Microsoft Entra ID (App Service)*,
   the metadata database without a warning, the data folder `/mnt/jbgdata`,
   and the CPUs and memory of the plan.
4. Two users sign in. Each creates a project and sees only their own.
5. A training run on a small dataset finishes. The processes-and-memory chart
   on Träning shows its workers, and Stop now stops a second run.
6. Restart the site. The projects, runs and models are still there.
7. Without `NEURAL=1`: the PyTorch, Keras and Flax algorithms show as not
   installed.

## 7. Backups

- The metadata database: the SQL Server's own backups (point-in-time restore
  in Azure SQL Database).
- The Azure Files share: share snapshots or Azure Backup, on the same schedule.

The two belong together: a model's row in the metadata refers to its files on
the share.
