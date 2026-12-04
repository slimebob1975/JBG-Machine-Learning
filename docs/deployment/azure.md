# JBG on Azure App Service (Linux, Python)

Azure step 3 (303f, 303i). JBG is deployed as code to an App Service with
the built-in Python 3.13 image, the same way as the organisation's other
Python apps: a GitHub Actions workflow builds a package on the self-hosted
runner and deploys it, and `startup.sh` starts the server. Steps 1 (running
as a service, 301x) and 2 (Entra ID users, 302z) are in place. Step 4 (Entra
sign-in to SQL) waits until there is a SQL Server in Entra.

## 1. The pieces in the repository

| File | What it does |
|---|---|
| `.github/workflows/azure-deploy-jbg-dev.yml` | Builds the package and deploys it to the App Service slot. Runs by hand until the push trigger is turned on. |
| `startup.sh` | The App Service start command: `python src/JBGServe.py`, one process. |
| `requirements-azure.txt` | What App Service installs: `requirements.txt` and `requirements-fastapi.txt` without PyTorch, TensorFlow/Keras and JAX/Flax, at the versions in `constraints-tested.txt`. The workflow copies it over `requirements.txt` in the package. |
| `build_info.json` | Written by the workflow (commit, branch), shown on the Om tab, since the package has no `.git`. |

Without the neural-network frameworks their algorithms show as "not
installed on this server" on the Configuration tab and cannot be chosen
(303f). Every other algorithm is the same as on Windows.

## 2. Prepare the Azure side

- **App Service plan:** Linux, at least 4 vCPU and 16 GB memory for real
  training runs (the worker processes share the plan's memory). Scale up,
  never out.
- **Web App:** runtime Python 3.13, a deployment slot `dev` if that is the
  organisation's habit.
- **One instance only.** JBG's server starts and tracks its own worker
  processes, so a second instance would neither see nor stop them. Keep
  *Scale out* at 1 instance and automatic scaling off. For the same reason
  `startup.sh` starts one process, not several Gunicorn workers.
- **Always on:** on, so that running jobs and the dispatcher are not stopped
  when the site is idle.
- **Startup Command** (Configuration → General settings): `startup.sh`
- **Health check:** path `/api/health`.
- **Deployment rights:** the self-hosted runner's managed identity may deploy
  to the app. In GitHub, add the secrets `AZURE_TENANT_ID` and
  `AZURE_SUBSCRIPTION_ID`, then replace the two `REPLACE_ME` values in the
  workflow (app name and slot).

## 3. Authentication (Entra ID)

Under *Authentication*, add the Microsoft identity provider for the
organisation's tenant, require authentication and answer unauthenticated
requests with *HTTP 302 Found redirect*. App Service then signs every user
in before a request reaches JBG and sets the `X-MS-CLIENT-PRINCIPAL` headers
that JBG reads (302z). Each user sees only their own projects, datasets,
configurations, runs and models.

## 4. App Settings

Set these under *Environment variables* (App Settings). Put passwords in Key
Vault and refer to them as `@Microsoft.KeyVault(SecretUri=...)`.

| Setting | Value |
|---|---|
| `SCM_DO_BUILD_DURING_DEPLOYMENT` | `true` (App Service installs `requirements.txt` when the package arrives) |
| `JBG_AUTHENTICATION` | `entra` |
| `JBG_ENTRA_TENANT_ID` | the tenant (directory) ID whose users may sign in |
| `JBG_DATA_ROOT` | `~/jbgdata` (the App Service's persistent home folder: logs, CSV files, models and results survive restarts and new deployments) |
| `DEFAULT_N_JOBS_DESIRED` | workers per step, for example the plan's vCPU count |
| `JBG_LOG_SENSITIVE_DATA` | `0` |

Not needed: `JBG_HOST` and `JBG_PORT`. On App Service, JBG listens on
`0.0.0.0` and the port App Service gives it.

**Without SQL Server (for now)** the metadata (projects, datasets,
configurations, runs and models) is kept in a SQLite file under
`JBG_DATA_ROOT`. Leave the `JBG_SQL_*`, `JBG_SOURCE_*`, `JBG_PREDICTIONS_*` and
`JBG_METADATA_*` settings out.

**Later, with SQL Server** (step 4), add the settings below. JBG uses one SQL
Server for its three kinds of data (303o): source data, predictions and
metadata, each in a catalog and schema of its own.

| Setting | Value |
|---|---|
| `JBG_SQL_HOST` | the SQL Server |
| `JBG_ODBC_DRIVER` | `ODBC Driver 18 for SQL Server` |
| `JBG_SOURCE_CATALOG`, `JBG_SOURCE_SCHEMA` | the catalog and schema source tables are suggested from |
| `JBG_PREDICTIONS_CATALOG`, `JBG_PREDICTIONS_SCHEMA` | where predictions are written; `JBG_PREDICTIONS_TABLE` optionally names the default table |
| `JBG_METADATA_CATALOG` | a database of its own, for example `JBG`, never a data catalog |
| `JBG_METADATA_SCHEMA` | optional, for example `jbg_ai` |
| `JBG_METADATA_USERNAME`, `JBG_METADATA_PASSWORD` | a SQL login for the metadata (Key Vault) |

The metadata database is created at the first start if the login may create
databases (302w). Otherwise every page says what to create (302y). To move
the projects from the SQLite file, stop the app and run
`scripts/migrate_metadata_store.py` over SSH (303b). Check in the SSH console
that the ODBC driver is there: `odbcinst -q -d` should list *ODBC Driver 18
for SQL Server*.

## 5. Deploy

In GitHub: *Actions* → *Build and deploy JBG to Azure Web App (dev)* → *Run
workflow* on the `dev` branch. When it works, turn on deploying on every
push to `dev` by removing the `#` in front of the push trigger in the
workflow.

## 6. Checklist

1. The workflow finishes. The site's log stream shows App Service installing
   the requirements, then `JBG web interface: http://0.0.0.0:8000/` (or the
   port App Service gives) and no start error. A wrong combination stops the
   start with a clear message: local mode on App Service, or Entra mode
   without `JBG_ENTRA_TENANT_ID`.
2. The Om tab shows the version and the deployed commit.
3. Settings → Server shows: Sign-in to JBG *Microsoft Entra ID (App Service)*,
   the metadata store, the data folder under the home folder, and the CPUs and
   memory of the plan.
4. Two users sign in. Each creates a project and sees only their own.
5. A training run on a small CSV dataset finishes. The processes-and-memory
   chart on Träning shows its workers, and Stop now stops a second run.
6. Restart the app. The projects, runs and models are still there.
7. The PyTorch, Keras and Flax algorithms show as not installed.

## 7. Backups

- The App Service's home folder (`JBG_DATA_ROOT`): App Service backups, or an
  Azure Files share mounted there instead.
- Later, the metadata database: the SQL Server's own backups.

The two belong together: a model's row in the metadata refers to its files.
