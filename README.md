# JBG Machine Learning

JBG Machine Learning trains classification models on tabular data and uses them to classify new
rows. It learns from rows that already have a class, compares many combinations of preprocessing
and algorithms, evaluates the best one on data it has not seen, and saves it as a model. The model
then suggests a class for rows that lack one. Data come from Microsoft SQL Server tables or CSV
files (also Excel sheets), and may mix numbers, categories, dates and free text.

The application is a web GUI served by FastAPI, with the machine-learning engine in Python
(`src/`). It runs on a Windows workstation for one user, or on Azure App Service for several users
signed in with Microsoft Entra ID. The interface is in Swedish or English.

## Main capabilities

- **Projects** that hold everything for one task: datasets, configurations, runs and models, each
  user's own.
- **Datasets** from SQL Server tables, CSV files or Excel workbooks, with column roles (ID, class,
  numeric, categorical, text, date and group columns), suggested automatically and validated
  before use. Profiles, class distributions, a two-dimensional visualisation (PCA, t-SNE or MDS
  with K-means clusters and outliers) and an anonymous data specification for generating fake data.
- **Configurations**, versioned, with the full pipeline in the order it runs: text processing,
  data split, scaling, over- and undersampling, dimensionality reduction, about fifty algorithms,
  decision rules, evaluation and Dark Numbers. Configurations can be exported and imported as JSON
  and copied between projects.
- **Training runs** that try every chosen combination with cross-validation on the training part,
  pick the best by the chosen metric (MCC by default), tune it with a grid search, evaluate it on a
  holdout part and save it. Runs are queued on the server and continue when the browser is closed.
- **Results**: evaluation on the holdout data, confusion matrices, model comparison,
  mispredictions (which can be corrected in the source data), permutation feature importance and
  Dark Number estimates.
- **Feature investigations** that search for a smaller set of columns that predicts as well as all
  of them, with nested cross-validation.
- **Prediction** of rows without a class, written back to SQL Server or downloaded as a file.
- **Run history** with every run's settings, comparison of two runs and re-running a run.
- **Export** of every view to Excel or CSV, with the project, dataset and pipeline recorded.
- A metadata store in a local SQLite file or a SQL Server database of its own.
- Logs that keep data values out by default.

## The work order

The tabs follow the work, from left to right:

1. **Projects**: create or open a project. Its source, SQL or CSV, is fixed when it is created.
2. **Dataset**: add data, set the column roles and validate the dataset.
3. **Configuration**: choose the machine-learning settings, and choose the configuration for runs.
4. **Training**: start a training run or a feature investigation, and follow it.
5. **Results**: see how good the model is, and correct mislabelled rows.
6. **Models**: choose the model to use for prediction.
7. **Prediction**: classify rows without a class.

**Overview** summarises all your projects and the open one, **Run History** lists every run,
**Settings** holds the language, the export format and the server's settings (read-only), and
**About** holds the user guide. The line below the title always shows the open project, the
active training dataset, the chosen configuration and the chosen model.

The user guide, in [English](docs/user_guide.en.md) and [Swedish](docs/user_guide.sv.md),
describes every tab in detail.

## How a training run works

1. The labelled rows are split into a training part and a holdout part (20 % by default). With a
   group column, for example a person's identity, groups can be kept on one side of the split.
2. Text columns are processed (categorisation, word n-grams, stop words and similar), and dates
   become year, month and weekday.
3. Every chosen combination of scaling, oversampling, undersampling, dimensionality reduction and
   algorithm is cross-validated on the training part. Sampling and reduction are fitted inside each
   fold, so the validation folds never see synthetic or transformed data from themselves.
4. The best combination by the chosen metric is trained on the whole training part, with a grid
   search over the algorithm's parameters if the configuration has any.
5. The model is evaluated on the holdout part, which nothing before has touched. It can then be
   retrained on all labelled rows for use.
6. Optional steps follow: permutation feature importance on the holdout part, Dark Number
   estimates and prediction of the rows without a class.

The scoring metric defaults to the Matthews correlation coefficient (MCC), which stays informative
when the classes are imbalanced. Accuracy, balanced accuracy, F1, precision, recall, ROC AUC and
average precision are available too.

The pipeline offers six scalers, nine oversampling and sixteen undersampling methods (from
imbalanced-learn), ten dimensionality reductions and about fifty classifiers from scikit-learn and
imbalanced-learn, CatBoost, and neural networks in PyTorch (skorch), Keras and Flax. Algorithms
whose framework is not installed are shown as not installed on the server.

**Dark Numbers** estimate, for a target class, the share of rows registered as another class that
really belong to the target class. The estimate combines the model's false positives and false
negatives, weighted by its probabilities, with a correction factor for overfitting measured by
deliberately relabelling rows. It is an estimate resting on assumptions that cannot be tested on
the data, best used for orders of magnitude and change over time. The user guide explains the
method and its settings.

## Requirements

- Windows 10 or 11 for local use, or Azure App Service (Linux) for several users.
- Python 3.13 (the tested version). An Anaconda interpreter works too.
- Microsoft ODBC Driver 18 for SQL Server, for SQL projects or a SQL Server metadata store.
- A modern browser.
- No GPU is needed.

Install from the repository root, preferably in a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-fastapi.txt -c constraints-tested.txt
```

`constraints-tested.txt` pins the versions the tests passed with. `requirements-azure.txt` is the
same set without PyTorch, TensorFlow/Keras and JAX/Flax, for installations without neural
networks.

Saved models use Python's standard-library `pickle`. If a model holds state that pickle cannot
serialise, install the optional fallback with `python -m pip install -r
requirements-optional-dill.txt`. Load model files only from trusted sources: both pickle and dill
can run code while loading.

## Configuration

Copy the template and edit the copy:

```powershell
Copy-Item .\.env_template .\.env
```

JBG keeps three kinds of data: the **source data** it trains on and predicts from, the
**predictions** it computes, and the **metadata** (projects, datasets, configurations, runs and
models). All three use one SQL Server, each in a catalog and schema of its own:

| Setting | Purpose |
| --- | --- |
| `JBG_SQL_HOST`, `JBG_ODBC_DRIVER` | The SQL Server and its ODBC driver. Empty host: CSV projects and the local metadata file only. |
| `JBG_SOURCE_CATALOG`, `JBG_SOURCE_SCHEMA` | Where source tables are suggested from. Users may register a table from any catalog their sign-in can read. |
| `JBG_PREDICTIONS_CATALOG`, `JBG_PREDICTIONS_SCHEMA`, `JBG_PREDICTIONS_TABLE` | The default destination of predictions (the table is optional). A configuration may name another table. |
| `JBG_METADATA_CATALOG`, `JBG_METADATA_SCHEMA` | The metadata database. Empty catalog: the local file `output/run_jobs/jobs.sqlite`. |
| `JBG_METADATA_USERNAME`, `JBG_METADATA_PASSWORD` | The metadata's own SQL login (empty: Windows authentication). |
| `DEFAULT_N_JOBS_DESIRED` | The most worker processes a run may use; `-1` allows all CPUs, within the memory guard. |
| `JBG_AUTHENTICATION`, `JBG_ENTRA_TENANT_ID` | `local` (one user, loopback only) or `entra` (Entra ID users, on App Service only). |
| `JBG_LOG_SENSITIVE_DATA` | `0` by default. `1` writes SQL and row-level data to the logs; only for trusted local diagnostics. |
| `DEFAULT_SMTP_SERVER`, `DEFAULT_NOTIFICATION_EMAIL` | Optional e-mail notification. |

Users sign in to SQL Server in the GUI, with a SQL login or Windows authentication, and source data
and predictions are read and written with that sign-in. It is kept only in the server's memory and
is never written to `.env`, configurations or models. Do not commit `.env`.

Settings from earlier versions, named `DEFAULT_…` (host, driver, catalogs and tables) and
`JBG_METADATA_DB_…`, are still read in this version. **Settings → Server** lists any that are set,
with the name to use instead.

## Starting the web GUI

From the repository root, in the environment where JBG is installed:

```powershell
& .\scripts\start_fastapi_local.ps1 -Port 8000
```

Then open `http://127.0.0.1:8000/ui/overview`. Local mode listens on the loopback address only.

Without PowerShell, for example as a service, start it with `python src/JBGServe.py`. It reads:

- `JBG_HOST` and `JBG_PORT` (else `PORT` or `WEBSITES_PORT`): the address and port (default
  `127.0.0.1:8000`, or `0.0.0.0` on App Service).
- `JBG_DATA_ROOT`: where logs, CSV files, models, results and the SQLite metadata store are kept
  (default: the repository's folders; `~` is allowed).
- `JBG_LOG_FILE`: a log file besides standard output.

By default the server runs one run at a time and queues the others, oldest first, whatever their
project or user. Each run is a worker process of its own, which may start further processes for
cross-validation and grid search.

### On Azure App Service

JBG deploys as code to App Service's Python 3.13 image: a GitHub workflow in `.github/workflows/`
builds and deploys the package, `startup.sh` starts one server process, and App Service installs
`requirements-azure.txt`. Users sign in through App Service authentication (Microsoft Entra ID),
and each user's projects are kept apart. The steps, the App Settings and a checklist are in
`docs/deployment/azure.md`.

### The metadata store

Projects, datasets, configurations, runs and the model catalog are kept in the metadata store: the
local SQLite file by default, or a SQL Server database of its own when `JBG_METADATA_CATALOG` is
set. Give it its own database (for example `JBG`), never a data catalog whose tables are replaced
by data loads. The server creates the database and schema at start when it may. If it cannot, it
still starts, and every page says what failed and lists the SQL a database administrator can run.

To move the store between the local file and SQL Server, stop the server and run:

```powershell
python scripts/migrate_metadata_store.py --to-sql          # compare only
python scripts/migrate_metadata_store.py --to-sql --copy   # copy in one transaction
```

`--to-sqlite` goes the other way. The source is never changed.

## Resource use

Cross-validation, grid search, feature investigations and Dark Number experiments run in parallel
worker processes. The number of workers is bounded by the CPUs, `DEFAULT_N_JOBS_DESIRED` and the
work available. Memory is guarded too: a parallel step starts with one worker when free memory is
below 15 % (or 1 GiB), the final grid search starts no more workers than free memory holds at what
one cross-validation worker used, and a grid search that runs out of memory starts over with half
the workers. Results never depend on the number of workers.

The Training tab draws the run's processes and memory as the Windows Task Manager counts them.
`docs/resource_management.md` describes the mechanisms.

## Command-line tools

| Command | Purpose |
| --- | --- |
| `python src/JBGServe.py` | Start the web server. |
| `python scripts/migrate_metadata_store.py` | Compare or copy the metadata store. |
| `python scripts/feature_search.py --help` | Run a feature investigation outside the GUI. |
| `python AutomaticClassifier.py -f config\<file>.json` | From `src`: run a JSON configuration saved by the Voilà interface. |
| `python scripts/check_documentation_privacy.py` | Check the documentation for private details. |

## Saved models and privacy

Each training run saves its model in a versioned format with the fitted pipeline, the column
roles and a fingerprint of the source. Before predicting, JBG checks that the data has the columns
and types the model needs, and warns when the source differs. Saved models are meant to be loaded
by the same JBG version with compatible library versions.

Logs are written for every run. By default they leave out SQL text, row values, class names in
matrices, column names in feature importance and local paths, and they are shown only to the user
who started the run. Models, results and predictions are derived from the data: treat them with
the same care as the data itself.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | The engine, the web server (`JBGFastAPIServer.py`, `JBGWebUI.py`) and the run workers. |
| `src/web/` | Templates, the script, styles and the Swedish texts of the web GUI. |
| `docs/` | User guides, resource management, Azure deployment, the GUI design and the Dark Numbers method. |
| `scripts/` | Start, migration, feature-search, privacy and test-gate scripts. |
| `tests/` | The automated tests. |
| `output/`, `logs/` | Runtime data: the SQLite store, run results, CSV files, models and logs (`JBG_DATA_ROOT` moves them). |

## Testing

The test gate runs the tests in groups and writes a summary:

```powershell
& .\scripts\run_backend_refactor_tests.ps1           # the full gate
& .\scripts\run_backend_refactor_tests.ps1 -Quick    # without the end-to-end training runs
```

The full regression is `python -m pytest -q -p no:cacheprovider`. `tests/README.md` has more.

## Troubleshooting

- **Every page shows a metadata store message.** The server could not create or reach the
  metadata database. The page names the problem and the SQL to run. Fix it and restart the server.
- **SQL sign-in fails.** Check the host, the ODBC driver and the login's rights on the catalog.
  After a server restart, sign in again on the Dataset tab.
- **A run waits.** Runs are queued one at a time across all projects; **All my runs** on the
  Training tab shows the queue. A SQL run also waits for a sign-in.
- **A run uses fewer workers than expected.** The log says why: the CPU count, the
  `DEFAULT_N_JOBS_DESIRED` cap or the memory guard. Feature investigations log a line beginning
  with `Feature search parallelism:`.
- **A saved model asks for dill.** Install `requirements-optional-dill.txt`.

## The Voilà interface

The earlier interface, a Jupyter notebook (`JBG_SML_GUI.ipynb`) served by Voilà, still works but
is being retired. It needs `ipykernel`, `jupyterlab` and `voila`, and starts with
`voila .\JBG_SML_GUI.ipynb --port 8866`, or through a local copy of
`start_application_template.ps1`. New features go to the web GUI only.

## Acknowledgements

The project was partly inspired by Jason Brownlee's
[Machine Learning Mastery](https://machinelearningmastery.com/) material, in particular its
approach of spot-checking many algorithms and preprocessing combinations before choosing one.

JBG builds on open-source work: [scikit-learn](https://scikit-learn.org/),
[imbalanced-learn](https://imbalanced-learn.org/), [CatBoost](https://catboost.ai/),
[pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/) and
[SciPy](https://scipy.org/) for the machine learning; [PyTorch](https://pytorch.org/) with
[skorch](https://skorch.readthedocs.io/), [TensorFlow/Keras](https://www.tensorflow.org/) with
[SciKeras](https://adriangb.com/scikeras/), and [JAX](https://jax.readthedocs.io/) with
[Flax](https://flax.readthedocs.io/) for the neural networks; [FastAPI](https://fastapi.tiangolo.com/),
[Uvicorn](https://www.uvicorn.org/), [Jinja](https://jinja.palletsprojects.com/),
[Babel](https://babel.pocoo.org/) and [SQLAlchemy](https://www.sqlalchemy.org/) for the server;
[pyodbc](https://github.com/mkleehammer/pyodbc) for SQL Server; [openpyxl](https://openpyxl.readthedocs.io/)
for Excel; and [psutil](https://github.com/giampaolo/psutil) and [joblib](https://joblib.readthedocs.io/)
for processes and parallelism. The web GUI's charts are drawn on the server as SVG, and the
interface uses plain JavaScript without frameworks.

## License

GNU General Public License v3.0; see `LICENSE`.
