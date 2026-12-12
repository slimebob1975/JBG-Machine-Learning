# JBG Machine Learning - Active BACKLOG

This file lists open work only, with the rules for keeping it. Done work is
recorded in `CHANGELOG.md` (newest first). The BACKLOG as it stood at revision
300p, with every item and decision note since revision 188c, is kept unchanged
in `docs/backlog_archive_300p.md`. Each item says where it was asked or found.
A revision ticks the items it does (`[x]` with its revision number), and ticked
items leave this file at the next cleanup.

Ticked items of revisions 300r to 302b were moved out in 301n, 301v and 302e
(the rule above). `CHANGELOG.md` keeps what each did.

## Current priorities (decided 2026-11-18, reviewed 2026-11-23)

Stabilise before any new development: loose threads and bugs reported in use
first, everything else deferred. New development needs an explicit priority
decision.

### Now: stabilisation

- [ ] Bugs reported in use: added here as they are found.
- [ ] In the version after 303o's: stop reading the settings names before
  303o (`DEFAULT_HOST`, `DEFAULT_*_CATALOG`, `DEFAULT_*_TABLE`,
  `JBG_METADATA_DB_*`), once every installation uses the new ones.
- [ ] Decide whether the two saved-model fixtures in the tests folder
  (config-save and model-save, .sav) stay tracked: `.gitignore` excludes
  them, but they were committed before (found with 303p). Check first that no test needs them as
  committed files.
- [ ] If wanted: a 0.1 step on the share slider (303t), so that for instance
  72.9 can be set exactly (the step is 1 %).
- [ ] The interim configuration catalog (285d, design gap 10): project runs
  use the configuration repository since 288a, but the API still serves
  Voilà's saved configurations (`GET /api/configurations`,
  `JBGSavedConfigurations`), runs submitted by a Voilà configuration name and
  the SQL sign-in for a Voilà configuration. Nothing in the web GUI uses
  them. Remove them when Voilà is retired, which is not yet planned (kept,
  decided 2026-11-24). The open 285d item on marking unusable SQL
  configurations in that list goes with them.
- [ ] SQL acceptance (from 272 and 279ai): the container gate cannot test SQL.
  Agreed 2026-11-24: daily use of the web GUI on SQL projects covers most of
  `tests/SQL_REGRESSION_PROTOCOL_248.md` (written for Voilà). Rewrite it as a
  shorter checklist for the web GUI, and run it once when Voilà's retirement is
  planned.

### Now: pre-Azure stabilization

- [ ] Modernize and execute SQL/CSV web GUI acceptance protocols during
  Azure acceptance, rather than before deployment.
- [ ] The resource management item below: one check on Azure.
- [ ] Decide whether to retire the legacy Voilà interface before Azure.
- [ ] Modernize README (done in 303n) and establish a tested, tagged pre-Azure release.
- [ ] Verify portable configurations against the actual Azure installation
  when available; local computational settings remain destination-owned.

### Resource management (simplified in 302u)

What is in place and what was measured: `docs/resource_management.md`. The
302l–302t audit documents and benchmark scripts were removed in 302u and are
in Git history. No calibration programme, cost model or shadow policy unless
a real run shows a problem (decided 2026-12-02).

- [ ] One check on Azure: worker ceiling, cgroup memory figures in the
  heartbeat log and the Översikt peaks, and Stop now on a running run.
- [ ] Feature search with cheap estimators ran faster serially (302s). After
  302v and 303v lowered the start-up cost (importing JBGHandler: 9.6 s on
  Windows before 303v), decide whether small candidate budgets should use one
  worker.
- [ ] Only if concurrent runs are enabled: one worker budget shared by runs.

### Later, if asked

- [ ] Export one project (with its datasets, configurations and models) from the
  GUI and import it in another installation or for another user, building on
  the portable configurations (302h–302k). The whole store moves with
  `scripts/migrate_metadata_store.py` (303b).

### Pending decision

- [ ] DN-06's decision on which estimators go on (300c, 300l). The user
  decides when.

### Deferred: future development (in rough order)

**Runs and results**

- [ ] Empirical sampling of the Dark Number value's share (asked 2026-12-09,
  from the user's study of ALF97 and ALF24 shares). 303t counts one assumed
  share for all hidden cases (best the amount-weighted share). The study shows
  shares far from any simple distribution (59 % of ALF97 exactly at 100 %, a
  hump at 20-30 %) and falling with the amount (ALF24: 71 % in the lowest
  amount decile, about 35 % above the median). The next step, if one factor
  proves too coarse: in each sampling iteration, draw each hidden case's share
  from the known cases' observed shares in the same amount band (and kassa
  where there are enough cases, else the national band), which keeps both the
  shape and the link to the amount. Other segments may matter as much as the
  amount: the benefit regime (today one configuration per regime) and
  part-time against full-time benefit, which have shown different shares
  (user's second study, 2026-12-10). Needs the known cases' share as a
  metadata column (never a feature), fixed non-overlapping amount bands,
  a fallback or shrinkage for small cells, and a run log of the bands used.
  Clustered draws per person or decision if one person has many periods.
  Not normal or beta draws: the study rules out the first and a plain beta
  misses the mass at 100 %.
- [ ] Recovering an interrupted or failed training run from its last completed
  part (asked 2026-12-07). Results repeat exactly (fixed seeds for holdout,
  folds and pipelines), so a recovered run can match an uninterrupted one.
  Proposed in stages: (1) save each spot-check combination's cross-validation
  result in the run's folder and reuse them, refusing when the data,
  configuration or library versions differ; (2) save the fitted model after
  the final training, so evaluation, feature importance, Dark Numbers and
  prediction restart from it; (3) later, checkpoints inside the final grid
  search (JBG's own loop instead of GridSearchCV, as the feature investigation
  does). To decide: a new run linked to the interrupted one ("recovered from
  …") or the same run; a Recover button in Run History and the Training tab's
  run panel for interrupted and failed runs. Shares the queue design with
  pausing a feature investigation.
- [ ] Pausing and resuming a feature investigation (299i; the engine keeps a
  snapshot), if Standard and Extended searches prove long.
- [ ] The group-disjoint holdout for more than two classes (noted with 298g):
  `JBGValidation148` refuses it ("Person-disjoint validation currently
  requires binary classification"). Grouped cross-validation has no such
  limit.
- [ ] The feature investigation for all classes at once (one against the rest
  for each class, shared folds, class-aware metrics and an aggregated
  ranking). Today more than two classes means the target class against the
  rest (299i).

**Configurations and datasets**

- [ ] If wanted: switch a dataset to or from the prediction role (noted with
  298f; compatibility and column roles to settle).
- [ ] If wanted: in the roles form, choosing a second class or ID column
  could reset the former one in the browser (now refused on save, noted with
  298a).
- [ ] If wanted: durations between two date columns, choosing the date parts
  per column, and dates in other formats than ISO (noted with 298h).
- [ ] Rarely needed (agreed 2026-11-12): general ID handling in the engine's
  SQL path, so that uniqueidentifier and text IDs work as CSV IDs already do
  (row ordering, holdout split, writing predictions back, the key types of
  the result table). SQL ID columns are whole numbers only (298i).
- [ ] If wanted (from the Voilà P3 list): the row limit also as a percentage
  or a fraction. The web form takes a whole number, and empty reads all rows.

**Operation**

- [ ] The language choice stored per user on the server (design decision 6).
  Today it is a browser cookie (`jbg_lang`).

**Dark Numbers** (the plan `docs/dark_numbers/JBG_Dark_Number_Analysis_2_0_Implementeringsplan.md`, the contract `DN-01_method_contract.md`)

- [ ] Postponed 2026-11-27: a fake-data generator that reads the JSON
  specification of 301o and writes a synthetic dataset (in the GUI or as a
  script). The export is enough for now.
- [ ] A production-like synthetic dataset for the validation study, generated
  from aggregated profiles (2026-11-19). The generator and summary received
  then stay outside the repository.
- [ ] Known limitation (301a): the Dark Numbers correction test's own sampling
  choices (SMOTE, SMOTE from rows not relabelled, Undersampling 1 : 1) keep
  their fixed ratios and do not follow the share sliders. The default, "Som
  pipelinen", follows them. Make the own choices use the shares, if wanted.
- [ ] DN-05: mixture-proportion estimation (PU-SCAR, calibrated
  probabilities), tested with the study before any engine work (300c).
- [ ] If wanted: the memorisation rule as settings. It is still fixed in
  `JBGDarkNumbers.py` (fit 0.95 and a gap of 5 percentage points, 0.99 without
  an unseen accuracy).
- [ ] An adaptive flip fraction, adjusted to the class size, settable in the
  Dark Numbers section (asked 2026-11-18; a fixed 0.2 by default today).
- [ ] Dark Numbers per subgroup of a categorical column, chosen in the Dark
  Numbers section (asked 2026-11-18). First version: one estimation for the
  whole population, divided among the categories in proportion to each
  category's alpha-weighted false positives, with a minimum category size,
  shown per category and in the growth view. Then several levels, each first
  level group with its own complete estimation. The full description is in
  the archive.
- [ ] For v2: `c` on the cross-trained model's own test part within its
  all-data estimate.
- [ ] DN-04: mislabelling and sensitivity analysis.
- [ ] DN-07, what remains: choosing the method in the interface. The settings
  and the results are in place (298c to 300n).
- [ ] DN-08: a controlled production pilot, after the method has settled.

**Modelling and performance** (ideas from the Voilà era that still apply to
the engine, not scheduled)

- [ ] Search budget and cost: measure fit counts, time and memory, and
  improve the time estimates for Quick, Standard, Extended and Custom (178).
- [ ] Investigation row limits: reproduce the 200-row class-support failure,
  and compare bounded selection with stratified sampling (279n).
- [ ] Optional fold checkpoints for expensive feature-search candidates.
- [ ] A composite model-selection objective that aggregates ranks per metric
  (MCC, balanced accuracy, ROC-AUC), beside single-metric selection.
- [ ] High-dimensional feature search: subset-size coverage and nested
  cross-validation.
- [ ] New estimator families as opt-in candidates: XGBoost first, then
  fastai, and native CatBoost in the ordinary search only with pipeline-local
  encoders.

**Platform**

- [ ] A replaceable DataLayer contract for SQL, CSV and future sources
  (capabilities, dataset identity and revisions, reading, results, corrections,
  authorization).
- [ ] Package structure: move the flat `src/` layout into subpackages by
  responsibility, and split modules with mixed responsibilities, `JBGMeta.py`
  first, behind stable import facades.
- [ ] htmx and Fluent web components (design decision 2), pinned with
  integrity hashes, with the first view that needs client-side behaviour. The
  interface uses plain JavaScript (294a) and charts drawn on the server
  (299k) so far.
- [ ] `fastapi_offline` and the offline Swagger setup (282b) are temporary and
  may be replaced. The interface itself makes no requests outside the server
  since 300j.
- [ ] Azure App Service (Linux), decided 2026-11-24. SQL access by Entra login
  or SQL logins as today. Planned in this order, each a revision:
  1. [x] 301x. Running as a service: a start command without PowerShell
     (`python -m JBGServe`, host and port from the environment), one setting
     for the data root (models, results, CSV files, logs; an Azure Files share
     in Azure, today's folders by default), an option to log to standard
     output, and the username without `os.getlogin()` (which fails without a
     terminal).
  2. [x] 302z. Users identified through Entra ID: App Service authentication
     passes the user's object ID and tenant in headers it sets itself, and
     every project, run and model is keyed to them (`JBG_AUTHENTICATION`,
     `JBG_ENTRA_TENANT_ID`). Entra mode is refused outside App Service, local
     mode on it. To verify in Azure with step 3: two users, each seeing only
     their own projects.
  3. [x] 303f, 303i. Packaging and documentation: code deployment to App
     Service's Python 3.13 image like the organisation's other apps (GitHub
     workflow on the self-hosted runner, `startup.sh` with one process,
     `requirements-azure.txt` without the neural networks) and
     docs/deployment/azure.md. Still to do on the Azure side: the App Service,
     its settings and the first deployment, then the checklist in the guide.
  4. Entra sign-in to SQL next to SQL logins: the user's access token from App
     Service used by pyodbc, so queries run with the user's own rights. Works
     with Azure SQL Database and Managed Instance, and with SQL Server 2022
     through Azure Arc. Which SQL server is used is still open.
  Keep the simple access model (design decision 5): SQL rights come from each
  user's own login, and JBG only keeps principals' projects and runs apart.

## Standing rules

- Every revision has a CHANGELOG entry (newest first), an update here, a row
  in the design log (`docs/gui/JBG_web_gui_design.md`), tests in
  `tests/test_revision_<rev>_*.py` (the gate takes revision 280 and up), the
  user guides (`docs/user_guide.sv.md`, `docs/user_guide.en.md`, one section
  per tab) kept in step, and a short "how to try it".
- The full gate (`scripts/run_backend_refactor_tests.ps1`) for engine, worker,
  storage or configuration changes, and at least every fifth revision. `-Quick`
  for interface and documentation changes.
- Privacy: no production catalog, schema or table names, personal data or
  production profiles in the repository, and no runtime logs, datasets, SQL
  text or credentials. Run `scripts/check_documentation_privacy.py` (with the
  local private blocklist) before each commit.
- When changing a dependency of an extracted production method, inspect and
  update historical AST-based test execution namespaces as necessary.
- Swedish texts (`sv.po`, the Swedish user guide) use a comma or a dash
  instead of a semicolon (299m). The one exception is the list of alphas in
  the Dark Numbers calculation table (299f2), where the comma is the decimal
  sign. "Fold" is "del" and "delar", "out-of-fold" is "osedd del" (300i).
- Engine changes must not break the Voilà interface until it is retired. New
  Config fields go in `Config.LATER_KEYS`, server-owned fields in
  `SERVER_OWNED`.
- The regression suite is a safety net: add tests that protect new changes or
  reproduce real failures.

## Closed in the 300q cleanup

The items below were open in the 300p BACKLOG (see the archive) and are
closed here.

- Done, though still unticked:
  - why a run failed, on the Training and Prediction tabs (297e);
  - the result views: model comparison (295a), predictions (296b), paged
    mispredictions with `mispredicted_count` labelled as all labelled rows;
  - the application layer, the FastAPI server and the web interface in its
    phases (284a to 300p), including Voilà retirement items 1 to 4
    (299a to 299j);
  - SQL and CSV as peer data sources (257 to 279n, and in the web interface
    since 288a);
  - the commit and tag of release 0.19.1 (recorded in the archive);
  - DN-01 to DN-03 and the DN-06 validation study (299n to 300c).
- Superseded by the web interface:
  - the CSV enabling and gating steps of revisions 184 to 259;
  - Voilà parity (273a, 273b) and its end-to-end checks in Voilà;
  - Voilà controls: the Model selection label, the integer class-column
    filter, the reclassification widget density, auto-scrolling of
    multi-selects, automatic project names, the CSV "Erase model" button, the
    Regr. test and Regr. suite buttons;
  - Voilà runtime containment, Voilà pause and resume with two workers, the
    revision-176 smoke tests in Voilà, the saved-CSV "Artifact not found" in
    Voilà (279n), Voilà's combined CSV limit and its SQL "Erase models"
    (models are deleted in the web interface since 299e).
- Superseded by later decisions:
  - "Dark Number methodology parked" (reopened 2026-11-16 as JBG Dark Number
    Analysis 2.0);
  - the binding phase order after revision 272 (completed);
  - the old definition of done (now the standing rules above);
  - the link to `docs/backlog_archive_pre_152.md`, which is no longer in the
    repository.
- Not planned (decided 2026-11-09): importing models trained in Voilà into
  the model catalog.
