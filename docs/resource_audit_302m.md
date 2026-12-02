# 302m: nested parallelism and fit-entry diagnostics

The 302l Windows report (24 logical CPUs, 1200 synthetic rows) showed 26
peak processes in all three loky linear cases, even with one selected outer
worker. The reference linear estimator did not specify `n_jobs`; neither
did the surrounding joblib backend context. Joblib's context defaults to
`n_jobs=-1`, so operations using `n_jobs=None` can inherit all effective
CPUs. This is a confirmed contract defect in the benchmark and ordinary
JBG executor, and a plausible explanation for the Windows observation.
The precise process attribution in scikit-learn 1.7.2 is not established by
sampled process counts. The local verification uses a different version.

The ordinary estimator factories use defaults for joblib-aware parameters
in logistic regression, forests, neighbors and ensembles, including nested
stacking/voting estimators. There is no blanket `n_jobs=-1` assignment in
those factories. The native CatBoost wrapper explicitly uses one thread.
Feature search already fixes estimator jobs and native limits at one.
Framework-owned thread pools and explicit parallel estimator parameters
remain outside the new scope. Dataset validation uses its existing threading
path and the legacy correction paths remain unchanged.

`independent_fit_scope` sets the inherited joblib default to one, keeps the
caller-specified outer count, and limits supported parent native pools and
loky worker native pools to one during execution. Apply it around ordinary
`execute_n_job` operations and actual grid fitting (not just construction).
Isolated correction tasks also use the explicit serial inherited default.
No estimator parameters, folds, fit counts, search grids or random seeds in
the production engine change. Threadpoolctl restores supported parent limits
on scope exit. This is conservative for serial fits, and is not a universal
CPU ceiling: explicit nested jobs, framework-owned pools and thread-local
OpenMP settings can bypass it. Concurrent threads in the same process should
not independently manipulate process-global native pool limits.

The 302m benchmark uses this execution scope for the reference searches.
Fit-entry probes record process IDs, effective implicit job counts, estimator
job settings and native pool limits before each fit. These are configuration
snapshots, not measurements of actively executing native threads. They include
refits and add small diagnostic overhead. A separate optional `jbg-linear`
case uses the real JBG logistic estimator factory with the same synthetic
pipeline and seed. It requires the complete JBG environment. The feature
benchmark retains its existing execution policy.

Run the same workload and compare against the original 302l report:

```powershell
python .\scripts\audit_resources.py --output .\output\audit_302m --workers 1 2 4 --rows 1200 --budget 12 --cases feature linear nystroem-mlp jbg-linear
```

Compare metrics, actual fit-entry limits, distinct fit PIDs, sampled process
counts, elapsed time and RSS. Do not equate process-tree count with workers,
or allocated native threads with active CPU use. No claim is made that the
Windows anomaly has been eliminated until the repeat benchmark confirms it.
The initial serial/thread/process tradeoffs may change with workload size.
Effective CPU quotas, adaptive worker selection, reusable feature pools,
container memory guards, grid fit retries and abnormal worker cleanup remain
follow-up work. Do not change global defaults based on one small benchmark.
