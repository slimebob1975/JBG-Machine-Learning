# 302l resource and parallelism audit

## Scope and findings

The audit uses the committed 302k source reconstructed from the supplied
archive and patches. It does not change the production engine or defaults.

- CPU caps: `JBGHandler.py` and `JBGResourceMonitor157.py` resolve ordinary
  CV, final grid search, correction-factor and feature-search caps using
  logical CPU counts. These are not necessarily the CPU quota of a container.
  Joblib's effective CPU count is useful evidence of this difference, but is
  not itself a complete resource admission policy. Dataset validation uses the
  configured cap directly in its threading backend.
- Native threads: `execute_n_job` passes a job count to an outer operation,
  not a universal bound on estimator or BLAS/OpenMP threads. Feature search
  explicitly limits native pools during service execution and in spawned
  candidate tasks. Dark Number isolated execution also limits native pools.
  Ordinary CV and grid search do not enforce the same explicit contract.
- Memory: `safe_grid_workers` reduces concurrency to one when system memory
  is below 15 percent or 1 GiB. It is a preflight check, not an allocation
  reservation, a per-fit estimate or a cgroup memory-budget check. It cannot
  guarantee that even a single fit will fit in memory.
- Grid search: the resource retry in `execute_n_job` surrounds construction
  of `GridSearchCV`, whereas `search.fit` is later executed outside that retry.
  An allocation or worker failure during fit is therefore not retried by that
  wrapper. Do not retry arbitrary model errors or assume every failure is OOM.
  Fit counts in the grid execution log exclude the final refit.
- Lifecycle: the dispatcher defaults to one active run and can be configured
  for more. Its limit is a run count, not a shared CPU or memory budget.
  Server shutdown intentionally leaves workers running. Stop-now kills the
  known process tree, while unexpected worker exit is recorded by reaping.
  Neither source inspection nor a successful synthetic benchmark proves that
  all descendants of an abruptly terminated worker are recovered.
- Existing telemetry: run RSS is the sum of resident memory across the
  process tree and can double-count shared pages. Five-second run samples
  can miss short-lived processes and peaks. Process count is not worker count
  and excludes native thread concurrency.
- Cost estimation: feature search already reports attempted fits and a
  planned bound including diagnostics. Its parallel callbacks report fits
  after candidate completion, not the instantaneous start of each worker fit.
  Ordinary grid search already uses observed CV timing and historical
  calibration. Measure their accuracy before replacing them.

## Reproducible benchmark

From the repository root in the normal Python environment:

```powershell
python .\scripts\audit_resources.py --output .\output\audit_302l --workers 1 2 4
```

The output directory must not already exist. The script runs only synthetic
numeric data, with identical seeds and budgets across worker counts. It does
not connect to SQL or change project configurations. Each case is a fresh
Python subprocess. The feature case calls the actual JBG nested feature
search. Linear and Nystroem/MLP cases are scikit-learn grid-search reference
workloads, not the full JBG training path. Compare loky and threading for
these reference workloads. Feature search uses its existing spawn pool.

The report is `summary.json`. Individual cases retain sampled telemetry,
console logs and workload results. The feature study also writes its normal
synthetic result artifacts. Do not stage the output directory. Review the
report before sharing it. Only the aggregate summary is needed initially.

For a smaller smoke run, use `--rows 200 --budget 3 --workers 1 2`.
For a heavier repeat, use `--rows 5000 --budget 24 --workers 1 2 4` and
increase `--timeout` if necessary. Run on an otherwise idle machine. Repeat
with a different output directory to assess variability. Set the global
worker cap explicitly if necessary and inspect requested versus selected
workers. The benchmark does not change the inherited cap or native thread
settings. The memory guard can reduce selected workers to one.

Metrics: wall time includes interpreter and pool startup, whereas workload
seconds exclude initial imports and synthetic data generation. Sampled CPU
seconds are the sum of last observed user/system times of observed processes,
not exact CPU accounting. Thread count includes idle library threads. RSS is
not unique memory. Short-lived processes, CPU work and peaks may be missed.
Observed children still alive two seconds after the root exits are counted
and cleaned up on a best-effort basis. Unobserved or inaccessible descendants
cannot be ruled out. A timeout or nonzero exit is recorded as a failed case.
Native pool information is the parent's post-workload snapshot, not the
thread count inside every fit. These caveats also apply to cross-platform
comparisons.

## Follow-up before changing defaults

1. Run the benchmark locally, compare results and check reproducibility of
   feature recommendations and fit counts.
2. Compare resource samples and fit plans from representative ordinary JBG
   GUI runs, including cancellation during CV/grid search and after restart.
   Use non-sensitive test data. Confirm that there are no surviving workers
   and that memory returns near the idle baseline.
3. Decide on a container-aware CPU cap and memory budget, then test restricted
   environments before changing the default concurrency policy. Consider a
   shared budget only if concurrent runs are to be enabled.
4. Investigate grid fit resource failures and nested native-thread limits
   independently. Do not change statistical search budgets to hide resource
   failures. The investigation-row-limit issue is still open.
5. Reuse the same benchmark in Azure. Do not extrapolate cloud costs from
   RSS or sampled CPU time alone. Actual allocation, billing and duration
   depend on the deployment.
