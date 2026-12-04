# Resource management and parallelism

How JBG decides how many workers to use, and how it protects memory. Written at
302u, which replaced the 302l–302t audit documents and benchmark scripts with
this page. Both remain in Git history (tag v0.20.4 and the commits up to 302t).

## What is in place

| Mechanism | Where | What it does |
|---|---|---|
| Worker ceiling | `JBGResourceMonitor157.resolve_parallel_workers` | One rule everywhere: the requested count (or all CPUs when -1/None), capped by `effective_cpu_count()` and the installation setting `DEFAULT_N_JOBS_DESIRED`. |
| CPU count | `effective_cpu_count()` | `joblib.cpu_count()`. Affinity (also on Windows), Linux cgroup CPU quotas and `LOKY_MAX_CPU_COUNT` are already accounted for. |
| Memory figures | `memory_capacity()` | Host memory, capped inside a Linux container by the process's memory cgroup (v2 `memory.max`, v1 `memory.limit_in_bytes`) under `/sys/fs/cgroup`. Windows uses host figures. |
| Memory guard | `safe_grid_workers()` | Before a parallel step starts: one worker if available memory is below 1 GiB or below 15 % of the effective total. Used by grid search, CV, feature search and Dark Numbers. |
| No hidden nested pools | `JBGParallelExecution.independent_fit_scope` | Inside fits, an estimator with `n_jobs=None` stays serial and supported BLAS/OpenMP pools use one thread. Explicit outer worker counts are unchanged. |
| Grid search sizing | `memory_sized_workers()` | 303m: the final grid search starts no more workers than 80 % of free memory holds at the peak memory of one cross-validation worker of the chosen pipeline (`worker_memory_peak()`, sampled every 5 s). Without a measurement the count is unchanged. |
| Grid search retry | `fit_grid_with_memory_retry` | On an explicit allocation failure during the fit: halve the workers, build a fresh search, fit again. Other errors and killed workers are not retried. Timing calibration skips retried searches. |
| Feature search pool | `JBGFeatureSearch._StudyCandidatePool` | One process pool per study, reused across outer folds and the development search, closed on exit, failure or pause. |
| Worker cleanup | `JBGWorkerLifecycle.OwnedWorkerTree` | The dispatcher remembers a worker's descendants (PID and creation time) while polling, so they are killed after the worker ends or on Stop now, also when the worker itself crashed. Incomplete cleanup is logged. Stop now can be pressed again. |
| Heartbeat | `training_heartbeat()` | Grid search logs elapsed time, available memory and process-tree RSS every 30 s. |

The statistical workload never depends on the worker count: folds, repeats,
candidates and correction-factor experiments come from the configuration.

## Numbers worth remembering (Windows, 24 CPUs, synthetic data)

- Bounding implicit nested jobs cut serial peak RSS for a reference logistic
  grid search from about 2 GB to about 140 MB.
- Reusing the feature-search pool made 2–4 worker runs about 54 % faster.
- Cold process pools cost seconds. For cheap estimators serial or threads win
  on a single search, while warm pools (reused workers) beat serial by about 3x.
- Importing `JBGMeta` loaded torch, TensorFlow, Keras and JAX: about 10.6 s
  and 430 MB more than scikit-learn alone, in every spawned worker as well.
  Since 302v they load only when a neural-network algorithm is built or a
  saved neural-network model is opened (`JBGNeuralEstimators`,
  `JBGJaxTransformers`).
- The Intel OpenMP runtime (`libiomp5md.dll`) ignored the thread limit under
  the threading backend. Which package loads it was not isolated, most likely
  one of the neural-network frameworks. Check again after 302v.

To measure import cost again: `python -X importtime -c "import JBGMeta" 2> imports.txt`
from `src`.

## Known limits

- Windows Job Object memory limits are not read.
- The memory guard does not predict an estimator's own memory need.
- An OOM kill of a worker is not retried (it cannot be told apart from a native crash).
- Process tracking is in memory: descendants started and orphaned between two
  polls, or while the server is down, are not seen.
