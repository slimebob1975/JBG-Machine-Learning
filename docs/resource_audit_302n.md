# 302n: effective CPU allocation

## Policy

The shared resolver in `src/JBGResourceMonitor157.py` uses the minimum of
logical host CPUs, process affinity (when available), and Joblib's CPU count
(when available). Joblib accounts for supported Linux cgroup quotas and
`LOKY_MAX_CPU_COUNT`. Fractional CPU quotas are rounded up by Joblib. This
integer ceiling is not a reservation or hard bound on native threads.

A positive `DEFAULT_N_JOBS_DESIRED` is an additional ceiling. Zero and negative
caps remain unlimited within effective capacity. A missing or malformed
setting uses the default unlimited cap. Explicit requested work is bounded
by capacity and the configured cap, with a minimum of one worker.

CV, grid-search construction, dataset-validation threads, feature candidate
selection and Dark Numbers correction/fallback selection use this policy.
Feature pools recheck capacity when created, including when a checkpoint is
resumed. Windows process pools additionally respect their 61-worker maximum.
The saved options are not rewritten, so resource changes do not alter the
checkpoint fingerprint. Existing implementation-version resume checks remain.

The 302m fit scope is unchanged. Explicit estimator-level jobs, thread-local
OpenMP settings, third-party frameworks, actual grid-fit retries and container
memory pressure still require separate investigation. CPU quota detection is
best effort and depends on the installed Joblib and platform. A failed quota
probe falls back to the remaining available counts. The legacy unused
fold/repeat helper remains unchanged; actual Dark Numbers folds and repeats
remain independent of CPU capacity.

## Verification and continuation

Use `scripts/audit_resources.py` to record host, affinity, Joblib and effective
CPU counts plus the effective configured worker cap. Compare with the 302l
baseline and 302m fit-entry probes. Test with `LOKY_MAX_CPU_COUNT=2` and an
explicit positive worker cap; neither test simulates the full Azure runtime.
Actual Azure cgroup enforcement, memory budgets and performance remain to be
validated. The expanded BACKLOG records outstanding work and completion criteria.
