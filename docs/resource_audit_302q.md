# 302q: Resource-adaptive grid fitting

## Verified 302p Windows benchmark

The 1200-row, budget-12 benchmark completed all five cases. Windows host and
effective memory both reported 130709.8 MiB total and 117823.2 MiB available
at initialization, with no detected cgroup restrictions. All 30 reference
linear fit-entry probes reported one implicit job and one thread per detected
native pool. Linear loky peak process counts were one and four for one and
two requested workers. Feature investigation retained the 116 fit attempts,
36 subsets and identical nested validation metrics, with two observed child
processes for two workers. No observed child survived normal completion.
The benchmark did not exercise actual memory pressure.

## Grid fitting and retry contract

Previously the adaptive executor only surrounded GridSearchCV construction;
actual fitting and final refitting were outside its retry loop. The new
`fit_grid_with_memory_retry` helper surrounds the fit operation (including
its existing confirmed sparse-input compatibility retry). Every attempt
enters and leaves the independent-fit scope. Explicit MemoryError, ENOMEM,
and Windows allocation/commit-limit error codes 8, 14 and 1455 qualify for
worker reduction. The next count is max(1, floor(previous / 2)), additionally
subject to a fresh effective-memory guard check. The count never increases.
At one worker the allocation error is propagated. Ordinary estimator errors,
TypeError, generic RuntimeError/SystemError, permission errors, pickling
errors, cancellation and ambiguous worker termination do not trigger this
new retry policy. Existing error wrapping and final ordinary-fit fallback
outside the retry helper are retained. The final exception remains chained.

Every resource retry restarts the complete grid with an unfitted clone of
the search and the same model parameters, scoring, CV partitions and seeds.
Failed partial results are not merged. Actual work can exceed the planned
candidate/fold count because previous attempts may have completed some fits.
The attempt count, previous and next workers and error type are logged, and
the timed final-fit progress estimate is cleared after the first retry.
A recovered search reports total elapsed fit time and final worker count,
but does not teach the timing history or claim an estimate accuracy from an
invalidated forecast. The ordinary no-retry timing path is unchanged.

## Memory guard coverage

Ordinary CV now checks effective pressure before dispatch, preserving its
fold object and fit parameters. The application Dark Numbers path checks
pressure before direct correction and again before resource-driven sample-size
regression. Its nested estimator count is reduced before construction and
its outer adapter request reflects that count. Experimental fallback checks
pressure during worker selection and again before launching isolated tasks.
Task identities, folds, repeats, flip rates and sampling policies are unchanged.
Existing Dark Numbers and generic executor retry policies remain in force.

## Limitations and follow-up

This is not continuous memory enforcement. A single fit may still fail.
Joblib context exit is not proof that all reusable processes are gone or
memory has been returned to the operating system. Worker termination may
reflect OOM or a native crash; the new grid retry does not infer a cause from
termination alone. Container-wide OOM kills cannot be caught inside the killed
process. Existing generic adapter retries do not independently change an
embedded estimator's explicit worker count. Standalone research callers and
per-sample guard rechecks, native thread propagation, abnormal cleanup and
per-fit memory estimation remain follow-up work. Validate Azure resource
behaviour separately. No production-scale timing or recovery guarantee is
claimed from synthetic fault injection.
