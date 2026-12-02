# 302o: Feature investigation worker reuse

## Windows 302n benchmark (1200 rows, candidate budget 12)

The 18 scenarios completed, with no observed surviving children. All 150 grid
fit-entry probes reported one implicit job. The reference linear loky process
counts changed from 26/26/26 to 1/4/6 at 1/2/4 workers. Peak summed RSS fell
from 2045/1202/1192 MiB to 143/451/719 MiB. Validation results were unchanged.
The threaded JBG logistic factory reported one OpenMP runtime at 24 threads
in 18 of 50 factory probes. This is a reported limit, not measured activity.
The factory benchmark used 566/1210/1809 MiB with loky; import profiling is
needed to attribute the additional memory and startup overhead.

Feature search used 2.886/16.009/14.822 seconds and 183/543/901 MiB at 1/2/4
workers. The two parallel cases observed 6 and 12 distinct children, with
116 attempts and 36 subsets in each case. The source confirms separate pools
for each of two outer searches and the final development search.

## Implementation

One study-local executor is shared by the sequential search scopes, with
spawn retained. Capacity is checked per scope and a changed ceiling replaces
the executor. Independent candidate jobs still receive only their scope's
training data and construct fresh models. No worker-side dataset cache is
introduced. Parent-side ordered batch commits, fit accounting, seeds,
validation partitions, checkpoint rules and pause boundaries are unchanged.
Standalone Search.run retains its local executor. Pool shutdown waits for
running tasks and cancels pending tasks, before diagnostics or on exception.
Existing source-hash checkpoint compatibility rules still apply across versions.

## Verification and follow-up

Repeat the feature benchmark with workers 1, 2, 4, rows 1200, budget 12.
Compare observed children, peak processes, RSS, elapsed and workload times,
recommendation, nested validation and attempts. Pool reuse should reduce
process creation, not necessarily peak memory: workers remain alive during
outer validation. No adaptive serial threshold or backend change is made.
Repeat on larger workloads before deriving a policy. Cancellation by forced
process termination, container memory limits, dataset serialization and
estimator import profiling remain separate tasks.
