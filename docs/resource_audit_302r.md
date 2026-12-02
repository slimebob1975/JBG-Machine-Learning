# 302r: Local worker lifecycle and resource recovery

## Scope and motivation

The dispatcher previously discovered children only at forced stop, using a
fresh PID-based tree walk. If the worker root died before the walk, surviving
children could be reparented and become invisible. The dispatcher could then
free its slot and launch another job despite live helpers. A fresh PID lookup
also did not bind discovery to the claimed worker ID. The 302q memory-retry
policy does not change here.

`OwnedWorkerTree` in `src/JBGWorkerLifecycle.py` retains psutil process
identities (PID and creation time) of live, observed descendants. The
local dispatcher observes each launched worker at its normal poll cadence.
It prunes dead identities, follows known surviving branches, and attempts
cleanup of observed helpers when the root exits. It retains the original
Popen handle for the root's exit status. It never uses waitpid to reap that
root through psutil. Zombies are treated as non-executing processes, not as
active workers. Their eventual reaping is the operating system parent's task.

For forced stop, the dispatcher checks the durable job's current claimed
worker ID. It snapshots known descendants and attempts to kill the root first
(to reduce new task creation), then the known descendants, checking identity
before signals. Incomplete known cleanup is logged as a count and retains the
dispatch slot. Root exit with incomplete cleanup delays normal exit handling
until cleanup succeeds (stale-heartbeat handling remains independent). An
incomplete forced stop is not reported as successfully cancelled at that time.
If the root remains alive, a later Stop now can retry; if it exits, normal
reaping may record the job as interrupted.

After a server restart, forced stop can find the exact `python -m JBGRunWorker`
invocation using both run ID and claimed worker ID. Incomplete cleanup of such
an externally discovered tree retains its identities in the current dispatcher
for retry. No broad process-name sweep is performed. No process command lines,
credentials or environment values are recorded. The local-only historical
behaviour of cancelling a running job record when no matching local worker is
found is retained; it is not proof of process termination and is not suitable
as a cross-host cancellation protocol.

Stopping the dispatcher itself releases tracking and log handles without
intentionally stopping a live investigation. Durable job and checkpoint
semantics, cooperative cancellation, statistical parameters and the worker
launcher are otherwise unchanged. A lost claim or unrelated process is not
selected for forced stop solely because it carries the same run ID.

## Verification

The focused lifecycle tests launch lightweight real subprocess trees, not ML
workloads. They exercise abrupt root death, root exit with successful, failed
and cancelled job states, forced cancellation, preservation on server stop,
identity reuse, retained capacity when cleanup is unresolved, exact restart
matching and isolation from an unrelated process. Incomplete cleanup is also
simulated for a worker discovered after restart. The tests do not allocate
large amounts of memory or deliberately exhaust the host.

Run `python -m pytest -q tests/test_revision_302r_worker_lifecycle.py
 tests/test_revision_299g_stopping_runs.py tests/test_revision_285c_dispatcher.py`
(on one line), then the full backend regression gate. Real-process tests must
also pass on Windows. The production ML stack and Azure are separate checks.

## Limitations and next work

This is best-effort polling, not operating-system process containment.
Descendants that are created and orphaned between polls can escape detection.
There is a race between snapshot and termination; access-denied or otherwise
inaccessible processes may be unobservable. Tracking is in memory and is lost
when the dispatcher itself stops. An already orphaned process from a previous
server session cannot generally be attributed safely. Windows Job Objects or
Linux container/cgroup ownership, host-aware coordination, and worker-side
cleanup outside the dispatcher require separate design and verification. No
claim of memory reclamation or absence of all orphan processes follows from
successful cleanup of observed descendants. Do not broaden termination or OOM
retry rules without evidence. Validate with representative workloads and actual
Azure deployment conditions.
