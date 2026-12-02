# 302p: Effective memory detection and pressure guards

## Verified Windows comparison (302n to 302o)

The uploaded synthetic benchmark uses 1200 rows, candidate budget 12,
24 logical/effective CPUs and the same dependency versions as 302n.

| Workers | Workload seconds (302n / 302o) | Peak RSS MiB (302n / 302o) | Observed children (302n / 302o) |
| --- | --- | --- | --- |
| 1 | 2.886 / 3.451 | 182.9 / 182.9 | 0 / 0 |
| 2 | 16.009 / 7.392 | 543.4 / 543.8 | 6 / 2 |
| 4 | 14.822 / 6.618 | 900.7 / 902.4 | 12 / 4 |

All scenarios completed, with no observed surviving children. Recommendations,
nested validation metrics, 116 fit attempts and 36 evaluated subsets were
unchanged. Pool reuse reduced parallel workload time by 54–55% and cumulative
child creation by two thirds, with essentially unchanged peak summed RSS.
These are single synthetic trials, not production-scale performance claims.

## Shared memory snapshot

`JBGResourceMonitor157.memory_capacity()` returns host and effective bytes,
minimum visible cgroup limit and headroom, detected controller versions and a
partial-detection flag. On Windows the host snapshot is used. On Linux the
process's cgroup membership and mountinfo identify the visible controller
mounts and ancestors. Finite limits and corresponding current usage are read
from memory.max/current (v2) or memory.limit_in_bytes/usage_in_bytes (v1).
Unlimited markers are ignored. For each visible finite limit L and usage U,
headroom is max(0, L - U).

Effective total is the minimum of host total and all visible finite limits.
Effective availability is the nonnegative minimum of host available,
effective total and all finite headrooms. This includes other processes and
page cache in the cgroup; no reclaimable-cache credit is assumed. A known
finite limit with unreadable/invalid usage yields zero conservative headroom
and partial detection. If detection is unavailable, the host snapshot is a
best-effort fallback, not proof that there are no other constraints. Hidden
ancestors, Windows Job Objects and memory.high/swap limits are not resolved.

## Policy and integration

The existing shared `safe_grid_workers` guard uses effective available and
total bytes instead of host-only data. If headroom is below 1 GiB or below
15 percent of effective total, a parallel request becomes one worker. Explicit
available/total arguments retain their test/diagnostic semantics. No per-fit
memory forecast is introduced. One worker is not a guarantee of safe fitting.
Grid search and feature worker selection inherit this change, and feature
search rechecks at each pool acquisition, including resumed scopes. Saved
options and checkpoints are unchanged. A reused pool can be closed when the
worker cap falls. Checks are not continuous enforcement during a fit.

Training heartbeat includes host and effective memory and partial detection.
`audit_resources.py` retains the historical host fields and adds effective
memory capacity, minimum sampled effective availability and detection status.
The benchmark observer measures its own cgroup, which normally also contains
its children. It does not claim to measure independently relocated workers.

## Outstanding work

Apply the shared pressure guard to remaining CV and Dark Numbers paths,
validate actual Azure cgroup exposure, investigate Windows Job Object support
if required, and calibrate memory cost per fit. Resource-failure handling and
forced worker cleanup remain separate revisions. No universal worker/backend
selection heuristic is justified by the small synthetic trials.
