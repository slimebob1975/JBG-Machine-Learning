"""Best-effort, file-only resource monitoring for JBG parallel searches.

Never mutate ipywidgets from this thread; never abort fitting from monitor.
"""
from contextlib import contextmanager
import os
from pathlib import Path, PurePosixPath
import re
import sys
import threading
import time

import psutil
from joblib import cpu_count


def cpu_capacity():
    """Best-effort logical, affinity and joblib quota-aware CPU counts.

    Joblib accounts for supported Linux cgroups and LOKY_MAX_CPU_COUNT.
    Its integer quota count rounds fractional CPUs up. This is a worker
    ceiling, not a CPU reservation or an enforcement mechanism.
    """
    try:
        logical = psutil.cpu_count(logical=True) or os.cpu_count() or 1
    except (OSError, RuntimeError, psutil.Error):
        logical = os.cpu_count() or 1
    try:
        affinity = len(psutil.Process().cpu_affinity()) or None
    except (AttributeError, NotImplementedError, OSError, psutil.Error):
        affinity = None
    try:
        joblib_cpus = max(1, int(cpu_count()))
    except (OSError, RuntimeError, TypeError, ValueError):
        joblib_cpus = None
    effective = min(v for v in (logical, affinity, joblib_cpus) if v is not None)
    return dict(logical_cpus=logical, affinity_cpus=affinity,
                joblib_cpus=joblib_cpus, effective_cpus=max(1, effective))


def effective_cpu_count():
    return cpu_capacity()["effective_cpus"]


def configured_worker_cap():
    try:
        return int(os.environ.get("DEFAULT_N_JOBS_DESIRED", "-1"))
    except (TypeError, ValueError):
        return -1


def resolve_parallel_workers(requested=None, *, max_cores=None, configured_cap=None):
    """Resolve JBG's shared CPU-cap semantics without starting any work.

    ``requested`` follows the ordinary executor convention: ``None`` or a negative
    value means all effective logical cores, while a positive value is bounded by both the
    machine and the optional global ``DEFAULT_N_JOBS_DESIRED`` cap.
    """
    if max_cores is None:
        max_cores = effective_cpu_count()
    max_cores = max(1, int(max_cores or 1))

    if configured_cap is None:
        configured_cap = configured_worker_cap()

    if requested is None or int(requested) < 0:
        workers = max_cores
    else:
        workers = max(1, min(int(requested), max_cores))

    if configured_cap is not None and int(configured_cap) > 0:
        workers = min(workers, int(configured_cap))
    return max(1, workers)


def _mount_path(value):
    """Decode the octal escaping used in Linux mountinfo paths."""
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), value)


def _cgroup_memory_pairs(proc=Path("/proc/self")):
    """Yield visible (limit, usage) files for this process and its ancestors.

    Resolve membership against mount roots, not a guessed host cgroup path.
    A namespace may hide higher ancestors; those cannot be measured here.
    """
    memberships = {}
    for line in (proc / "cgroup").read_text().splitlines():
        _, controllers, member = line.split(":", 2)
        if not controllers:
            memberships["cgroup2"] = PurePosixPath(member)
        elif "memory" in controllers.split(","):
            memberships["cgroup"] = PurePosixPath(member)
    seen = set()
    for line in (proc / "mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        fields, fs = left.split(), right.split()
        kind = fs[0]
        if kind not in memberships or (kind == "cgroup" and "memory" not in fs[2].split(",")):
            continue
        root = PurePosixPath(_mount_path(fields[3]))
        mount = Path(_mount_path(fields[4]))
        member = memberships[kind]
        try:
            relative = member.relative_to(root)
        except ValueError:
            # Private cgroup namespaces may expose membership as / while
            # mountinfo still describes a non-root host subtree.
            if member != PurePosixPath("/"):
                continue
            relative = PurePosixPath(".")
        if ".." in relative.parts:
            continue
        directory = mount / relative
        names = (("memory.max", "memory.current") if kind == "cgroup2"
                 else ("memory.limit_in_bytes", "memory.usage_in_bytes"))
        while True:
            pair = (kind, directory / names[0], directory / names[1])
            if pair not in seen:
                seen.add(pair)
                yield pair
            if directory == mount:
                break
            directory = directory.parent


def memory_capacity(*, proc=Path("/proc/self"), linux=None):
    """Return host and effective memory in bytes; best effort, no enforcement.

    For every visible finite cgroup limit, headroom is limit minus current
    usage (including cache and other processes). Do not add reclaimable cache
    back: the result deliberately errs on the conservative side.
    """
    host = psutil.virtual_memory()
    total, available = int(host.total), int(host.available)
    limits, headrooms = [], []
    sources = set()
    partial = False
    if linux is None:
        linux = sys.platform.startswith("linux")
    if linux:
        try:
            for kind, limit_file, usage_file in _cgroup_memory_pairs(proc):
                try:
                    raw = limit_file.read_text().strip()
                    if raw == "max":
                        continue
                    limit = int(raw)
                    # v1 uses a very large page-aligned LONG_MAX sentinel.
                    if kind == "cgroup" and limit >= 2**60:
                        continue
                    if limit < 0:
                        partial = True
                        continue
                    limits.append(limit)
                    sources.add(kind)
                    try:
                        usage = int(usage_file.read_text().strip())
                        if usage < 0:
                            raise ValueError("negative memory usage")
                    except (OSError, ValueError):
                        # Known finite ceiling but unknown consumption: do not
                        # assume that the full limit is free.
                        partial = True
                        headrooms.append(0)
                    else:
                        headrooms.append(max(0, limit - usage))
                except FileNotFoundError:
                    # Missing controller files are normal on some mounts.
                    continue
                except (OSError, ValueError):
                    partial = True
        except (OSError, ValueError, IndexError):
            partial = True
    effective_total = min([total, *limits])
    effective_available = max(0, min([available, effective_total, *headrooms]))
    return dict(host_total=total, host_available=available,
                effective_total=effective_total, effective_available=effective_available,
                cgroup_limit=min(limits) if limits else None,
                cgroup_headroom=min(headrooms) if headrooms else None,
                memory_sources=sorted(sources), memory_detection_partial=partial)


def safe_grid_workers(requested, *, available=None, total=None, min_fraction=0.15, min_bytes=1024**3,
                      operation="GridSearchCV"):
    """Conservatively cap new searches at one worker under strong memory pressure.

    Metrics failure is non-fatal and leaves the caller's concurrency unchanged.
    """
    requested = max(1, int(requested))
    try:
        if available is None or total is None:
            snapshot = memory_capacity()
            available, total = snapshot["effective_available"], snapshot["effective_total"]
        if total < 0 or available < 0:
            return requested, None
        fraction = available / total if total else 0.0
        if requested > 1 and (fraction < min_fraction or available < min_bytes):
            return 1, (f"{operation} memory guard: effective free RAM {available / 2**20:.0f} MiB "
                       f"({fraction:.1%}); reducing workers {requested} -> 1 "
                       "before search starts")
    except (OSError, RuntimeError, ValueError, AttributeError, psutil.Error):
        return requested, None
    return requested, None


def _memory_snapshot():
    """Best-effort process-tree RSS; shared pages may be counted more than once."""
    mem = memory_capacity()
    root = psutil.Process(os.getpid())
    rss = 0
    counted = 0
    for process in [root, *root.children(recursive=True)]:
        try:
            rss += process.memory_info().rss
            counted += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            continue
    return (mem, rss / 2**20, counted)


@contextmanager
def training_heartbeat(log_file, operation, interval=30.0):
    """Record liveness even when GUI outputs are unavailable; never affect fit."""
    done = threading.Event()
    started = time.monotonic()

    def emit(state):
        try:
            mem, tree_rss_mib, processes = _memory_snapshot()
            free_mib = mem["effective_available"] / 2**20
            total = mem["effective_total"]
            percent = mem["effective_available"] / total if total else 0
            host_percent = mem["host_available"] / mem["host_total"] if mem["host_total"] else 0
            log_file.write_message(
                f"Training {state}: {operation}; elapsed={time.monotonic()-started:.0f}s; "
                f"system_available={mem['host_available'] / 2**20:.0f} MiB ({host_percent:.1%}); "
                f"effective_available={free_mib:.0f} MiB ({percent:.1%}); "
                f"memory_detection_partial={mem['memory_detection_partial']}; "
                f"process_tree_rss={tree_rss_mib:.0f} MiB; processes={processes}",
                level="ERROR" if state == "failed" else "INFO",
            )
        except Exception:
            # This observer must not introduce new training failures.
            pass

    def watch():
        while not done.wait(interval):
            emit("running")

    emit("started")
    thread = threading.Thread(target=watch, name="jbg-grid-heartbeat", daemon=True)
    try:
        thread.start()
        try:
            yield
        except BaseException:
            emit("failed")
            raise
        else:
            emit("finished")
    finally:
        done.set()
        if thread.is_alive():
            thread.join(timeout=1.0)
