"""Best-effort, file-only resource monitoring for JBG parallel searches.

Never mutate ipywidgets from this thread; never abort fitting from monitor.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import threading
import time

import psutil
from joblib import cpu_count


def effective_cpu_count():
    """CPUs this process may use: joblib's count honours affinity (also on
    Windows through psutil), Linux cgroup CPU quotas and LOKY_MAX_CPU_COUNT.
    A worker ceiling, not a reservation (302u: was a three-source dict)."""
    try:
        return max(1, int(cpu_count()))
    except (OSError, RuntimeError, TypeError, ValueError):
        return max(1, os.cpu_count() or 1)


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


# 302u: the process's own memory cgroup under the standard mount point, as
# Docker and Azure App Service expose it. Version 2 first, then version 1.
# Windows and hosts without a limit use the host figures.
_CGROUP_ROOT = Path("/sys/fs/cgroup")


def _cgroup_directories(root, proc):
    """The member directory from /proc/self/cgroup first, then the mount root."""
    v2, v1 = [], []
    try:
        for line in (Path(proc) / "cgroup").read_text().splitlines():
            _, controllers, member = line.split(":", 2)
            if not controllers:
                v2.append(root / member.lstrip("/"))
            elif "memory" in controllers.split(","):
                v1.append(root / "memory" / member.lstrip("/"))
    except (OSError, ValueError):
        pass
    return ([(d, "memory.max", "memory.current") for d in (*v2, root)]
            + [(d, "memory.limit_in_bytes", "memory.usage_in_bytes") for d in (*v1, root / "memory")])


def _cgroup_memory(root=_CGROUP_ROOT, proc="/proc/self"):
    """Return (limit, usage) in bytes for a finite cgroup limit, else None."""
    for directory, limit_name, usage_name in _cgroup_directories(Path(root), proc):
        try:
            raw = (directory / limit_name).read_text().strip()
        except OSError:
            continue
        try:
            limit = int(raw)
        except ValueError:
            continue                         # "max": no limit at this level
        if limit <= 0 or limit >= 2**60:     # version 1 writes a huge number for no limit
            continue
        try:
            usage = max(0, int((directory / usage_name).read_text().strip()))
        except (OSError, ValueError):
            usage = limit                    # a known limit with unknown use: assume it is full
        return limit, usage
    return None


def memory_capacity(*, cgroup_root=_CGROUP_ROOT, proc="/proc/self", linux=None):
    """Host memory and the memory this process may use, in bytes.

    Inside a Linux container the cgroup limit caps both figures. Usage counts
    page cache too, so the available figure errs on the low side.
    """
    host = psutil.virtual_memory()
    total, available = int(host.total), int(host.available)
    effective_total, effective_available, limit = total, available, None
    if linux is None:
        linux = sys.platform.startswith("linux")
    if linux:
        found = _cgroup_memory(cgroup_root, proc)
        if found is not None:
            limit, usage = found
            effective_total = min(total, limit)
            effective_available = max(0, min(available, limit - usage))
    return dict(host_total=total, host_available=available,
                effective_total=effective_total, effective_available=effective_available,
                cgroup_limit=limit)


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


def memory_sized_workers(requested, per_worker_bytes, *, available=None, headroom=0.8,
                         operation="GridSearchCV"):
    """303m: no more workers than free memory holds, at what one cross-validation
    worker of the chosen pipeline used. The 15 % guard above looks only at free
    memory, so a run with 11 GB per worker started 26 workers, ran out and
    restarted with 13 (2026-12-04). Without a measurement, or on a metrics
    failure, the request stands."""
    requested = max(1, int(requested))
    try:
        per_worker = int(per_worker_bytes or 0)
        if requested <= 1 or per_worker <= 0:
            return requested, None
        if available is None:
            available = memory_capacity()["effective_available"]
        if available < 0:
            return requested, None
        fits = max(1, int(available * headroom // per_worker))
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError, KeyError, psutil.Error):
        return requested, None
    if fits >= requested:
        return requested, None
    return fits, (f"{operation} memory sizing: one cross-validation worker of the chosen "
                  f"pipeline used up to {per_worker / 2**20:.0f} MiB and effective free RAM is "
                  f"{available / 2**20:.0f} MiB; reducing workers {requested} -> {fits} "
                  "before search starts")


@contextmanager
def worker_memory_peak(interval=5.0):
    """303m: the largest memory of one child process (as the run's chart counts
    it) while the block runs, in ``peak["bytes"]``; None if no child was seen,
    as in a serial cross-validation. Sampled every ``interval`` seconds, so a
    block shorter than that measures nothing. Never affects the block."""
    from JBGRunResources import process_memory
    peak = {"bytes": None}
    done = threading.Event()

    def watch():
        try:
            root = psutil.Process(os.getpid())
        except psutil.Error:
            return
        while not done.wait(interval):
            try:
                children = root.children(recursive=True)
            except psutil.Error:
                continue
            for child in children:
                try:
                    value = process_memory(child)
                except (psutil.Error, OSError):
                    continue
                if peak["bytes"] is None or value > peak["bytes"]:
                    peak["bytes"] = value

    thread = threading.Thread(target=watch, name="jbg-cv-worker-memory", daemon=True)
    thread.start()
    try:
        yield peak
    finally:
        done.set()
        thread.join(timeout=max(1.0, interval))


def _memory_snapshot():
    """Best-effort process-tree memory (303e: private or proportional, as the run's chart)."""
    from JBGRunResources import process_memory
    mem = memory_capacity()
    root = psutil.Process(os.getpid())
    rss = 0
    counted = 0
    for process in [root, *root.children(recursive=True)]:
        try:
            rss += process_memory(process)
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
            log_file.write_message(
                f"Training {state}: {operation}; elapsed={time.monotonic()-started:.0f}s; "
                f"available_memory={free_mib:.0f} MiB ({percent:.1%}); "
                f"process_tree_memory={tree_rss_mib:.0f} MiB; processes={processes}",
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
