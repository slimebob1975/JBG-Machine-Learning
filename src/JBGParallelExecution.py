"""Explicit outer-joblib execution scope for independent model fits.

This controls inherited joblib defaults and supported native pools, not a
universal limit on explicit estimator jobs or framework-owned threads.
"""
from contextlib import contextmanager

from joblib import parallel_backend
from threadpoolctl import threadpool_limits


@contextmanager
def independent_fit_scope(backend="loky"):
    """Outer callers pass their worker count explicitly; implicit jobs stay serial.

    Joblib's parallel_backend defaults to n_jobs=-1 if not specified. That
    can make estimator operations using n_jobs=None launch an additional pool,
    including during a serial outer fit or the final refit in the parent.
    Loky child native pools and supported pools in the parent are limited to
    one for independent fits. Limits are restored on exit, including failure.
    Threadpoolctl cannot guarantee thread-local OpenMP limits in other threads
    or limits on third-party frameworks; this is not a hard CPU reservation.
    """
    options = {"inner_max_num_threads": 1} if backend == "loky" else {}
    with threadpool_limits(limits=1), parallel_backend(backend, n_jobs=1, **options):
        yield


def fit_grid_with_memory_retry(search, fit_attempt, on_retry):
    """Retry explicit allocation failures only, using fresh search objects.

    A terminated worker can indicate a native crash rather than OOM. Do not
    infer memory exhaustion from its type or from exception message text.
    The callback owns the fit/backend context; it must exit before retrying.
    """
    import errno
    from sklearn.base import clone
    from JBGResourceMonitor157 import safe_grid_workers

    retries = 0
    while True:
        workers = search.n_jobs
        try:
            fit_attempt(search)
            return search, retries
        except (MemoryError, OSError) as error:
            if isinstance(error, OSError) and not (
                error.errno == errno.ENOMEM or getattr(error, "winerror", None) in (8, 14, 1455)
            ):
                raise
            if workers <= 1:
                raise
            next_workers, _ = safe_grid_workers(max(1, workers // 2))
            on_retry(workers, next_workers, type(error).__name__)
        # Outside the exception handler: do not retain the failed traceback.
        search = clone(search).set_params(n_jobs=next_workers)
        retries += 1
