"""Exercise fit retries without importing the full JBG estimator stack."""
import errno
from concurrent.futures import CancelledError
from unittest.mock import Mock

import pytest
from joblib.externals.loky.process_executor import TerminatedWorkerError
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

import JBGResourceMonitor157 as policy
from JBGParallelExecution import fit_grid_with_memory_retry, independent_fit_scope


@pytest.fixture(autouse=True)
def ample_memory(monkeypatch):
    monkeypatch.setattr(policy, 'memory_capacity', lambda: dict(
        effective_available=8 * 2**30, effective_total=16 * 2**30))


def make_search(workers=8):
    return GridSearchCV(LogisticRegression(random_state=7), {'C': [.1, 1]},
                        cv=StratifiedKFold(2, shuffle=True, random_state=1),
                        n_jobs=workers, error_score='raise', scoring='balanced_accuracy')


@pytest.mark.parametrize('failure', [MemoryError('allocation'), OSError(errno.ENOMEM, 'allocation')])
def test_fresh_search_and_real_success(failure):
    search = make_search()
    attempts = []
    X, y = make_classification(n_samples=80, random_state=9)
    def fit_attempt(candidate):
        attempts.append(candidate)
        assert not hasattr(candidate, 'failed_state_')
        assert candidate.param_grid == search.param_grid
        assert candidate.estimator.get_params() == search.estimator.get_params()
        assert candidate.cv.random_state == search.cv.random_state
        if candidate.n_jobs > 1:
            candidate.failed_state_ = True
            raise failure
        with independent_fit_scope():
            candidate.fit(X, y)
    log = Mock()
    fitted, retries = fit_grid_with_memory_retry(search, fit_attempt, log)
    reference = make_search(1).fit(X, y)
    assert [a.n_jobs for a in attempts] == [8, 4, 2, 1]
    assert len({id(a) for a in attempts}) == 4
    assert fitted.best_params_ == reference.best_params_
    assert fitted.best_score_ == reference.best_score_
    assert retries == log.call_count == 3


@pytest.mark.parametrize('error', [ValueError('bad parameters'), TypeError('bad input'),
    RuntimeError('out of memory'), OSError(errno.EACCES, 'permission'),
    CancelledError(), TerminatedWorkerError('unknown termination'), KeyboardInterrupt()])
def test_unclassified_failures_are_not_retried(error):
    fit = Mock(side_effect=error)
    report = Mock()
    with pytest.raises(type(error)) as raised:
        fit_grid_with_memory_retry(make_search(), fit, report)
    assert raised.value is error
    fit.assert_called_once()
    report.assert_not_called()


def test_serial_memory_failure_is_propagated():
    failure = MemoryError('still insufficient memory')
    fit = Mock(side_effect=failure)
    with pytest.raises(MemoryError) as raised:
        fit_grid_with_memory_retry(make_search(1), fit, Mock())
    assert raised.value is failure
    fit.assert_called_once()


def test_pressure_can_reduce_retry_directly_to_serial(monkeypatch):
    monkeypatch.setattr(policy, 'memory_capacity', lambda: dict(
        effective_available=2**28, effective_total=4 * 2**30))
    fit = Mock(side_effect=[MemoryError(), None])
    fitted, retries = fit_grid_with_memory_retry(make_search(), fit, Mock())
    assert fitted.n_jobs == 1 and retries == 1
    assert [c.args[0].n_jobs for c in fit.call_args_list] == [8, 1]


def test_fallback_memory_guard_preserves_task_order(monkeypatch):
    from JBGDarkNumberExecution import run_isolated_tasks, resolve_fallback_workers
    monkeypatch.setattr(policy, 'memory_capacity', lambda: dict(
        effective_available=2**28, effective_total=4 * 2**30))
    workers, _ = resolve_fallback_workers(LogisticRegression(), 4, 6)
    assert workers == 1
    changes, progress = [], []
    result, workers = run_isolated_tasks([(abs, (-i,), {}) for i in range(6)], 4,
        workers_changed=changes.append, progress=lambda a,b: progress.append((a,b)))
    assert result == list(range(6)) and workers == 1 and changes == [1]
    assert progress[-1] == (6, 6)


def test_production_grid_retry_integration(monkeypatch, tmp_path):
    # Full application integration, requiring the ordinary ML environment.
    from test_grid_search_timing import make_handler
    from JBGTrainingTiming import CVTiming, GridSearchTimingHistory
    import JBGHandler as module
    import pandas as pd
    handler = make_handler(4)
    handler.handler.config.script_path = tmp_path
    handler.handler.logger.reports_final_fit = True
    handler._selected_cv_timing = CVTiming(2, 1, 1, .1, 2.2)
    monkeypatch.setattr(module, 'effective_cpu_count', lambda: 4)
    monkeypatch.setattr(module, 'grid_search_timing_key', lambda *args, **kwargs: "test-key")
    original_fit = module.GridSearchCV.fit
    attempts = []
    def failing_fit(self, *args, **kwargs):
        attempts.append(self)
        if self.n_jobs > 1:
            raise MemoryError('injected allocation failure')
        return original_fit(self, *args, **kwargs)
    monkeypatch.setattr(module.GridSearchCV, 'fit', failing_fit)
    record = Mock()
    monkeypatch.setattr(GridSearchTimingHistory, 'record', record)
    X, y = make_classification(n_samples=60, random_state=4)
    fitted, results = handler.model_parameter_grid_search(
        LogisticRegression(random_state=7), {'C': [.1, 1]}, 2, pd.DataFrame(X), pd.Series(y))
    assert [s.n_jobs for s in attempts] == [4, 2, 1]
    assert len({id(s) for s in attempts}) == 3
    assert len(results) == 2 and hasattr(fitted, 'classes_')
    assert handler._last_execution_n_jobs == 1
    assert handler.handler.logger.begin_final_fit.call_count == 3
    assert handler.handler.logger.begin_final_fit.call_args.args == (None,)
    # 303m: the panel says the search restarted with fewer workers.
    assert handler.handler.logger.begin_final_fit.call_args.kwargs == {
        "search": True, "restarted": True}
    record.assert_not_called()
    monkeypatch.setattr(module.GridSearchCV, 'fit', original_fit)
    handler.handler.STANDARD_DESIRED_N_JOBS = 1
    handler.model_parameter_grid_search(
        LogisticRegression(random_state=7), {'C': [.1, 1]}, 2, pd.DataFrame(X), pd.Series(y))
    record.assert_called_once()


def test_last_error_propagates_after_bounded_retries():
    final = MemoryError('serial allocation failed')
    fit = Mock(side_effect=[MemoryError(), MemoryError(), final])
    with pytest.raises(MemoryError) as raised:
        fit_grid_with_memory_retry(make_search(4), fit, Mock())
    assert raised.value is final
    assert [c.args[0].n_jobs for c in fit.call_args_list] == [4, 2, 1]


def test_windows_commit_limit_error_can_retry():
    error = OSError('synthetic Windows commit limit failure')
    error.winerror = 1455
    fit = Mock(side_effect=[error, None])
    fitted, retries = fit_grid_with_memory_retry(make_search(2), fit, Mock())
    assert fitted.n_jobs == 1 and retries == 1
