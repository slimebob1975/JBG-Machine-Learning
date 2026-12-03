"""Study-local feature candidate pool ownership and cleanup."""
from concurrent.futures import Future
from unittest.mock import Mock
import numpy as np
import pandas as pd
import pytest
import JBGFeatureSearch as fs


@pytest.fixture(autouse=True)
def ample_memory(monkeypatch):
    """303h: these tests are about worker counts, not the memory guard. Pin
    free memory so that a busy machine (for example a training run beside the
    gate) does not bring the guard down to one worker."""
    import JBGResourceMonitor157
    monkeypatch.setattr(JBGResourceMonitor157, "memory_capacity", lambda **kw: dict(
        host_total=64 * 2**30, host_available=48 * 2**30, effective_total=64 * 2**30,
        effective_available=48 * 2**30, cgroup_limit=None))


def test_pool_reuses_and_replaces_on_capacity_change(monkeypatch):
    factory = Mock(side_effect=[Mock(), Mock()])
    monkeypatch.setattr(fs, 'ProcessPoolExecutor', factory)
    with fs._StudyCandidatePool() as pool:
        first = pool.acquire(2)
        assert pool.acquire(2) is first
        second = pool.acquire(3)
        assert second is not first
        first.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
        assert pool.acquire(1) is None
        second.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
    assert factory.call_count == 2


@pytest.mark.parametrize('error', [RuntimeError, fs.InvestigationPaused, KeyboardInterrupt])
def test_pool_closes_on_exception(monkeypatch, error):
    executor = Mock()
    monkeypatch.setattr(fs, 'ProcessPoolExecutor', Mock(return_value=executor))
    with pytest.raises(error):
        with fs._StudyCandidatePool() as pool:
            pool.acquire(2)
            raise error('interrupted')
    executor.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
    assert pool.executor is None


def test_study_reuses_one_pool_and_preserves_results(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(60, 4)), columns=list('abcd'))
    y = pd.Series(np.where(X.a > 0, 'yes', 'no'))
    options = dict(trials=3, sizes=(2, 3), inner_folds=2, outer_folds=2,
                   max_evaluations=4, top_sets=1, refine_rounds=0)
    serial = fs.run_experiment(X, y, 'yes', tmp_path / 'serial',
                               fs.SearchOptions(**options), progress=None)
    class InlineExecutor:
        def __init__(self):
            self.scopes = []
            self.shutdown = Mock()
        def submit(self, fn, *args):
            self.scopes.append(tuple(args[0].index))
            future = Future()
            future.set_result(fn(*args))
            return future
    executor = InlineExecutor()
    factory = Mock(return_value=executor)
    monkeypatch.setattr(fs, 'ProcessPoolExecutor', factory)
    monkeypatch.setattr(fs, 'resolve_parallel_workers', lambda requested: requested)
    parallel = fs.run_experiment(X, y, 'yes', tmp_path / 'parallel',
                                 fs.SearchOptions(**options, parallel_workers=2), progress=None)
    factory.assert_called_once()
    executor.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
    assert len(set(executor.scopes)) == 3
    for key in ('recommendation', 'nested_validation', 'evaluated_subsets', 'attempted_fits'):
        assert serial[key] == parallel[key]
