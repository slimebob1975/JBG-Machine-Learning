"""CPU policy tests independent of the ML stack."""
from types import SimpleNamespace
import pytest
import JBGResourceMonitor157 as policy


@pytest.mark.parametrize('logical,affinity,quota,expected', [
    (24, 24, 4, 4), (24, 3, 8, 3), (2, 8, 8, 2),
    (24, None, 2, 2), (24, None, None, 24), (1, 1, 1, 1),
])
def test_effective_capacity(monkeypatch, logical, affinity, quota, expected):
    host = logical
    monkeypatch.setattr(policy.psutil, 'cpu_count', lambda logical=True: host)
    def get_affinity():
        if affinity is None:
            raise NotImplementedError
        return list(range(affinity))
    monkeypatch.setattr(policy.psutil, 'Process', lambda: SimpleNamespace(cpu_affinity=get_affinity))
    def get_quota():
        if quota is None:
            raise OSError('unavailable')
        return quota
    monkeypatch.setattr(policy, 'cpu_count', get_quota)
    assert policy.cpu_capacity()['effective_cpus'] == expected


@pytest.mark.parametrize('requested,cap,expected', [
    (-1, '-1', 4), (None, '0', 4), (9, '2', 2), (2, '9', 2),
    (0, '-1', 1), (-1, 'invalid', 4), (-2, '3', 3),
])
def test_worker_policy(monkeypatch, requested, cap, expected):
    monkeypatch.setattr(policy, 'effective_cpu_count', lambda: 4)
    monkeypatch.setenv('DEFAULT_N_JOBS_DESIRED', cap)
    assert policy.resolve_parallel_workers(requested) == expected


def test_real_joblib_environment_ceiling(monkeypatch):
    monkeypatch.setenv('LOKY_MAX_CPU_COUNT', '2')
    monkeypatch.setenv('DEFAULT_N_JOBS_DESIRED', '1')
    assert 1 <= policy.effective_cpu_count() <= 2
    assert policy.resolve_parallel_workers(8) == 1
