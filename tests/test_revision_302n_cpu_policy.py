"""CPU policy tests independent of the ML stack."""
import pytest
import JBGResourceMonitor157 as policy


def test_effective_capacity_is_joblibs_count(monkeypatch):
    # 302u: joblib already honours affinity, cgroup quotas and LOKY_MAX_CPU_COUNT.
    monkeypatch.setattr(policy, 'cpu_count', lambda: 3)
    assert policy.effective_cpu_count() == 3
    def broken():
        raise OSError('unavailable')
    monkeypatch.setattr(policy, 'cpu_count', broken)
    assert policy.effective_cpu_count() >= 1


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
