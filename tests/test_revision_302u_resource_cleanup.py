"""302u: the simplified resource code and its one documentation page."""
from pathlib import Path
from types import SimpleNamespace

import JBGResourceMonitor157 as policy

ROOT = Path(__file__).resolve().parents[1]


def test_removed_benchmark_tooling_stays_out():
    for name in ('audit_resources.py', 'calibrate_resources.py', 'profile_resources.py'):
        assert not (ROOT / 'scripts' / name).exists()
    assert not list((ROOT / 'docs').glob('resource_audit_302*.md'))


def test_resource_page_names_what_exists():
    page = (ROOT / 'docs' / 'resource_management.md').read_text(encoding='utf-8')
    for name in ('resolve_parallel_workers', 'effective_cpu_count', 'memory_capacity',
                 'safe_grid_workers', 'training_heartbeat'):
        assert name in page and callable(getattr(policy, name))
    import JBGParallelExecution, JBGWorkerLifecycle
    assert 'independent_fit_scope' in page and JBGParallelExecution.independent_fit_scope
    assert 'fit_grid_with_memory_retry' in page and JBGParallelExecution.fit_grid_with_memory_retry
    assert 'OwnedWorkerTree' in page and JBGWorkerLifecycle.OwnedWorkerTree
    assert 'resource_management.md' in (ROOT / 'BACKLOG.md').read_text(encoding='utf-8')


def test_capacity_keys_used_by_the_guard_and_heartbeat():
    result = policy.memory_capacity(linux=False)
    assert set(result) == {'host_total', 'host_available', 'effective_total',
                           'effective_available', 'cgroup_limit'}


def test_heartbeat_logs_one_memory_figure(monkeypatch):
    monkeypatch.setattr(policy, 'memory_capacity', lambda: dict(
        host_total=8 * 2**30, host_available=6 * 2**30, effective_total=4 * 2**30,
        effective_available=2**30, cgroup_limit=4 * 2**30))
    messages = []
    log = SimpleNamespace(write_message=lambda message, level: messages.append(message))
    with policy.training_heartbeat(log, 'probe', interval=60):
        pass
    assert len(messages) == 2
    assert 'available_memory=1024 MiB (25.0%)' in messages[0]
    assert 'system_available' not in messages[0] and 'partial' not in messages[0]
