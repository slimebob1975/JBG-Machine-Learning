"""Synthetic cgroup mount fixtures, no privileged OS changes required."""
from types import SimpleNamespace
import pytest
import JBGResourceMonitor157 as policy

GIB = 2**30


@pytest.fixture
def host(monkeypatch):
    monkeypatch.setattr(policy.psutil, 'virtual_memory',
                        lambda: SimpleNamespace(total=32*GIB, available=24*GIB))


def fixture_mount(tmp_path, *, v2=True, root='/', member='/team/job'):
    proc = tmp_path / 'proc'
    proc.mkdir()
    mount = tmp_path / 'memory mount'
    mount.mkdir()
    escaped = str(mount).replace(' ', r'\040')
    (proc / 'cgroup').write_text(f'0::{member}\n' if v2 else f'5:memory:{member}\n')
    fs = 'cgroup2 cgroup rw' if v2 else 'cgroup cgroup rw,memory'
    (proc / 'mountinfo').write_text(f'1 2 0:3 {root} {escaped} rw - {fs}\n')
    return proc, mount


def pair(path, limit, usage, *, v2=True):
    path.mkdir(parents=True, exist_ok=True)
    names = ('memory.max', 'memory.current') if v2 else ('memory.limit_in_bytes', 'memory.usage_in_bytes')
    (path / names[0]).write_text(str(limit))
    if usage is not None:
        (path / names[1]).write_text(str(usage))


def test_host_only(host):
    result = policy.memory_capacity(linux=False)
    assert result['effective_total'] == 32*GIB
    assert result['effective_available'] == 24*GIB
    assert result['cgroup_limit'] is None


def test_v2_ancestor_headroom_and_limit_are_independent(tmp_path, host):
    proc, mount = fixture_mount(tmp_path)
    pair(mount, 'max', 0)
    pair(mount / 'team', 8*GIB, 8*GIB - GIB//2)
    pair(mount / 'team/job', 4*GIB, GIB)
    result = policy.memory_capacity(proc=proc, linux=True)
    assert result['effective_total'] == 4*GIB
    assert result['effective_available'] == GIB//2
    assert result['memory_sources'] == ['cgroup2']
    assert not result['memory_detection_partial']
    assert policy.safe_grid_workers(4, available=result['effective_available'], total=result['effective_total'])[0] == 1


def test_v1_subtree_mount_and_unlimited_sentinel(tmp_path, host):
    proc, mount = fixture_mount(tmp_path, v2=False, root='/team', member='/team/job')
    pair(mount, 2**63-4096, 0, v2=False)
    pair(mount / 'job', 6*GIB, GIB, v2=False)
    result = policy.memory_capacity(proc=proc, linux=True)
    assert result['effective_total'] == 6*GIB
    assert result['effective_available'] == 5*GIB
    assert result['memory_sources'] == ['cgroup']


@pytest.mark.parametrize('usage', [None, 'invalid', -1, 5*GIB])
def test_missing_or_exhausted_usage_is_conservative(tmp_path, host, usage):
    proc, mount = fixture_mount(tmp_path, root='/team', member='/')
    pair(mount, 4*GIB, usage)
    result = policy.memory_capacity(proc=proc, linux=True)
    assert result['effective_available'] == 0
    assert result['memory_detection_partial'] == (usage != 5*GIB)


def test_unlimited_cgroup_and_unreadable_proc(tmp_path, host):
    proc, mount = fixture_mount(tmp_path, member='/')
    pair(mount, 'max', 0)
    result = policy.memory_capacity(proc=proc, linux=True)
    assert result['effective_available'] == 24*GIB
    assert not result['memory_detection_partial']
    result = policy.memory_capacity(proc=tmp_path / 'missing', linux=True)
    assert result['effective_available'] == 24*GIB
    assert result['memory_detection_partial']


def test_guard_uses_effective_not_host_memory(monkeypatch):
    monkeypatch.setattr(policy, 'memory_capacity', lambda: dict(
        effective_available=GIB//2, effective_total=4*GIB))
    assert policy.safe_grid_workers(4)[0] == 1
    assert policy.safe_grid_workers(1) == (1, None)
    assert policy.safe_grid_workers(4, available=8*GIB, total=16*GIB) == (4, None)


def test_scope_rechecks_memory_without_rewriting_options(monkeypatch):
    import numpy as np
    import pandas as pd
    from unittest.mock import Mock
    import JBGFeatureSearch as fs
    X = pd.DataFrame(np.arange(32).reshape(16, 2), columns=['a', 'b'])
    y = pd.Series(['yes', 'no'] * 8)
    options = fs.SearchOptions(inner_folds=2, outer_folds=2, parallel_workers=4)
    events = []
    search = fs.Search(X, y, 'yes', options, {}, 'development', lambda _: None,
                       on_event=events.append)
    monkeypatch.setattr(fs, 'resolve_parallel_workers', lambda requested: requested)
    monkeypatch.setattr(policy, 'memory_capacity', lambda: dict(
        effective_available=GIB//2, effective_total=4*GIB))
    search.study_pool = Mock()
    search.study_pool.acquire.return_value = None
    monkeypatch.setattr(search, '_run_impl', lambda: 'done')
    assert search.run() == 'done'
    search.study_pool.acquire.assert_called_once_with(1)
    assert search.options.parallel_workers == 4
    assert events[0]['event'] == 'memory_guard'
