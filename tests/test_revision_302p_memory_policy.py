"""Synthetic cgroup mount fixtures, no privileged OS changes required."""
from types import SimpleNamespace
import pytest
import JBGResourceMonitor157 as policy

GIB = 2**30


@pytest.fixture
def host(monkeypatch):
    monkeypatch.setattr(policy.psutil, 'virtual_memory',
                        lambda: SimpleNamespace(total=32*GIB, available=24*GIB))


def cgroup(tmp_path, *, v2=True, member='/', limit=None, usage=None, at=None):
    """A fake /sys/fs/cgroup and /proc/self/cgroup; limit/usage written at `at`."""
    root, proc = tmp_path / 'cgroup', tmp_path / 'proc'
    proc.mkdir(exist_ok=True)
    (proc / 'cgroup').write_text(f'0::{member}\n' if v2 else f'4:memory:{member}\n')
    names = ('memory.max', 'memory.current') if v2 else ('memory.limit_in_bytes', 'memory.usage_in_bytes')
    directory = root if v2 else root / 'memory'
    directory = directory / (at if at is not None else member).lstrip('/')
    directory.mkdir(parents=True, exist_ok=True)
    if limit is not None:
        (directory / names[0]).write_text(str(limit))
    if usage is not None:
        (directory / names[1]).write_text(str(usage))
    return dict(cgroup_root=root, proc=proc, linux=True)


def test_host_only(host):
    result = policy.memory_capacity(linux=False)
    assert result['effective_total'] == 32*GIB
    assert result['effective_available'] == 24*GIB
    assert result['cgroup_limit'] is None


def test_v2_container_root_limit(tmp_path, host):
    result = policy.memory_capacity(**cgroup(tmp_path, limit=4*GIB, usage=GIB))
    assert result['effective_total'] == 4*GIB
    assert result['effective_available'] == 3*GIB
    assert result['cgroup_limit'] == 4*GIB


def test_v1_member_directory_and_unlimited_sentinel(tmp_path, host):
    # The member's own directory is read first; the mount root says unlimited.
    cgroup(tmp_path, v2=False, member='/team/job', at='/', limit=2**63-4096, usage=0)
    result = policy.memory_capacity(**cgroup(tmp_path, v2=False, member='/team/job',
                                             limit=6*GIB, usage=GIB))
    assert result['effective_total'] == 6*GIB
    assert result['effective_available'] == 5*GIB


@pytest.mark.parametrize('usage', [None, 'invalid', 5*GIB])
def test_missing_or_exhausted_usage_is_conservative(tmp_path, host, usage):
    result = policy.memory_capacity(**cgroup(tmp_path, limit=4*GIB, usage=usage))
    assert result['effective_available'] == 0


def test_unlimited_cgroup_and_missing_files(tmp_path, host):
    result = policy.memory_capacity(**cgroup(tmp_path, limit='max', usage=0))
    assert result['effective_available'] == 24*GIB
    assert result['cgroup_limit'] is None
    result = policy.memory_capacity(cgroup_root=tmp_path / 'missing', proc=tmp_path / 'none', linux=True)
    assert result['effective_available'] == 24*GIB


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
