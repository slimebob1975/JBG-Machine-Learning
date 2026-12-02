"""Local worker ownership and cleanup, without loading the ML stack."""
import subprocess
import sys
import time
from datetime import timedelta
from unittest.mock import Mock

import psutil
import pytest

from JBGApplicationContracts import DataSourceKind, RunStatus
from JBGRunDispatcher import RunDispatcher
from JBGRunJobStore import RunJobStore
from JBGWorkerLifecycle import OwnedWorkerTree, matching_workers, _alive


def wait_until(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.05)
    assert predicate(), 'condition did not become true'


@pytest.fixture
def store(tmp_path):
    jobs = RunJobStore.sqlite(tmp_path / 'jobs.sqlite')
    jobs.create_tables()
    yield jobs
    jobs.close()


# A lightweight substitute for an ML worker: it launches a sleeping child
# and grandchild. The root can be exited independently via the trigger file.
ROOT = '''
import pathlib, subprocess, sys, time
root = pathlib.Path(sys.argv[1])
child = subprocess.Popen([sys.executable, '-c', sys.argv[2], str(root)])
(root / 'child.pid').write_text(str(child.pid))
while not (root / 'exit').exists():
    time.sleep(.05)
'''
CHILD = '''
import pathlib, subprocess, sys, time
root = pathlib.Path(sys.argv[1])
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])
(root / 'grandchild.pid').write_text(str(child.pid))
time.sleep(120)
'''


@pytest.fixture
def local_worker(store, tmp_path):
    launches = []
    def launch(command, **options):
        process = subprocess.Popen([sys.executable, '-c', ROOT, str(tmp_path), CHILD], **options)
        launches.append((command, process))
        return process
    dispatcher = RunDispatcher(store, store_url=f'sqlite:///{tmp_path / "jobs.sqlite"}',
        log_dir=tmp_path / 'logs', launcher=launch, heartbeat_seconds=1,
        stale_after=timedelta(minutes=5))
    run = store.create('owner', DataSourceKind.CSV, {'spec_version': 1})
    dispatcher.poll_once()
    command, process = launches[0]
    worker_id = command[command.index('--worker-id') + 1]
    assert store.claim(run, worker_id)
    tree = OwnedWorkerTree.from_pid(process.pid)
    try:
        def ready():
            return all((tmp_path / name).exists() and (tmp_path / name).read_text().isdigit()
                       for name in ('child.pid', 'grandchild.pid'))
        wait_until(ready)
        tree.observe()
        children = [psutil.Process(int((tmp_path / name).read_text()))
                    for name in ('child.pid', 'grandchild.pid')]
        dispatcher.poll_once()  # observe descendants while their root is alive
        assert all(_alive(child) for child in children)
        yield dispatcher, run, worker_id, process, children
    finally:
        tree.cleanup(include_root=True)
        process.wait(timeout=10)
        dispatcher.stop()


def test_abrupt_worker_exit_cleans_observed_orphans(local_worker, store):
    dispatcher, run, _, process, children = local_worker
    other = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])
    try:
        process.kill()
        process.wait(timeout=10)
        dispatcher.poll_once()
        assert store.get(run).status is RunStatus.INTERRUPTED
        assert dispatcher.active_runs() == ()
        assert all(not _alive(child) for child in children)
        assert other.poll() is None
    finally:
        other.kill()
        other.wait(timeout=10)


@pytest.mark.parametrize('status', [RunStatus.SUCCEEDED, RunStatus.CANCELLED, RunStatus.FAILED])
def test_finished_job_cleans_observed_helpers_without_changing_result(local_worker, store, tmp_path, status):
    dispatcher, run, worker_id, process, children = local_worker
    assert store.finish(run, worker_id, status)
    (tmp_path / 'exit').touch()
    assert process.wait(timeout=10) == 0
    dispatcher.poll_once()
    assert store.get(run).status is status
    assert dispatcher.active_runs() == ()
    assert all(not _alive(child) for child in children)


def test_stop_now_ends_owned_tree(local_worker, store):
    dispatcher, run, _, process, children = local_worker
    assert dispatcher.stop_run(run)
    assert process.wait(timeout=10) != 0
    assert store.get(run).status is RunStatus.CANCELLED
    assert dispatcher.active_runs() == ()
    assert all(not _alive(child) for child in children)


def test_stopping_dispatcher_preserves_running_worker(local_worker, store):
    dispatcher, run, _, process, children = local_worker
    dispatcher.stop()
    assert process.poll() is None
    assert all(_alive(child) for child in children)
    assert store.get(run).status is RunStatus.RUNNING
    assert dispatcher.active_runs() == ()


def test_reused_identity_is_not_killed():
    old = Mock()
    old.is_running.return_value = False
    tree = OwnedWorkerTree(None)
    tree._children.add(old)
    assert tree.cleanup() == 0
    old.kill.assert_not_called()


def test_unresolved_cleanup_retains_slot(local_worker, store, monkeypatch):
    dispatcher, run, _, process, _ = local_worker
    process.kill()
    process.wait(timeout=10)
    tree = dispatcher._worker_trees[run.key]
    original = tree.cleanup
    monkeypatch.setattr(tree, 'cleanup', lambda **kw: 1)
    waiting = store.create('owner', DataSourceKind.CSV, {'spec_version': 1})
    assert dispatcher.poll_once() == ()
    assert dispatcher.active_runs() == (run,)
    assert store.get(waiting).status is RunStatus.PENDING
    # Do not let the next poll launch another worker using this test's files.
    store.request_cancel(waiting)
    monkeypatch.setattr(tree, 'cleanup', original)
    dispatcher.poll_once()
    assert dispatcher.active_runs() == ()
    assert store.get(run).status is RunStatus.INTERRUPTED


def test_local_discovery_requires_exact_module_run_and_worker(monkeypatch):
    def process(args, alive=True):
        proc = Mock()
        proc.cmdline.return_value = args
        proc.is_running.return_value = alive
        proc.status.return_value = psutil.STATUS_RUNNING
        return proc
    base = ['python', '-m', 'JBGRunWorker', '--run', 'run-1', '--worker-id', 'worker-1']
    owned = process(base)
    others = [process(base[:-1] + ['worker-2']), process(base[:4] + ['run-2'] + base[5:]),
              process(['python', '-c', 'irrelevant'] + base[2:]),
              process(base + ['--worker-id', 'worker-1']), process(base, alive=False)]
    monkeypatch.setattr(psutil, 'process_iter', lambda: iter([owned, *others]))
    assert matching_workers('run-1', 'worker-1') == [owned]
    assert matching_workers('run-1', None) == []


def test_stop_after_restart_only_targets_claimed_worker(store, tmp_path):
    run = store.create('owner', DataSourceKind.CSV, {'spec_version': 1})
    assert store.claim(run, 'owner-worker')
    (tmp_path / 'JBGRunWorker.py').write_text('import time; time.sleep(120)\n', encoding='utf-8')
    def launch(worker):
        return subprocess.Popen([sys.executable, '-m', 'JBGRunWorker', '--run', run.key,
                                 '--worker-id', worker], cwd=tmp_path)
    owned, other = launch('owner-worker'), launch('different-worker')
    dispatcher = RunDispatcher(store, store_url=f'sqlite:///{tmp_path / "jobs.sqlite"}',
        log_dir=tmp_path / 'logs', heartbeat_seconds=1, stale_after=timedelta(minutes=5))
    try:
        wait_until(lambda: any(p.pid == owned.pid for p in matching_workers(run.key, 'owner-worker')))
        assert dispatcher.stop_run(run)
        assert owned.wait(timeout=10) != 0
        assert other.poll() is None
        assert store.get(run).status is RunStatus.CANCELLED
    finally:
        for process in (owned, other):
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
        dispatcher.stop()


def test_incomplete_restart_stop_retains_identities_and_capacity(store, tmp_path, monkeypatch):
    import JBGRunDispatcher as module
    run = store.create('owner', DataSourceKind.CSV, {'spec_version': 1})
    assert store.claim(run, 'previous-worker')
    root = Mock()
    discovery = Mock(return_value=[root])
    monkeypatch.setattr(module, 'matching_workers', discovery)
    tree = Mock()
    tree.cleanup.side_effect = [1, 1, 0]
    monkeypatch.setattr(module, 'OwnedWorkerTree', Mock(return_value=tree))
    dispatcher = RunDispatcher(store, store_url=f'sqlite:///{tmp_path / "jobs.sqlite"}',
        log_dir=tmp_path / 'logs', heartbeat_seconds=1, stale_after=timedelta(minutes=5))
    try:
        assert not dispatcher.stop_run(run)
        assert store.get(run).status is RunStatus.RUNNING
        assert dispatcher.active_runs() == (run,)
        dispatcher.poll_once()
        assert dispatcher.active_runs() == (run,)
        dispatcher.poll_once()
        assert dispatcher.active_runs() == ()
        assert store.get(run).status is RunStatus.CANCELLED
        discovery.assert_called_once_with(run.key, 'previous-worker')
    finally:
        dispatcher.stop()
