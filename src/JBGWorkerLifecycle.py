"""Best-effort cleanup of descendants observed by one local run dispatcher.

Keep psutil process identities (PID plus creation time), not bare PIDs. A
worker may disappear before its children, which makes a fresh tree walk from
its PID insufficient. This is observation, not OS-level process containment.
"""
from __future__ import annotations

import time

import psutil


def _alive(process) -> bool:
    try:
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
    except psutil.Error:
        # Do not silently drop a process whose status cannot be established.
        return True


class OwnedWorkerTree:
    def __init__(self, root):
        self.root = root
        self._children = set()

    @classmethod
    def from_pid(cls, pid):
        if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
            return cls(None)
        try:
            root = psutil.Process(pid)
            root.create_time()
        except psutil.Error:
            root = None
        return cls(root)

    def observe(self):
        """Retain live observed descendants, even after their parent exits."""
        self._children = {child for child in self._children if _alive(child)}
        roots = list(self._children)
        if self.root is not None and _alive(self.root):
            roots.insert(0, self.root)
        covered = set()
        for root in roots:
            if root in covered:
                continue
            try:
                children = root.children(recursive=True)
                # Reject a snapshot if the root's PID was reused mid-walk.
                if root.is_running():
                    for child in children:
                        try:
                            child.create_time()
                        except psutil.Error:
                            continue
                        self._children.add(child)
                        covered.add(child)
            except psutil.Error:
                continue
        self._children.discard(self.root)

    def cleanup(self, *, include_root=False, timeout=5.0):
        """Kill known live identities, returning the number still unresolved.

        Capture the family before killing its root. Stop the root first to
        reduce new work being launched during cleanup. Never use waitpid on
        a Popen-owned process: the dispatcher must retain its real exit code.
        """
        self.observe()
        targets = set(self._children)
        if include_root and self.root is not None:
            targets.add(self.root)
        if include_root and self.root in targets:
            self._kill(self.root)
        for child in targets - {self.root}:
            self._kill(child)
        deadline = time.monotonic() + timeout
        survivors = {process for process in targets if _alive(process)}
        while survivors and time.monotonic() < deadline:
            time.sleep(min(.05, max(0, deadline - time.monotonic())))
            survivors = {process for process in survivors if _alive(process)}
        self._children.intersection_update(survivors)
        return len(survivors)

    @staticmethod
    def _kill(process):
        try:
            if _alive(process):
                # psutil.kill checks PID reuse before signalling.
                process.kill()
        except psutil.Error:
            pass


def matching_workers(run_key, worker_id):
    """Find only a local module invocation for this exact claimed worker.

    No process command lines, environment values or arguments are logged.
    Discovery is deliberately not a cross-host ownership mechanism.
    """
    if not worker_id:
        return []
    found = []
    for process in psutil.process_iter():
        try:
            line = process.cmdline()
            if line[1:3] != ['-m', 'JBGRunWorker']:
                continue
            if line.count('--run') != 1 or line.count('--worker-id') != 1:
                continue
            if line[line.index('--run') + 1] != run_key:
                continue
            if line[line.index('--worker-id') + 1] != worker_id:
                continue
            if process.is_running() and _alive(process):
                found.append(process)
        except (psutil.Error, IndexError):
            continue
    return found
