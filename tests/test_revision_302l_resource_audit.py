"""Lightweight tests of the standalone benchmark contract."""
import importlib.util
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'audit_resources.py'
SPEC = importlib.util.spec_from_file_location('audit_resources', SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_environment_reports_caps_without_exporting_secrets(monkeypatch):
    monkeypatch.setenv('DEFAULT_N_JOBS_DESIRED', '2')
    monkeypatch.setenv('JBG_SQL_PASSWORD', 'synthetic-secret')
    result = audit.environment()
    assert result['worker_cap'] == '2'
    assert result['logical_cpus'] >= 1
    assert result['joblib_cpus'] >= 1
    assert 'synthetic-secret' not in str(result)


def test_observer_samples_current_process():
    root = audit.psutil.Process()
    known = {}
    sample = audit.observe(root, known)
    assert sample['processes'] >= 1
    assert sample['threads'] >= 1
    assert sample['rss_mib'] > 0
    assert any(pid == root.pid for pid, _ in known)
    assert root not in audit.survivors(known, root.pid)


def test_rejects_unbounded_worker_request(tmp_path):
    output = tmp_path / 'not-created'
    result = subprocess.run([sys.executable, str(SCRIPT), '--workers', '99',
                             '--output', str(output)], capture_output=True)
    assert result.returncode != 0
    assert not output.exists()
