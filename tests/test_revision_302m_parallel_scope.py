"""Independent fits must not inherit the backend's unrestricted job default."""
from pathlib import Path

import pytest
from joblib import Parallel, delayed, effective_n_jobs, parallel_backend
from threadpoolctl import threadpool_info

from JBGParallelExecution import independent_fit_scope

ROOT = Path(__file__).resolve().parents[1]


def _fit_probe():
    import numpy as np
    # Load and exercise BLAS inside the actual execution process.
    np.ones((8, 8)) @ np.ones((8, 8))
    return effective_n_jobs(None), [p['num_threads'] for p in threadpool_info()
                                    if p['user_api'] == 'blas']


@pytest.mark.parametrize('backend', ['loky', 'threading'])
def test_implicit_jobs_serial_explicit_jobs_preserved(backend):
    with parallel_backend(backend, n_jobs=2):
        previous = effective_n_jobs(None)
        with independent_fit_scope(backend):
            assert effective_n_jobs(None) == 1
            assert effective_n_jobs(2) == previous
        assert effective_n_jobs(None) == previous


def test_native_scope_restores_on_error():
    _fit_probe()
    previous = [(p['filepath'], p['num_threads']) for p in threadpool_info()]
    with pytest.raises(RuntimeError, match='synthetic'):
        with independent_fit_scope():
            assert all(p['num_threads'] == 1 for p in threadpool_info())
            raise RuntimeError('synthetic')
    assert [(p['filepath'], p['num_threads']) for p in threadpool_info()] == previous


def test_explicit_loky_workers_have_serial_implicit_jobs_and_blas():
    with independent_fit_scope():
        results = Parallel(n_jobs=2)(delayed(_fit_probe)() for _ in range(4))
    assert len(results) == 4
    assert all(jobs == 1 and pools and all(n == 1 for n in pools)
               for jobs, pools in results)


def test_actual_jbg_logistic_factory_preserves_parameters():
    from JBGMeta import Algorithm
    from sklearn.datasets import make_classification
    from sklearn.model_selection import GridSearchCV
    estimator = Algorithm.LRN.call_algorithm(max_iterations=300, size=120)
    params = estimator.get_params(deep=True)
    X, y = make_classification(n_samples=120, random_state=42)
    with independent_fit_scope():
        search = GridSearchCV(estimator, {'C': [0.1, 1.0]}, cv=2, n_jobs=2,
                              error_score='raise').fit(X, y)
    assert estimator.get_params(deep=True) == params
    assert search.best_estimator_.get_params()['C'] in (0.1, 1.0)


def test_grid_fit_and_ordinary_executor_enter_scope():
    source = (ROOT / 'src' / 'JBGHandler.py').read_text(encoding='utf-8')
    executor = source.split('def execute_n_job(', 1)[1].split('def fit_with_n_jobs(', 1)[0]
    grid = source.split('def model_parameter_grid_search(', 1)[1].split('actual_seconds =', 1)[0]
    assert 'with independent_fit_scope(backend_desired):' in executor
    assert 'with independent_fit_scope():' in grid
    assert grid.index('with independent_fit_scope():') < grid.index('lambda X_input: search.fit')


def test_reference_benchmark_records_all_fits_and_refit(tmp_path):
    import json
    import subprocess
    import sys
    output = tmp_path / 'audit'
    result = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'audit_resources.py'),
                             '--output', str(output), '--cases', 'linear',
                             '--workers', '1', '--rows', '200', '--budget', '3'],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    case = json.loads((output / 'summary.json').read_text(encoding='utf-8'))['cases'][0]
    probes = case['metrics']['fit_probes']
    assert len(probes) == case['metrics']['cv_fits'] + case['metrics']['refits'] == 10
    assert all(probe['implicit_jobs'] == 1 for probe in probes)
    assert len({probe['pid'] for probe in probes}) == 1
