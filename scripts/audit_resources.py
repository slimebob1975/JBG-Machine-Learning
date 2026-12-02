#!/usr/bin/env python
"""Synthetic, standalone resource benchmark. No project data or SQL access."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]


def environment():
    sys.path.insert(0, str(ROOT / 'src'))
    from JBGResourceMonitor157 import cpu_capacity, resolve_parallel_workers, memory_capacity
    from importlib.metadata import version, PackageNotFoundError
    versions = {}
    for name in ('numpy', 'scipy', 'scikit-learn', 'joblib', 'psutil', 'imbalanced-learn', 'threadpoolctl'):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    memory = memory_capacity()
    return dict(**cpu_capacity(), effective_worker_cap=resolve_parallel_workers(),
                total_memory_mib=round(memory['host_total'] / 2**20),
                available_memory_mib=round(memory['host_available'] / 2**20),
                effective_total_memory_mib=round(memory['effective_total'] / 2**20, 1),
                effective_available_memory_mib=round(memory['effective_available'] / 2**20, 1),
                memory_capacity_bytes=memory,
                worker_cap=os.getenv('DEFAULT_N_JOBS_DESIRED', '-1'),
                native_thread_environment={k: os.getenv(k) for k in (
                    'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS',
                    'NUMEXPR_NUM_THREADS')}, versions=versions)


def native_snapshot(info, identify=False):
    pools = []
    for pool in info:
        item = dict(api=pool.get('internal_api'), threads=pool.get('num_threads'))
        if identify:
            item.update(library=Path(pool.get('filepath') or '').name,
                        prefix=pool.get('prefix'), version=pool.get('version'),
                        threading_layer=pool.get('threading_layer'))
        pools.append(item)
    return pools


def workload(args):
    profiling = getattr(args, 'profile', False)
    phases = []
    previous = time.monotonic()

    def mark(name):
        nonlocal previous
        if profiling:
            now = time.monotonic()
            phases.append(dict(phase=name, seconds=now - previous,
                               parent_rss_mib=psutil.Process().memory_info().rss / 2**20))
            previous = time.monotonic()

    sys.path.insert(0, str(ROOT / 'src'))
    import numpy as np
    from sklearn.datasets import make_classification
    from threadpoolctl import threadpool_limits, threadpool_info
    from JBGResourceMonitor157 import resolve_parallel_workers, safe_grid_workers
    mark("common_imports")
    X, y = make_classification(n_samples=args.rows, n_features=16, n_informative=6,
                               weights=[0.8, 0.2], random_state=42)
    selected, guard = safe_grid_workers(resolve_parallel_workers(args.worker_count),
                                        operation='Audit workload')
    mark("dataset_and_resource_selection")
    started = time.monotonic()
    if args.case == 'feature':
        import pandas as pd
        from JBGFeatureSearch import SearchOptions, run_experiment
        selected = min(selected, args.budget)
        options = SearchOptions(trials=args.budget - 1, sizes=(4, 8, 12),
                                inner_folds=3, outer_folds=2, top_sets=1,
                                refine_rounds=0, max_evaluations=args.budget,
                                parallel_workers=selected, max_iterations=300)
        frame = pd.DataFrame(X, columns=[f'x{i}' for i in range(X.shape[1])])
        labels = pd.Series(np.where(y == 1, 'positive', 'negative'))
        with threadpool_limits(limits=1):
            result = run_experiment(frame, labels, 'positive', args.case_dir / 'study',
                                    options=options, progress=None)
        metrics = dict(reported_fit_attempts=result['attempted_fits'],
                       planned_fit_upper_bound=result['planned_fit_upper_bound'],
                       evaluated_subsets=result['evaluated_subsets'],
                       recommendation=result['recommendation']['selected_columns'],
                       nested_validation=result['nested_validation'])
    else:
        from joblib import effective_n_jobs
        from JBGParallelExecution import independent_fit_scope
        from uuid import uuid4
        from sklearn.kernel_approximation import Nystroem
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GridSearchCV, StratifiedKFold
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        mark('grid_imports')
        if args.case in ('linear', 'jbg-linear'):
            if args.case == 'jbg-linear':
                from JBGMeta import Algorithm
                mark("jbg_meta_import")
                model = Algorithm.LRN.call_algorithm(max_iterations=300, size=args.rows)
                model.set_params(random_state=42)
            else:
                model = LogisticRegression(max_iter=300, random_state=42)
            steps = [('scale', StandardScaler()), ('model', model)]
            grid = {'model__C': [0.1, 1.0, 10.0]}
        else:
            model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=100, random_state=42)
            steps = [('scale', StandardScaler()), ('kernel', Nystroem(n_components=64, random_state=42)),
                     ('model', model)]
            grid = {'model__alpha': [0.0001, 0.001, 0.01]}
        mark("estimator_and_pipeline_setup")
        # Observe the actual fit entry point, including child processes and refit.
        # The subclass inherits the estimator constructor and all ML parameters.
        probe_dir = args.case_dir / 'fit_probes'
        probe_dir.mkdir()
        base_type = type(model)

        class ProbedEstimator(base_type):
            def fit(self, X, y, **kwargs):
                snapshot = dict(pid=os.getpid(), implicit_jobs=effective_n_jobs(None),
                                estimator_jobs=getattr(self, 'n_jobs', None),
                                native_pools=native_snapshot(threadpool_info(), profiling))
                (probe_dir / (uuid4().hex + '.json')).write_text(
                    json.dumps(snapshot, allow_nan=False), encoding='utf-8')
                return super().fit(X, y, **kwargs)

        steps[-1] = ('model', ProbedEstimator(**model.get_params(deep=False)))
        selected = min(selected, 9)
        search = GridSearchCV(Pipeline(steps), grid, cv=StratifiedKFold(3, shuffle=True, random_state=42),
                              scoring='balanced_accuracy', n_jobs=selected, error_score='raise')
        # Proxy workload, not JBG's full ModelHandler. Keep backend policy explicit.
        mark("search_construction")
        with independent_fit_scope(args.backend):
            mark("execution_scope_entry")
            search.fit(X, y)
            mark("grid_fit_and_refit")
        mark("execution_scope_exit")
        metrics = dict(cv_fits=9, refits=1, best_score=float(search.best_score_),
                       best_params=search.best_params_,
                       mean_fit_seconds=[float(x) for x in search.cv_results_['mean_fit_time']],
                       fit_probes=[json.loads(path.read_text(encoding='utf-8'))
                                   for path in sorted(probe_dir.glob('*.json'))])
    mark("collect_results")
    report = dict(selected_workers=selected, memory_guard=guard is not None,
                  workload_seconds=round(time.monotonic() - started, 3), metrics=metrics,
                  parent_native_pools_after_workload=native_snapshot(threadpool_info(), profiling))
    if profiling:
        report['profile_phases'] = phases
    (args.case_dir / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')


def observe(root, known):
    if str(ROOT / 'src') not in sys.path:
        sys.path.insert(0, str(ROOT / 'src'))
    from JBGResourceMonitor157 import memory_capacity
    try:
        family = [root, *root.children(recursive=True)]
    except psutil.Error:
        family = []
    rss = threads = count = 0
    for process in family:
        try:
            key = (process.pid, process.create_time())
            with process.oneshot():
                mem = process.memory_info().rss
                nthreads = process.num_threads()
                cpu = process.cpu_times()
            known[key] = (process, cpu.user + cpu.system)
            rss += mem
            threads += nthreads
            count += 1
        except psutil.Error:
            continue
    memory = memory_capacity()
    return dict(processes=count, threads=threads, rss_mib=round(rss / 2**20, 1),
                system_available_mib=round(memory['host_available'] / 2**20, 1),
                effective_available_mib=round(memory['effective_available'] / 2**20, 1),
                memory_detection_partial=memory['memory_detection_partial'])


def survivors(known, root_pid):
    result = []
    for (pid, created), (process, _) in known.items():
        if pid == root_pid:
            continue
        try:
            if process.is_running() and process.create_time() == created and process.status() != psutil.STATUS_ZOMBIE:
                result.append(process)
        except psutil.Error:
            pass
    return result


def run_case(args, case, workers, backend, folder):
    folder.mkdir()
    command = [sys.executable, str(Path(__file__).resolve()), '--child', '--case', case,
               '--worker-count', str(workers), '--backend', backend, '--rows', str(args.rows),
               '--budget', str(args.budget), '--case-dir', str(folder)]
    if getattr(args, "profile", False):
        command.append("--profile")
    known, samples = {}, []
    start = time.monotonic()
    timed_out = False
    with (folder / 'console.log').open('wb') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            root = psutil.Process(child.pid)
            while child.poll() is None:
                samples.append(dict(seconds=round(time.monotonic() - start, 3), **observe(root, known)))
                if time.monotonic() - start > args.timeout:
                    timed_out = True
                    break
                time.sleep(args.interval)
        finally:
            if child.poll() is None:
                try:
                    observe(psutil.Process(child.pid), known)
                except psutil.Error:
                    pass
                for process in survivors(known, child.pid):
                    try:
                        process.kill()
                    except psutil.Error:
                        pass
                child.kill()
            child.wait()
        elapsed = time.monotonic() - start
        # Allow normal pool teardown; report any surviving observed children before cleanup.
        time.sleep(2)
        remaining = survivors(known, child.pid)
        for process in remaining:
            try:
                process.kill()
            except psutil.Error:
                pass
    (folder / 'samples.json').write_text(json.dumps(samples, indent=2), encoding='utf-8')
    result_path = folder / 'result.json'
    result = json.loads(result_path.read_text(encoding='utf-8')) if result_path.exists() else {}
    if getattr(args, 'profile', False):
        warm_path = folder / 'warm' / 'result.json'
        result['warm'] = json.loads(warm_path.read_text(encoding='utf-8')) if warm_path.exists() else None
    return dict(case=case, backend=('spawn-process-pool' if workers > 1 and result.get('selected_workers', 0) > 1 else 'serial') if case == 'feature' else backend, requested_workers=workers, exit_code=child.returncode,
                timed_out=timed_out, elapsed_seconds=round(elapsed, 3), sample_count=len(samples),
                peak_processes=max((s['processes'] for s in samples), default=0),
                peak_threads=max((s['threads'] for s in samples), default=0),
                peak_rss_mib=max((s['rss_mib'] for s in samples), default=0),
                min_system_available_mib=min((s['system_available_mib'] for s in samples), default=None),
                min_effective_available_mib=min((s['effective_available_mib'] for s in samples), default=None),
                memory_detection_partial=any(s['memory_detection_partial'] for s in samples),
                sampled_cpu_seconds=round(sum(cpu for _, cpu in known.values()), 3),
                observed_children=len([key for key in known if key[0] != child.pid]),
                surviving_observed_children=len(remaining), **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, nargs='+', default=[1, 2, 4])
    parser.add_argument('--rows', type=int, default=1200)
    parser.add_argument('--budget', type=int, default=12)
    parser.add_argument('--interval', type=float, default=0.25)
    parser.add_argument('--timeout', type=float, default=300)
    parser.add_argument('--cases', nargs='+', choices=['feature', 'linear', 'nystroem-mlp', 'jbg-linear'],
                        default=['feature', 'linear', 'nystroem-mlp'])
    parser.add_argument('--profile', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--case', help=argparse.SUPPRESS)
    parser.add_argument('--worker-count', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--backend', choices=['loky', 'threading'], default='loky')
    parser.add_argument('--case-dir', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (100 <= args.rows <= 10000 and 2 <= args.budget <= 40 and
            0.1 <= args.interval <= 5 and 1 <= args.timeout <= 1800 and
            all(1 <= w <= 16 for w in args.workers)):
        parser.error('Benchmark bounds: rows 100..10000, budget 2..40, interval 0.1..5, timeout 1..1800, workers 1..16')
    if args.child:
        workload(args)
        if args.profile:
            # Keep the interpreter and reusable loky pool warm, but rebuild the search.
            from copy import copy
            warm = copy(args)
            warm.case_dir = args.case_dir / 'warm'
            warm.case_dir.mkdir()
            workload(warm)
        return 0
    if args.output is None:
        parser.error('--output is required')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(environment=environment(), rows=args.rows, budget=args.budget,
                  interval_seconds=args.interval, cases=[])
    for case in dict.fromkeys(args.cases):
        for workers in dict.fromkeys(args.workers):
            for backend in (('loky',) if case == 'feature' or workers == 1 else ('loky', 'threading')):
                name = f'{case}-{workers}-{backend}'
                result = run_case(args, case, workers, backend, args.output / name)
                report['cases'].append(result)
                (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
                print(f"{name}: exit={result['exit_code']} time={result['elapsed_seconds']}s "
                      f"RSS={result['peak_rss_mib']} MiB", flush=True)
    return int(any(c['exit_code'] != 0 or c['timed_out'] or c['surviving_observed_children']
                   for c in report['cases']))


if __name__ == '__main__':
    sys.exit(main())
