#!/usr/bin/env python
"""Isolate import costs and compare cold/warm synthetic grid execution."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import audit_resources as audit
import calibrate_resources as calibration

TARGETS = ('startup', 'sklearn.linear_model', 'JBGTransformers',
           'JBGJaxTransformers', 'JBGAlgorithmFactories', 'JBGMeta')


def parse_import_times(log):
    rows = []
    for line in log.splitlines():
        if not line.startswith('import time:'):
            continue
        parts = line[len('import time:'):].split('|', 2)
        if len(parts) != 3:
            continue
        try:
            own, cumulative = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        rows.append(dict(module=parts[2].strip(), self_us=own, cumulative_us=cumulative))
    return rows


def import_trial(target, folder, timeout):
    folder.mkdir()
    # Separate interpreters: no dependency warmed by an earlier target.
    code = '''import sys, time, json, importlib, psutil
sys.path.insert(0, sys.argv[1])
p = psutil.Process()
before = p.memory_info().rss
start = time.perf_counter()
if sys.argv[2] != 'startup':
    importlib.import_module(sys.argv[2])
seconds = time.perf_counter() - start
after = p.memory_info().rss
from threadpoolctl import threadpool_info
from pathlib import Path
pools = [dict(api=x.get('internal_api'), threads=x.get('num_threads'),
              library=Path(x.get('filepath') or '').name, prefix=x.get('prefix'))
         for x in threadpool_info()]
print(json.dumps(dict(import_seconds=seconds, rss_before_mib=before/2**20,
                     rss_after_mib=after/2**20, native_pools=pools)))
'''
    start = time.monotonic()
    # Raw import trace stays local; summary contains module names, not paths.
    with (folder / 'import.log').open('wb') as err, (folder / 'stdout.log').open('wb') as out:
        try:
            proc = subprocess.run([sys.executable, '-X', 'importtime', '-c', code,
                                   str(audit.ROOT / 'src'), target], stdout=out, stderr=err,
                                  timeout=timeout, check=False)
            exit_code, timed_out = proc.returncode, False
        except subprocess.TimeoutExpired:
            exit_code, timed_out = None, True
    elapsed = time.monotonic() - start
    rows = parse_import_times((folder / 'import.log').read_text(encoding='utf-8', errors='replace'))
    result = dict(target=target, exit_code=exit_code, timed_out=timed_out,
                  elapsed_seconds=elapsed, import_entries=len(rows),
                  largest_self=sorted(rows, key=lambda x: x['self_us'], reverse=True)[:30],
                  largest_cumulative=sorted(rows, key=lambda x: x['cumulative_us'], reverse=True)[:30])
    if exit_code == 0:
        for line in reversed((folder / 'stdout.log').read_text(encoding='utf-8', errors='replace').splitlines()):
            try:
                value = json.loads(line)
                if isinstance(value, dict) and 'import_seconds' in value:
                    result.update(value)
                    break
            except ValueError:
                continue
    return result


def fit_compliance(result):
    probes = result.get('metrics', {}).get('fit_probes', [])
    violations = [pool for probe in probes for pool in probe['native_pools'] if pool['threads'] != 1]
    return dict(probes=len(probes), implicit_jobs_one=sum(p['implicit_jobs'] == 1 for p in probes),
                native_deviations=sum(any(pool['threads'] != 1 for pool in p['native_pools']) for p in probes),
                violating_libraries=sorted({p.get('library') or 'unknown' for p in violations}),
                compliant=(len(probes) == 10 and all(p['implicit_jobs'] == 1 and p['native_pools'] for p in probes)
                           and not violations))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--targets', nargs='+', choices=TARGETS, default=list(TARGETS))
    p.add_argument('--cases', nargs='+', choices=['linear', 'jbg-linear'], default=['linear', 'jbg-linear'])
    p.add_argument('--workers', nargs='+', type=int, default=[1, 2, 4])
    p.add_argument('--rows', type=int, default=5000)
    p.add_argument('--timeout', type=float, default=300)
    p.add_argument('--repeats', type=int, default=2)
    a = p.parse_args()
    if not (100 <= a.rows <= 10000 and 1 <= a.timeout <= 1800 and 1 <= a.repeats <= 5
            and all(1 <= w <= 16 for w in a.workers) and 1 in a.workers):
        p.error('Invalid bounds; include worker 1')
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    report = dict(schema_version=1, environment=audit.environment(), rows=a.rows, repeats=a.repeats,
                  imports=[], cases=[])
    def save():
        (a.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    for repeat in range(1, a.repeats + 1):
        for target in dict.fromkeys(a.targets):
            result = import_trial(target, a.output / f'r{repeat}-import-{target}', a.timeout)
            report['imports'].append(dict(repeat=repeat, **result))
            save()
        for case in dict.fromkeys(a.cases):
            for workers in dict.fromkeys(a.workers):
                for backend in ('loky',) if workers == 1 else ('loky', 'threading'):
                    args = SimpleNamespace(rows=a.rows, budget=12, timeout=a.timeout, interval=.25, profile=True)
                    result = audit.run_case(args, case, workers, backend, a.output / f'r{repeat}-{case}-{workers}-{backend}')
                    warm = result.get('warm')
                    result['cold_compliance'] = fit_compliance(result)
                    result['warm_compliance'] = fit_compliance(warm or {})
                    result['cold_warm_equivalent'] = bool(warm and 'metrics' in result and
                        calibration.equivalent(calibration.statistical_result(result),
                            calibration.statistical_result(dict(warm, case=case))))
                    report['cases'].append(dict(repeat=repeat, **result))
                    save()
                    print(f'{case} {workers} {backend}: exit={result["exit_code"]}', flush=True)
    return int(any(x['exit_code'] != 0 or x['timed_out'] or 'import_seconds' not in x for x in report['imports']) or
               any(not calibration.successful(x) or not x['cold_warm_equivalent'] for x in report['cases']))


if __name__ == '__main__':
    sys.exit(main())
