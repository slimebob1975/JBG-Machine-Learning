#!/usr/bin/env python
"""Repeated synthetic resource matrix; recommendations are advisory only."""
import argparse
import json
import math
from pathlib import Path
import random
from statistics import median
from types import SimpleNamespace

import audit_resources as audit


def statistical_result(result):
    """Exclude timing and runtime probes from equivalence comparisons."""
    metrics = result['metrics']
    if result['case'] == 'feature':
        keys = ('reported_fit_attempts', 'planned_fit_upper_bound', 'evaluated_subsets',
                'recommendation', 'nested_validation')
    else:
        keys = ('cv_fits', 'refits', 'best_score', 'best_params')
    return {key: metrics[key] for key in keys}


def equivalent(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(equivalent(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(equivalent(a, b) for a, b in zip(left, right))
    if isinstance(left, float) and isinstance(right, float):
        return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12)
    return left == right


def successful(result):
    return (result['exit_code'] == 0 and not result['timed_out'] and
            not result['surviving_observed_children'] and 'metrics' in result and
            'workload_seconds' in result)


def summarize(results, repeats):
    groups = {}
    for r in results:
        key = (r['case'], r['rows'], r['budget'], r['requested_workers'], r['requested_backend'])
        groups.setdefault(key, []).append(r)
    summaries = []
    for key, trials in sorted(groups.items()):
        case, rows, budget, workers, backend = key
        baseline = groups.get((case, rows, budget, 1, 'loky'), [])
        valid = [r for r in trials if successful(r)]
        reference = [r for r in baseline if successful(r)]
        comparable = (len(valid) == len(reference) == repeats and
                      all(equivalent(statistical_result(r), statistical_result(reference[0]))
                          for r in valid + reference))
        allocation_matches = all(r['selected_workers'] == workers and not r['memory_guard'] for r in valid)
        complete = comparable and allocation_matches
        row = dict(case=case, rows=rows, budget=budget, workers=workers, backend=backend,
                   successful_trials=len(valid), equivalent_to_serial=bool(comparable),
                   allocation_matches=allocation_matches, eligible=bool(complete))
        for field in ('workload_seconds', 'elapsed_seconds', 'peak_rss_mib', 'sampled_cpu_seconds'):
            values = [r[field] for r in valid]
            row[field] = dict(median=median(values), min=min(values), max=max(values)) if values else None
        summaries.append(row)
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--rows', nargs='+', type=int, default=[1200, 5000])
    p.add_argument('--workers', nargs='+', type=int, default=[1, 2, 4])
    p.add_argument('--budget', type=int, default=12)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--cases', nargs='+', choices=['feature', 'linear', 'nystroem-mlp', 'jbg-linear'],
                   default=['feature', 'linear', 'nystroem-mlp'])
    p.add_argument('--timeout', type=float, default=300)
    p.add_argument('--interval', type=float, default=.25)
    a = p.parse_args()
    if not (all(100 <= r <= 10000 for r in a.rows) and all(1 <= w <= 16 for w in a.workers)
            and 1 in a.workers and 2 <= a.budget <= 40 and 2 <= a.repeats <= 10
            and 1 <= a.timeout <= 1800 and .1 <= a.interval <= 5):
        p.error('Invalid bounds; include worker 1 as baseline; repeats 2..10')
    matrix = [(c, r, w, b) for c in sorted(set(a.cases)) for r in sorted(set(a.rows))
              for w in sorted(set(a.workers)) for b in (('loky',) if c == 'feature' or w == 1 else ('loky', 'threading'))]
    if len(matrix) * a.repeats > 300:
        p.error('Maximum 300 scenarios including repeats')
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    report = dict(schema_version=1, environment=audit.environment(), repeats=a.repeats,
                  budget=a.budget, order_seed=42, interval_seconds=a.interval, timeout_seconds=a.timeout,
                  planned_trials=len(matrix)*a.repeats, cases=[], groups=[])
    rng = random.Random(42)
    for repeat in range(1, a.repeats+1):
        order = matrix.copy()
        rng.shuffle(order)
        for case, rows, workers, backend in order:
            name = f'r{repeat}-{case}-{rows}-{workers}-{backend}'
            args = SimpleNamespace(rows=rows, budget=a.budget, timeout=a.timeout, interval=a.interval)
            result = audit.run_case(args, case, workers, backend, a.output / name)
            result.update(rows=rows, budget=a.budget, repeat=repeat, requested_backend=backend)
            report['cases'].append(result)
            report['groups'] = summarize(report['cases'], a.repeats)
            temporary = a.output / 'summary.tmp'
            temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
            temporary.replace(a.output / 'summary.json')
            print(f"{name}: exit={result['exit_code']} time={result['elapsed_seconds']}s", flush=True)
    return int(any(not successful(r) for r in report['cases']) or
               any(not g['equivalent_to_serial'] for g in report['groups']))


if __name__ == '__main__':
    raise SystemExit(main())
