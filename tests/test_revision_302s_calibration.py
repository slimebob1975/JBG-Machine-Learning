import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import calibrate_resources as calibration


def trial(workers=1, score=.5, elapsed=2, **changes):
    r = dict(case='linear', rows=1200, budget=12, requested_workers=workers,
             requested_backend='loky', selected_workers=workers, memory_guard=False,
             exit_code=0, timed_out=False, surviving_observed_children=0,
             workload_seconds=elapsed, elapsed_seconds=elapsed+1, peak_rss_mib=100,
             sampled_cpu_seconds=2, metrics=dict(cv_fits=9, refits=1, best_score=score,
                                                best_params={'model__C': 1}, fit_probes=[]))
    r.update(changes)
    return r


def test_repeat_summary():
    groups = calibration.summarize([trial(), trial(elapsed=4), trial(2), trial(2)], 2)
    assert all(g['eligible'] for g in groups)
    assert groups[0]['workload_seconds'] == dict(median=3, min=2, max=4)


def test_rejects_mismatch_and_incomplete():
    groups = calibration.summarize([trial(), trial(), trial(2, score=.6), trial(2)], 2)
    assert not groups[1]['eligible']
    assert not calibration.summarize([trial()], 2)[0]['eligible']


def test_rejects_guarded_and_failed_trials():
    groups = calibration.summarize([trial(), trial(), trial(2, selected_workers=1), trial(2)], 2)
    assert not groups[1]['eligible']
    assert groups[1]['equivalent_to_serial']
    assert not calibration.summarize([trial(), trial(exit_code=1)], 2)[0]['eligible']


def test_comparison_ignores_runtime_metadata():
    a, b = trial(), trial()
    b['metrics']['fit_probes'] = [{'pid': 123}]
    assert calibration.equivalent(calibration.statistical_result(a), calibration.statistical_result(b))
    assert not calibration.equivalent({'a': [1, 2]}, {'a': [2, 1]})
