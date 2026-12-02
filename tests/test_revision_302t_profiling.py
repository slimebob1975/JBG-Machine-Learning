import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import audit_resources as audit
import profile_resources as profile


def test_parse_import_trace():
    rows = profile.parse_import_times('import time: self [us] | cumulative | imported package\n'
                                      'import time: 12 | 42 |   example\nnoise\n')
    assert rows == [dict(module='example', self_us=12, cumulative_us=42)]


def test_native_identity_is_opt_in():
    pools = [dict(internal_api='openmp', num_threads=24, filepath='/private/location/runtime.so', prefix='runtime')]
    assert audit.native_snapshot(pools) == [dict(api='openmp', threads=24)]
    detailed = audit.native_snapshot(pools, True)
    assert detailed[0]['library'] == 'runtime.so'
    assert '/private/' not in str(detailed)


def test_compliance_separate_from_scores():
    probe = dict(implicit_jobs=1, native_pools=[dict(threads=1, library='blas')])
    result = dict(metrics=dict(fit_probes=[probe] * 10))
    assert profile.fit_compliance(result)['compliant']
    probe['native_pools'][0].update(threads=24)
    result = profile.fit_compliance(result)
    assert result['native_deviations'] == 10
    assert result['violating_libraries'] == ['blas']
    assert not result['compliant']
    assert not profile.fit_compliance({})['compliant']


def test_import_subprocess(tmp_path):
    result = profile.import_trial('startup', tmp_path / 'startup', 30)
    assert result['exit_code'] == 0
    assert result['import_seconds'] >= 0
    assert result['rss_after_mib'] > 0
    assert result['import_entries'] > 0
