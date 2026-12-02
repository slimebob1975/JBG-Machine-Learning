# 302t - Import and execution profiling

## 302s Windows calibration record

Two separate fresh-process experiments used 24 effective CPUs, 127.65 GiB host memory, 16 synthetic features, fixed seed 42, three repetitions, rows 1200/5000 and candidate budget 12. All 108 trials succeeded, with 36 equivalent configuration groups, no guard activations and no observed surviving children. Grid equivalence covers selected score, parameters and reported fit counts, not every prediction.

Median workload seconds, sampled peak process-tree RSS (MiB), sampled cumulative CPU seconds and fit-entry native deviations:

| Case | Rows | Backend | Workers | Seconds | RSS MiB | CPU s | Deviations |
|---|---:|---|---:|---:|---:|---:|---:|
| feature | 1200 | serial | 1 | 2.637 | 183.1 | 4.078 | 0 |
| feature | 1200 | spawn-process-pool | 2 | 7.325 | 544.3 | 11.219 | 0 |
| feature | 1200 | spawn-process-pool | 4 | 6.718 | 902.7 | 16.547 | 0 |
| feature | 5000 | serial | 1 | 3.138 | 189.8 | 4.594 | 0 |
| feature | 5000 | spawn-process-pool | 2 | 7.798 | 557.1 | 11.406 | 0 |
| feature | 5000 | spawn-process-pool | 4 | 7.089 | 919.3 | 17.844 | 0 |
| linear | 1200 | loky | 1 | 0.560 | 142.9 | 2.594 | 0 |
| linear | 1200 | loky | 2 | 3.319 | 450.5 | 7.250 | 0 |
| linear | 1200 | loky | 4 | 3.361 | 718.7 | 11.375 | 0 |
| linear | 1200 | threading | 2 | 0.566 | 143.5 | 2.531 | 0 |
| linear | 1200 | threading | 4 | 0.535 | 144.2 | 2.797 | 0 |
| linear | 5000 | loky | 1 | 0.623 | 145.8 | 2.828 | 0 |
| linear | 5000 | loky | 2 | 3.180 | 458.2 | 6.781 | 0 |
| linear | 5000 | loky | 4 | 2.870 | 726.2 | 9.906 | 0 |
| linear | 5000 | threading | 2 | 0.710 | 146.7 | 3.297 | 0 |
| linear | 5000 | threading | 4 | 0.529 | 148.8 | 2.719 | 0 |
| nystroem-mlp | 1200 | loky | 1 | 2.278 | 145.5 | 4.266 | 0 |
| nystroem-mlp | 1200 | loky | 2 | 3.876 | 451.3 | 7.969 | 0 |
| nystroem-mlp | 1200 | loky | 4 | 3.872 | 715.9 | 12.906 | 0 |
| nystroem-mlp | 1200 | threading | 2 | 2.987 | 146.5 | 6.109 | 0 |
| nystroem-mlp | 1200 | threading | 4 | 3.143 | 148.6 | 6.812 | 0 |
| nystroem-mlp | 5000 | loky | 1 | 6.203 | 149.1 | 8.047 | 0 |
| nystroem-mlp | 5000 | loky | 2 | 6.328 | 455.9 | 12.672 | 0 |
| nystroem-mlp | 5000 | loky | 4 | 5.324 | 726.4 | 16.453 | 0 |
| nystroem-mlp | 5000 | threading | 2 | 9.388 | 151.7 | 14.625 | 0 |
| nystroem-mlp | 5000 | threading | 4 | 10.655 | 157.7 | 18.422 | 0 |
| jbg-linear | 1200 | loky | 1 | 10.957 | 566.6 | 11.281 | 0 |
| jbg-linear | 1200 | loky | 2 | 17.741 | 1208.2 | 22.812 | 0 |
| jbg-linear | 1200 | loky | 4 | 17.722 | 1809.9 | 35.172 | 0 |
| jbg-linear | 1200 | threading | 2 | 11.914 | 567.3 | 12.094 | 27 |
| jbg-linear | 1200 | threading | 4 | 11.014 | 567.7 | 12.125 | 27 |
| jbg-linear | 5000 | loky | 1 | 11.111 | 569.8 | 11.000 | 0 |
| jbg-linear | 5000 | loky | 2 | 18.041 | 1217.1 | 22.703 | 0 |
| jbg-linear | 5000 | loky | 4 | 18.257 | 1820.1 | 35.125 | 0 |
| jbg-linear | 5000 | threading | 2 | 11.927 | 571.5 | 12.641 | 27 |
| jbg-linear | 5000 | threading | 4 | 12.034 | 573.8 | 12.625 | 27 |

All 900 grid fit probes had implicit jobs=1. The JBG threading cases had 108/120 probes with an OpenMP limit of 24, compared with zero deviations in the other 780 probes. This is a configured limit, not a measured active thread count. Statistical eligibility in 302s does not certify native compliance.

At 5000 rows the JBG serial proxy takes 11.111 s versus 0.623 s for reference linear and peaks at 569.8 versus 145.8 MiB. These are cold workload measurements including setup and instrumentation. The four-process MLP crossover (5.324 vs 6.203 s serial) costs substantially more RSS and CPU. Do not infer universal thresholds.

## Source inspection

Both JBGMeta and JBGAlgorithmFactories import JBGTransformers and JBGJaxTransformers at module scope. JBGTransformers imports torch, skorch, scikeras and TensorFlow; JBGJaxTransformers imports JAX, optax and Flax. This is a concrete eager dependency path, not proof of its share of total overhead.

## Profiling protocol

Run scripts/profile_resources.py in a fresh output directory. It records isolated import trials with Python -X importtime, baseline and post-import RSS, elapsed process time, top 30 self and cumulative import times, and native library basenames. Raw traces and console logs stay local. Cumulative import times overlap and must not be summed. The startup target is a harness baseline including psutil and post-measurement threadpool inspection, not bare interpreter startup. Import tracing adds overhead. Import timeout kills the direct subprocess only, not guaranteed descendant containment.

Grid trials reuse the audit workload with opt-in phase boundaries: common imports, dataset and resource selection, grid imports, JBGMeta import, estimator and pipeline setup, search construction, execution-scope entry, fit/refit, scope exit and result collection. Two searches in the same interpreter use fresh estimators and identical synthetic data and partitions. Loky may reuse workers, but reuse is not guaranteed. Fit probes identify runtime basenames and prefix/version/threading layer without absolute paths. Separate compliance results do not alter 302s eligibility or production defaults. Cold/warm statistical equivalence is checked; native deviations are reported rather than causing the profiler to fail.

Sampled peak RSS and CPU cover the combined cold/warm child lifetime; phase RSS is parent-only, not a process-tree peak. Grid fit includes scoring, refit, scheduling, probe overhead and possible pool startup. Phase boundaries exclude the RSS sampling overhead between marks. The warm run is not a full production investigation; repeated scope setup and probe overhead remain.

## Next decisions

Use Windows profiles to identify confirmed avoidable imports before changing factories or native settings. Preserve factory interfaces, enum and persisted estimator compatibility. Recalibrate after changes, then consider advisory shadow-mode execution. Azure-specific calibration and concurrent-run budget design remain deferred. No production modules modified.
