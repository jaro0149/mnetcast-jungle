---
name: run-benchmark
description: Run the simulator's performance benchmark (evaluation, environment steps, masking, reward calibration) and report the timings. Use when asked about speed, or to compare performance before and after a change.
---

Run from `simulator/`:

```sh
./gradlew benchmark
```

The benchmark is `src/test/kotlin/benchmark/EvaluationBenchmark.kt` (tests tagged `benchmark`, excluded from
`test`). It always reruns, prints its timings to stdout and asserts nothing about speed. Coverage is off for it.

Options (Gradle properties):

| Property | Default | Effect |
|---|---|---|
| `-Pstreams=N` | 500 | Streams in the generated network |
| `-Prounds=N` | 10 | Timed rounds per measurement |
| `-Pparallel=true/false` | library default | Parallel evaluation |
| `-Pjfr=profile.jfr` | off | Record a JFR profile to that file |

To compare a change, run the same command on both versions and report the timings side by side. Differences
of a few percent are noise.
