---
name: run-simulator-tests
description: Run the simulator's unit tests with Gradle, all of them or a single class or method. Use after changing Kotlin code or when asked to run or debug tests.
---

Run from `simulator/`.

- All tests (the benchmark is excluded): `./gradlew test`
- One class: `./gradlew test --tests 'sk.open.mnetcast.jungle.simulator.routing.RoutingTest'`
- One method: `./gradlew test --tests 'sk.open.mnetcast.jungle.simulator.routing.RoutingTest.<method name>'`
- A package: `./gradlew test --tests 'sk.open.mnetcast.jungle.simulator.env.*'`

Gradle skips tests whose inputs did not change; add `--rerun` to force them.

On failure, read the assertion in the Gradle output first. Per-test details are in
`simulator/build/test-results/test/*.xml`, and an HTML report in `simulator/build/reports/tests/test/index.html`.
