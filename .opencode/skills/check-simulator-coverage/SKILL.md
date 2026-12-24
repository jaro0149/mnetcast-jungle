---
name: check-simulator-coverage
description: Measure the simulator's test coverage with JaCoCo and check the 80 % line coverage rule. Use when adding code or tests, or when coverage verification fails.
---

Run from `simulator/`:

- Report: `./gradlew jacocoTestReport`
- Verify the rule (at least 80 % line coverage over the whole bundle): `./gradlew jacocoTestCoverageVerification`
- Everything `check` enforces (tests, ktlint, coverage): `./gradlew check`

Reports:

- HTML: `simulator/build/reports/jacoco/test/html/index.html`
- XML: `simulator/build/reports/jacoco/test/jacocoTestReport.xml`; the `<counter type="LINE">` elements hold
  `missed` and `covered` per package, class and the whole report
