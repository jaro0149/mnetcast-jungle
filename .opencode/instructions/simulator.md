# Simulator rules

- **Immutable states.** A `NetworkState` never changes: every action returns a new state. Do not add mutable
  fields to the model or runtime classes.
- **Determinism.** Every random choice takes an explicit seed. Generators, evaluations and tests must give the
  same result on every run; never use an unseeded `Random`, the wall clock or hash-order iteration in results.
- **Steady state only.** Do not add a time dimension: failures and repairs are other states, not events.
- **Settings, not constants.** Tunable values belong in the `settings/` models, loadable from `MNETCAST_*`
  environment variables. Sizes, counts, seeds and failure scenarios are passed in code, not settings.
- **Units.** Use the types in `units/` (`20.mbps`, …) for bandwidths, sizes, lengths and rates, not raw numbers.
- **Logging.** Log with `org.tinylog.kotlin.Logger`, never `println`: brief facts at INFO, parameters and results at
  DEBUG, whole structures at TRACE, always as a lambda (`Logger.debug { … }`). Put client text through `onOneLine()`, and
  carry `logSession` over to other threads (`parallelMap` does).
- **Tests.** Every behaviour change comes with a test. Build small networks with the `builder/` DSLs; use the
  generators only for larger, seeded ones.
- **Done means green.** Before finishing a change, the tests, formatting and coverage checks pass (skills
  `run-simulator-tests`, `format-simulator-code`, `check-simulator-coverage`). For changes on the evaluation path,
  compare `run-benchmark` before and after.
- **Docs.** Keep `simulator/README.md` in step with public API, settings and reward changes.
