# Training rules

- **Package management.** Work from `training/` and use `uv` with the committed `uv.lock`; use `uv sync --locked` to
  reproduce the runtime environment and `uv run` for commands. The `dev` dependency group is optional and is excluded
  by default; explicitly include it with `--group dev` for tests and development tools. Plain sync/run commands may
  remove previously installed development dependencies.
- **Python version.** Respect the version in `.python-version` and the `requires-python` constraint in `pyproject.toml`: 3.14,
  because PyTorch Geometric does not work with 3.15 yet.
- **PyTorch build.** The default install is the CUDA build, which also runs on a CPU. `--extra cpu` selects the small CPU build
  and must be passed to every `uv sync` and `uv run`. Keep both extras, `cpu` and `cuda`, in `[tool.uv] conflicts`: without
  `cuda`, uv gives every install the CPU build. Do not add compiled PyG extensions (`pyg-lib`, `torch-scatter`).
- **No hyperparameters in code.** Every tunable value is a setting: described in `src/mnetcast_training/settings.py`, with its
  default only in `src/mnetcast_training/defaults.toml`, never in a class or a function signature. Environment variables
  override it (`MNETCAST_TRAINING_<SECTION>__<NAME>`). Get the values with `load_settings()`, pass them on as arguments,
  and add a new setting to the table in `training/README.md` in the same
  change. Tests set the values they need themselves.
- **Dependencies.** Keep dependencies lean; make dependency and lockfile changes together and only when needed.
- **Tests.** Unit tests go to `tests/unit/`; run them with `uv run --group dev pytest`. Tests that need the real simulator go to
  `tests/component/` with `pytestmark = pytest.mark.component`; they run only with `-m component` and need Docker.
- **Linting and types.** Ruff is configured with every rule enabled, including preview rules; Pyright uses strict mode.
  Fix diagnostics in code first; do not add inline directives or Ruff/Pyright ignore entries just to get a clean check.
  A new suppression is a last resort only when no reasonable behavior-preserving fix exists; keep it diagnostic-specific,
  narrowly scoped, and document the reason. Run the dedicated training code-check skill before finishing Python changes;
  its commands explicitly request `--group dev`.
- **Formatting and coverage.** Use the training-specific Ruff formatting and pytest-cov skills; keep these workflows
  separate from the simulator's Kotlin formatting and JaCoCo coverage checks; these commands also explicitly request
  `--group dev`.
- **Package interfaces.** A package that other packages use describes its key operations in an `api.py`, as abstract base
  classes, and exports them from its root together with the types they exchange.
  - Outside a package, import only from its root. Only code that puts implementations together, and tests of an implementation,
    import from the modules inside.
  - Annotate parameters and attributes with the interface, not with the class behind it.
  - An implementation inherits from its interface and marks the methods with `@override`. Describe an operation in the
    interface only; the implementation documents just what is special about it.
  - Choose between implementations in one place, such as a factory function, so that replacing one changes no other code.
  - Add an operation to an interface, or a name to `__all__`, only when a use case outside the package needs it. Do not make an
    interface for a class that has no reason to be replaced, such as a data class.
- **Visibility.** Whatever only its own module or class uses starts with `_`: functions, classes, constants and attributes. Tests
  do not make a name public; let them check the behavior through the interface, or write the expected value out.
- **Simulator integration.** Python talks to the simulator only over its REST API, through `SimulatorClient` in
  `src/mnetcast_training/simulator/`. Do not make HTTP calls elsewhere, and open sessions only through `SessionProvider` or
  `ScenarioProvider`, which delete them whatever happens. When the API changes, change `models.py` with it and
  run the component tests. Never repeat a committed step without comparing the session's version, as `step` does.
- **Training runs.** Only the thread that calls `Trainer.run` uses the network, the replay buffer and the random numbers; the threads of
  the sessions send it messages. Whatever a run needs to go on exactly belongs in `TrainingState.state_dict`, in types that
  `torch.load` reads with `weights_only=True`; raise `_FORMAT` in `run/directory.py` when its layout changes. What depends only
  on the number of steps, such as the exploration rate, is a function in `run/schedules.py`.
- **Validation networks.** Open them with `ScenarioProvider.open_same`, which gives the same network for a seed every time; `open` gives every network
  only once. Never store episodes on validation or test networks in the data store: it does not know what they are for.
- **Console output.** Commands print results to stdout and progress to stderr. End a command that fails for a reason the user can fix with
  `sys.exit` and what to do about it (`explain` and `settings_or_exit` in `cli/common.py`), not with a traceback. A new value of a run belongs in
  `EpisodeReport`, and `cli/display.py` shows it; describe it in the table in `training/README.md`.
- **Metrics.** What should be drawn or analysed later also belongs in `EpisodeMetrics` in `run/metrics.py`, which is a line of `metrics.jsonl`. Give a
  new field a default, so that older runs can still be read. Drawing (`plot.py`) only reads the files of a run.
- **Stored data.** Write and read simulator data only through the `DataStore` that `open_store` gives, and record it with
  `EpisodeRecorder`, both in `src/mnetcast_training/store/`. Penalties are stored at weight 1, and columns are read by name.
  When the meaning or the layout of stored files changes, raise `SCHEMA_VERSION`; added features do not need it.
- **Model input.** The names and the order of features and action types in `src/mnetcast_training/graph/schema.py` are part of every
  trained model: append new action types at the end, and do not reorder features. Every parameter must
  be able to get a gradient, and scores must not depend on the numbering of routers, streams or actions,
  nor on the other states of a batch; tests check all of this.
  Describe the parts of an untyped library that are used in a stub under `typings/`, instead of casting or suppressing.
