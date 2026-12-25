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
- **Tests.** Use `uv run --group dev pytest` for the training test suite.
- **Linting and types.** Ruff is configured with every rule enabled, including preview rules; Pyright uses strict mode.
  Run the dedicated training code-check skill before finishing Python changes; its commands explicitly request
  `--group dev`.
- **Formatting and coverage.** Use the training-specific Ruff formatting and pytest-cov skills; keep these workflows
  separate from the simulator's Kotlin formatting and JaCoCo coverage checks; these commands also explicitly request
  `--group dev`.
- **Simulator integration.** Treat the simulator REST API as the intended Python boundary. Do not assume a training
  loop, API client, or reinforcement-learning algorithm exists until it is implemented and documented.
- **Status.** The current package is a scaffold with a placeholder console command, not a working training pipeline.
- **Plan.** `training/PLAN.md` is the shared memory of the training work. Read it first, work on its next open task, and
  update its status and log in the same change.
