# Training

This Python package is the starting point for training reinforcement-learning agents using the
[simulator](../simulator/README.md). It is one component of [mnetcast-jungle](../README.md).
It is currently only a scaffold: the `training` command prints a placeholder, and no training loop, RL algorithm or
simulator client is implemented yet. For Python integration, the simulator's
[REST API](../simulator/README.md#rest-api) is the intended boundary. [PLAN.md](PLAN.md) holds the plan and its status.

Paths here are relative to this directory, `training/`, and commands are run from it.

## Setup and checks

Python 3.14 is pinned in `.python-version`, because PyTorch Geometric does not work with 3.15 yet. Install `uv`, then run:

```shell
uv sync --locked                                                # install runtime dependencies from the lockfile
uv run training                                                 # run the placeholder training command
uv sync --locked --group dev                                    # optionally install development tools
uv run --group dev pytest                                       # run the tests
uv run --group dev ruff check .                                 # lint the code
uv run --group dev pyright                                      # check types
uv run --group dev ruff format .                                # format the code
uv run --group dev pytest --cov=mnetcast_training --cov-report=term-missing # run tests with coverage and show missing lines
```

The `dev` group (pytest, Ruff, Pyright and pytest-cov) is optional and is excluded from ordinary `uv sync` and `uv run`
commands. Include it explicitly with `--group dev` for each test or quality-check command; plain uv commands may remove
the development tools from an environment where they were previously installed.

**CPU or GPU.** The default install contains PyTorch with CUDA (about 5.5 GB on Linux); it also runs without a GPU. For the
much smaller CPU build (about 1 GB), add `--extra cpu` to **every** `uv sync` and `uv run`, because a command without it
switches the environment back to the default build:

```shell
uv sync --locked --extra cpu
uv run --extra cpu training
```

## Settings

Every default is in [defaults.toml](src/mnetcast_training/defaults.toml). Environment variables override it, and
a `.env` file may hold them; the environment wins over that file. The names start with `MNETCAST_TRAINING_`, and two
underscores separate a section from its value:

```shell
MNETCAST_TRAINING_MODEL__HIDDEN_SIZE=128 uv run training
```

A missing or invalid value and a misspelled name are errors that name the setting. The commands do not read the settings yet;
the simulator ignores these variables.

| Variable, after `MNETCAST_TRAINING_` | Default | What it sets |
|---|---|---|
| `DEVICE` | `auto` | Where the network runs: `auto` (CUDA if available), `cpu` or `cuda` |
| `PATHS__DATA` | `data` | Directory of stored scenarios and episodes, relative to the working directory |
| `PATHS__RUNS` | `runs` | Directory of the runs: settings, metrics, checkpoints and plots |
| `SIMULATOR__URL` | `http://127.0.0.1:8080` | Address of the simulator, without the API path |
| `SIMULATOR__PARALLEL_SESSIONS` | `8` | Sessions stepped at the same time |
| `SCENARIOS__MIN_ROUTERS`, `SCENARIOS__MAX_ROUTERS` | `12`, `500` | Network sizes accepted |
| `SCENARIOS__MEAN_INTERFACE_LOAD` | `0.4` | Mean background load of the edge ports, above 0 and at most 1 |
| `SCENARIOS__RPF_OVERRIDES` | `false` | Offer the RPF override actions |
| `SCENARIOS__MASK_LOOKAHEAD` | `false` | Mask actions by trying them, which is slow |
| `MODEL__HIDDEN_SIZE` | `64` | Width of the embeddings |
| `MODEL__LAYERS` | `3` | Number of graph layers |
| `LEARNING__BATCH_SIZE` | `32` | Samples per update |
| `LEARNING__UPDATES_PER_STEP` | `1.0` | Updates of the network per action carried out in any session; `0.25` is one update every four actions |

## License

MIT + NO CLAUDE License (MITNC-1.0) — see [LICENSE](../LICENSE).
