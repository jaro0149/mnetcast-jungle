# Training

Python component for developing reinforcement-learning agents against the multicast network simulator. It can collect
data and train a neural network that scores actions, in runs that can be suspended and resumed. `README.md` in this directory covers
setup, settings and how to use each part.

## Layout

A Python package managed with uv, with this directory as the project root.

| Path | What it is |
|---|---|
| `src/mnetcast_training/` | Sources |
| `tests/unit/` | Unit tests (pytest) |
| `tests/component/` | Tests against the real simulator in a container |
| `typings/` | Type stubs for libraries without type information |
| `docs/neural-network.md` | The architecture of the neural network; keep it in step with `model/` and `graph/schema.py` |

## Packages

Import from the root of a package, not from the modules inside. `simulator/`, `store/` and `rl/` describe their
interfaces in `api.py`; the others have no interfaces. Only `utils/` exports nothing: import from its modules.

| Package | Role |
|---|---|
| `simulator/` | The only access to the simulator, over its REST API: `SessionProvider`, `ScenarioProvider`, `NetworkSession` |
| `store/` | Scenarios and episodes on disk, to train any later network on: `DataStore`, `EpisodeRecorder` |
| `rl/` | What chooses actions, what they earn, and learning from it: `Policy`, the baselines and `ModelPolicy`, `ExploringAgent`, `ReplayBuffer`, `DqnLearner` |
| `run/` | Training runs with checkpoints: `start_run`, `resume_run`, `evaluate_run` for the comparison with the baselines, and `load_metrics` for what they write down; inside, `Trainer` steps the sessions |
| `graph/` | States as graphs for the neural network, and actions by the nodes they touch: `GraphBuilder`, `ActionTable`, `ModelInput`, `batches` |
| `model/` | The neural network that scores actions, for networks of any size: `ActionValueNetwork`; `save_model` and `load_model` |
| `engine/` | `TrainingEngine`: the simulator client, sessions and scenario sampler, opened and closed together; with `training=True` also the stop signal and the `TrainingState` of a run, which is what a checkpoint keeps |
| `preparation/` | What is done before training: `calibrate_rewards` derives the reward weights, `collect_episodes` stores episodes of the baselines |
| `cli/` | The console command `training`: `main.py` has the parser, `display.py` what a run shows, `common.py` the explanation of errors, and the other modules the commands |
| `utils/` | Helpers that know nothing about networks or training: `choose_device`, `write_atomically`, `work_in_parallel`, `StopSignal` |

Imports go one way: `settings`, `utils`, `simulator`, `store`, `graph`, `model`, `rl`, `engine`, then `run` and `preparation`, then `cli`, then `plot.py`.
A package imports only from those before it.

## Modules

| Module | Role |
|---|---|
| `settings.py` | Every tunable value, checked at startup; environment variables override the defaults in `defaults.toml` |
| `plot.py` | The console command `training-plot`, which draws the metrics of a run from its files |
