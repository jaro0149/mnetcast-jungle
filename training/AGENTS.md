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
interfaces in `api.py`; `graph/`, `model/` and `run/` have no interfaces.

| Package | Role |
|---|---|
| `simulator/` | The only access to the simulator, over its REST API: `SessionProvider`, `ScenarioProvider`, `NetworkSession` |
| `store/` | Scenarios and episodes on disk, to train any later network on: `DataStore`, `EpisodeRecorder` |
| `rl/` | What chooses actions, what they earn, and learning from it: `Policy` and the baselines, `ExploringAgent`, `ReplayBuffer`, `DqnLearner` |
| `run/` | Training runs with checkpoints: `start_run`, `resume_run`; inside, `Trainer` steps the sessions |
| `graph/` | States as graphs for the neural network, and actions by the nodes they touch: `GraphBuilder`, `ActionTable`, `ModelInput`, `batches` |
| `model/` | The neural network that scores actions, for networks of any size: `ActionValueNetwork`; `save_model` and `load_model` |

## Modules

| Module | Role |
|---|---|
| `settings.py` | Every tunable value, checked at startup; environment variables override the defaults in `defaults.toml` |
| `engine.py` | `TrainingEngine`: the simulator client, sessions and scenario sampler, opened and closed together; with `training=True` also the state and the stop signal of a run |
| `state.py` | `TrainingState`: what a run has learned and counted, which is what a checkpoint keeps |
| `signals.py` | `StopSignal`: Ctrl+C and SIGTERM as a request to stop |
| `device.py` | `choose_device`: the CPU or the GPU, by the setting `DEVICE` |
| `calibration.py` | `training calibrate`: derives the reward weights |
| `collection.py` | `training collect`: fills the data store with episodes of the baselines |
| `files.py` | `write_atomically`: files that appear only when they are complete |
| `cli.py` | The console command `training`; without a command it prints the help and exits with an error |
