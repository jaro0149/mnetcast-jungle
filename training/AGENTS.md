# Training

Python component for developing reinforcement-learning agents against the multicast network simulator. It can collect
data, score actions with a neural network and train that network on stored data, but no command trains it yet. `README.md` in this directory covers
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
interfaces in `api.py`; `graph/` and `model/` have only classes.

| Package | Role |
|---|---|
| `simulator/` | The only access to the simulator, over its REST API: `SessionProvider`, `ScenarioProvider`, `NetworkSession` |
| `store/` | Scenarios and episodes on disk, to train any later network on: `DataStore`, `EpisodeRecorder` |
| `rl/` | What chooses actions, what they earn, and learning from it: `Policy` and the baselines, `ReplayBuffer`, `DqnLearner` |
| `graph/` | States as graphs for the neural network, and actions by the nodes they touch: `GraphBuilder`, `ActionTable`, `ModelInput`, `batches` |
| `model/` | The neural network that scores actions, for networks of any size: `ActionValueNetwork` |

## Modules

| Module | Role |
|---|---|
| `settings.py` | Every tunable value, checked at startup; environment variables override the defaults in `defaults.toml` |
| `engine.py` | `TrainingEngine`: the simulator client, sessions and scenario sampler of one run, opened and closed together |
| `device.py` | `choose_device`: the CPU or the GPU, by the setting `DEVICE` |
| `calibration.py` | `training calibrate`: derives the reward weights |
| `collection.py` | `training collect`: fills the data store with episodes of the baselines |
| `cli.py` | The console command `training`; without arguments it only prints a placeholder |
