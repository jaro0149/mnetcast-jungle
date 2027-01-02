# Training

This Python package trains reinforcement-learning agents using the
[simulator](../simulator/README.md). It is one component of [mnetcast-jungle](../README.md).
It lets a neural network act in the simulator over its [REST API](../simulator/README.md#rest-api) and trains it with what
happens there, see [Training runs](#training-runs). To try it, follow [First training run](#first-training-run).

Paths here are relative to this directory, `training/`, and commands are run from it.

## First training run

You need Linux or macOS, Docker and `uv`. A GPU is used if there is one.

1. Start the simulator, from the root of the repository. 1 GB of heap is enough for networks of about 120 routers; give it more for a full
   run, such as `-Xmx48g` for networks of up to 500:

   ```shell
   docker build -t mnetcast-simulator simulator
   docker run --rm -d --name mnetcast-simulator -p 127.0.0.1:8080:8080 -e JAVA_TOOL_OPTIONS=-Xmx8g mnetcast-simulator
   ```

2. Start training, from `training/`. The first time, this also installs Python and the packages. Networks have up to 64 routers at first and grow later:

   ```shell
   uv run training train
   ```

   It shows what it works with, and then a line per episode:

   ```
   Run 20270101-081823-607668 started
     device:    cuda (NVIDIA GeForce RTX 5080 Laptop GPU)
     simulator: http://127.0.0.1:8080/, 8 sessions
     networks:  12 to 500 routers, small ones first
     steps:     0 of 200000, updates begin after 1000
     files:     runs/20270101-081823-607668
   ...
   step 1540, episode 73, update 532: 19 routers, reward -9.04, improvement -0.24, exploration 0.97, loss 0.416, mean score -0.04
   ⠋ ━━━━━━━━━━━━━━━━ 1540/200000 steps, 12.8 steps/s, 12.2 updates/s, 1% waiting for the simulator, checkpoint in 0:09:48, about 4:18:09 left
   ```

3. Press Ctrl+C once. The run is suspended, and the command that continues it is printed:

   ```shell
   uv run training resume
   ```

4. Stop the simulator with `docker stop mnetcast-simulator`.

To see whether the network has become better than simple policies, use `uv run training evaluate`, see [Evaluation](#evaluation). To see how the run does,
also while it works, draw it with `uv run training-plot`, see [Metrics and plots](#metrics-and-plots).

[Training runs](#training-runs) explains the output, the files and what happens inside. If something is missing, such as the simulator, the command says so.

## Setup and checks

Python 3.14 is pinned in `.python-version`, because PyTorch Geometric does not work with 3.15 yet. Install `uv`, then run:

```shell
uv sync --locked                                                # install runtime dependencies from the lockfile
uv run training --help                                          # list the commands
uv sync --locked --group dev                                    # optionally install development tools
uv run --group dev pytest                                       # run the unit tests
uv run --group dev pytest -m component                          # run the tests against the real simulator; needs Docker
uv run --group dev ruff check .                                 # lint the code
uv run --group dev pyright                                      # check types
uv run --group dev ruff format .                                # format the code
uv run --group dev pytest --cov=mnetcast_training --cov-report=term-missing # run unit tests with coverage and show missing lines
```

The `dev` group (pytest, Ruff, Pyright and pytest-cov) is optional and is excluded from ordinary `uv sync` and `uv run`
commands. Include it explicitly with `--group dev` for each test or quality-check command; plain uv commands may remove
the development tools from an environment where they were previously installed.

Unit tests are in `tests/unit/`, component tests in `tests/component/`. The component tests build the simulator's image from the current sources, start it in a container with
[Testcontainers](https://testcontainers-python.readthedocs.io) and remove it afterwards.

**CPU or GPU.** The default install contains PyTorch with CUDA (about 5.5 GB on Linux); it also runs without a GPU. For the
much smaller CPU build (about 1 GB), add `--extra cpu` to **every** `uv sync` and `uv run`, because a command without it
switches the environment back to the default build:

```shell
uv sync --locked --extra cpu
uv run --extra cpu training train
```

## Settings

Every default is in [defaults.toml](src/mnetcast_training/defaults.toml). Environment variables override it, and
a `.env` file may hold them; the environment wins over that file. The names start with `MNETCAST_TRAINING_`, and two
underscores separate a section from its value:

```shell
MNETCAST_TRAINING_MODEL__HIDDEN_SIZE=128 uv run training train
```

A missing or invalid value and a misspelled name are errors that name the setting. All commands read the settings.
The simulator ignores these variables.

| Variable, after `MNETCAST_TRAINING_` | Default | What it sets |
|---|---|---|
| `DEVICE` | `auto` | Where the network runs: `auto` (CUDA if available), `cpu` or `cuda` |
| `PATHS__DATA` | `data` | Directory of stored scenarios and episodes, relative to the working directory |
| `PATHS__RUNS` | `runs` | Directory of the runs: settings, metrics, checkpoints and plots |
| `SIMULATOR__URL` | `http://127.0.0.1:8080` | Address of the simulator, without the API path |
| `SIMULATOR__PARALLEL_SESSIONS` | `8` | Sessions stepped at the same time |
| `SIMULATOR__CONNECT_TIMEOUT_SECONDS` | `5.0` | Longest wait for a connection |
| `SIMULATOR__REQUEST_TIMEOUT_SECONDS` | `60.0` | Longest wait for an answer |
| `SIMULATOR__CREATE_TIMEOUT_SECONDS` | `300.0` | Longest wait for creating or calibrating a session |
| `SIMULATOR__RETRIES` | `3` | How often a call that may be repeated is repeated after a failure |
| `SIMULATOR__RETRY_DELAY_SECONDS` | `0.5` | Wait before each repetition |
| `SIMULATOR__FORGET_SESSION_AFTER_SECONDS` | `86400.0` | How long later runs look for a session that was asked for and never seen; keep it much longer than a create takes |
| `SCENARIOS__MIN_ROUTERS`, `SCENARIOS__MAX_ROUTERS` | `12`, `500` | Network sizes accepted |
| `SCENARIOS__MAX_ATTEMPTS` | `64` | Maximum candidate requests per sampled scenario |
| `SCENARIOS__MEAN_INTERFACE_LOAD` | `0.4` | Mean background load of the edge ports, above 0 and at most 1 |
| `SCENARIOS__STREAMS_PER_ROUTER` | `0.4` | Multicast streams per target router, rounded with a minimum of one |
| `SCENARIOS__MEAN_STREAM_BANDWIDTH_BPS` | `20000000` | Mean multicast stream bandwidth in bit/s |
| `SCENARIOS__MEAN_SUBSCRIBERS_PER_STREAM` | `6.0` | Mean receiver count target per stream |
| `SCENARIOS__MEAN_REPLICATION_POINTS_PER_STREAM` | `2.0` | Mean replication-point target per stream |
| `SCENARIOS__RPF_OVERRIDES` | `true` | Offer the RPF override actions |
| `SCENARIOS__RPF_OVERRIDES_BEHIND_LOSS_ONLY` | `true` | Allow RPF overrides only directly behind overloaded links, and only without cutting receivers off |
| `SCENARIOS__MASK_LOOKAHEAD` | `false` | Mask actions by trying them, which is slow |
| `REWARD__LOSS` | `1080.0` | Reward weight per unit of the viewer-weighted loss rate |
| `REWARD__DELAY` | `405.0` | Reward weight per delay budget of delay above the budget |
| `REWARD__JITTER` | `824.0` | Reward weight per delay budget of jitter |
| `REWARD__EFFICIENCY` | `0.684` | Reward weight per Gbit/s of multicast traffic on links |
| `REWARD__HEADROOM` | `21.5` | Reward weight per unit of the highest utilization above the simulator's threshold |
| `REWARD__RECONFIGURATION` | `0.0024` | Reward weight per router that an action changes |
| `REWARD__PROTECTION` | `7.26` | Reward weight per share of viewers that a single failure would cut off |
| `REWARD__SWITCHOVER` | `1.0` | Reward weight of the time right after a failure; unused without failure scenarios |
| `CALIBRATION__NETWORKS_PER_GROUP` | `48` | Networks that `training calibrate` measures in each size group |
| `CALIBRATION__GROUP_BOUNDARIES` | `[32, 64, 128, 256]` | Router counts at which a new size group starts |
| `CALIBRATION__MAX_NETWORKS` | `1000` | Most networks sampled to fill the groups |
| `CALIBRATION__WALKS`, `CALIBRATION__WALK_LENGTH`, `CALIBRATION__ACTIONS_PER_STATE` | `4`, `5`, `6` | Random walks per network, states per walk and actions sampled per state |
| `CALIBRATION__MIN_CHANGE` | `1e-6` | Smallest typical change, at weight 1, that a term is calibrated on |
| `CALIBRATION__SHARES__LOSS`, `…__DELAY`, `…__JITTER`, `…__EFFICIENCY` | `0.4`, `0.15`, `0.05`, `0.1` | How much a typical action should change the reward through each term |
| `CALIBRATION__SHARES__HEADROOM`, `…__RECONFIGURATION`, `…__PROTECTION` | `0.1`, `0.05`, `0.1` | The same for the other terms |
| `COLLECTION__NETWORKS` | `40` | New networks that one `training collect` adds |
| `COLLECTION__STEPS_PER_EPISODE` | `20` | Actions per collected episode |
| `COLLECTION__GREEDY_TRIES` | `16` | Different actions that the greedy policy tries in every state |
| `EVALUATION__NETWORKS` | `100` | Validation networks in every evaluation |
| `EVALUATION__STEPS_PER_EPISODE` | `20` | Actions of every policy on each of them |
| `EVALUATION__GREEDY_TRIES` | `16` | Different actions that the greedy policy tries in every state |
| `EVALUATION__EVERY_STEPS` | `10000` | Actions between the evaluations that a run does itself; `0` turns them off |
| `EVALUATION__MIN_ADVANTAGE` | `0.03` | What the model must expect to gain over doing nothing, in units of the reward; otherwise it does nothing. `0` always takes the best score |
| `EVALUATION__PATIENCE` | `0` | Evaluations in a row without a new best result after which a run ends early; `0` never ends it |
| `MODEL__HIDDEN_SIZE` | `64` | Width of the embeddings |
| `MODEL__LAYERS` | `3` | Number of graph layers |
| `MODEL__ATTENTION_HEADS` | `4` | Attention heads per edge type; they share the width, which must be a multiple |
| `MODEL__SCORE_UNIT` | `1.0` | Reward above which the scores are compressed (see [Learning](#learning)); a smaller one makes small rewards count more in training |
| `LEARNING__BATCH_SIZE` | `32` | Samples per update |
| `LEARNING__MAX_BATCH_ELEMENTS` | `1000000` | Most nodes, edges and actions that the network reads at once; lower it if the GPU runs out of memory |
| `LEARNING__UPDATES_PER_STEP` | `0.25` | Updates of the network per action carried out in any session; `0.25` is one update every four actions |
| `LEARNING__REPLAY_CAPACITY` | `100000` | Actions kept to learn from; the oldest episodes are dropped |
| `LEARNING__DISCOUNT` | `0.8` | How much a reward counts if it comes one action later |
| `LEARNING__RETURN_STEPS` | `3` | Actions whose rewards are added up before the network's own estimate |
| `LEARNING__LEARNING_RATE` | `3e-4` | Step size of the optimizer |
| `LEARNING__HUBER_DELTA` | `1.0` | Error of a score, on the compressed scale of [Learning](#learning), above which the loss grows only linearly |
| `LEARNING__MAX_GRADIENT_NORM` | `10.0` | Length that the gradient of an update is cut to |
| `LEARNING__TARGET_RATE` | `0.005` | How far the target network moves towards the trained one after every update |

| `EXPLORATION__FIRST_RATE`, `EXPLORATION__LAST_RATE` | `1.0`, `0.1` | Share of random actions at the start of a run and after the decay |
| `EXPLORATION__DECAY_STEPS` | `30000` | Actions until the share has fallen, evenly, from the first to the last |
| `CURRICULUM__FIRST_MAX_ROUTERS` | `64` | Largest network at the start of a run, kept within the `SCENARIOS__*` limits |
| `CURRICULUM__GROWTH_STEPS` | `100000` | Actions until networks up to `SCENARIOS__MAX_ROUTERS` are allowed |
| `RUN__SEED` | `1` | Seed of the first weights, the exploration and the samples |
| `RUN__STEPS` | `200000` | Actions, in all sessions together, after which a run is finished |
| `RUN__STEPS_PER_EPISODE`, `RUN__EPISODES_PER_SESSION` | `20`, `1` | Actions per episode, and episodes on each network; more episodes save time for creating networks, fewer give more different ones |
| `RUN__WARMUP_STEPS` | `2000` | Actions before the first update |
| `RUN__CPU_THREADS` | `8` | Threads that PyTorch calculates with on the CPU |
| `RUN__CHECKPOINT_SECONDS`, `RUN__CHECKPOINTS_KEPT` | `600.0`, `3` | Time between checkpoints, and how many of the latest are kept |
| `RUN__SPEED_SECONDS` | `60.0` | Time over which the speed that the console shows is averaged |
| `RUN__REPEATED_SIGNAL_SECONDS` | `1.0` | Time after the first Ctrl+C in which another one counts as the same key press, because `uv run` may deliver it twice |
| `PLOT__POINTS` | `50` | Points per line that `training-plot` draws; fewer are smoother |

## Simulator client

Everything a use case needs is in `mnetcast_training.simulator`. The interfaces are in
[api.py](src/mnetcast_training/simulator/api.py), where their operations are described:

| Interface | Key operations | Implemented by |
|---|---|---|
| `ScenarioProvider` | `open(seed, split, max_routers=…)`: a new network | `ScenarioSampler` |
| `SessionProvider` | `open(request)`: a given network | `SimulatorSessions` |
| `NetworkSession` | `observe`, `mask`, `try_action`, `step`, `reset` | a session behind the REST API |

`TrainingEngine` puts the implementations together and offers both providers, as `engine.sampler` and `engine.sessions`.
It needs a running simulator, see [Docker image](../simulator/README.md#docker-image), and checks that it answers:

```python
from mnetcast_training.engine import TrainingEngine
from mnetcast_training.settings import load_settings
from mnetcast_training.simulator import CreateSessionRequest, StateRequest, TopologyRequest

request = CreateSessionRequest(
    topology=TopologyRequest(cluster_count=4, mean_galaxy_size=12, mean_cluster_size=2, seed=11),
    state=StateRequest(
        mean_interface_load=0.4,
        stream_count=100,
        mean_stream_bandwidth=20_000_000,
        mean_subscribers_per_stream=6,
        mean_replication_points_per_stream=2,
        seed=12,
    ),
)
with TrainingEngine(load_settings()) as engine:
    with engine.sessions.open(request) as session:  # reads the topology, the actions and the receivers once
        for _ in range(2):  # episodes
            allowed = session.mask().mask
            print(session.step(allowed.index(True)).reward.total)
            session.reset()
```

**No session is left behind.** Sessions never expire in the simulator, so each run writes the unique names of its sessions
to a file in `runs/.sessions/` before it creates them. A session is deleted at the end of its block, also after an error.
If the run is killed, the next run finds its file and deletes the sessions, even one that was still being created. Sessions
of runs that are still working, and of other programs, are not touched. This needs Linux or macOS, because it uses file
locks.

Failures are subclasses of `SimulatorError`. After a failure without an answer, the client repeats only calls that change
nothing, `reset`, and steps that the session's version shows were not carried out.

## Scenario sampler

`ScenarioSampler` draws a target size log-uniformly, scales streams with that target, and creates a session with
background traffic. The simulator samples the actual size; the sampler records it and rejects sizes outside the configured
range. `max_routers` optionally narrows the target range and accepted sizes for a curriculum, without removing small networks.
Attempts are bounded by `SCENARIOS__MAX_ATTEMPTS`.

Every request also carries the reward weights of the `REWARD__*` settings, all above 0, so that a reward means the same in
every session. They were calibrated for the default traffic, except delay, which is set relative to loss; after changing
the `SCENARIOS__*` traffic, [calibrate them again](#reward-weights).
They are not part of the request's identity: a network stays the same scenario when they change.

Pass a `ScenarioSplit` member for `split`, such as `ScenarioSplit.TRAINING`; strings are not accepted by the sampler. In
`open(seed, split, *, max_routers=None)`, the `*` makes `max_routers` keyword-only: spelling out `max_routers=128`
avoids an ambiguous positional argument and leaves future options from silently changing the meaning of existing calls.

`TrainingEngine` brings together the configured simulator client, session manager, scenario catalogue and sampler. Its
resources are available only inside the context; leaving it closes sessions before the client. The catalogue is stored at
`PATHS__DATA/scenario-catalogue.jsonl`. Code that needs different resource ownership, such as the calibration, imports the implementations
from their modules and puts them together itself.

For a training run, `TrainingEngine(settings, training=True)` also prepares `engine.state`, which is a new network with everything
that trains it, and takes Ctrl+C or SIGTERM as a request to stop, which `engine.stop_requested` shows. Without it, Ctrl+C
interrupts the program as usual.

```python
from mnetcast_training.engine import TrainingEngine
from mnetcast_training.settings import load_settings
from mnetcast_training.simulator import ScenarioSplit

with TrainingEngine(load_settings()) as engine:
    with engine.sampler.open(42, ScenarioSplit.TRAINING, max_routers=128) as sampled:
        print(sampled.entry.actual_routers, sampled.session.info.streams)
    # Explicitly reuse a measured request; this is not a new sample.
    with engine.sessions.open(sampled.entry.request) as session:
        print(session.info.routers)
```

`training`, `validation` and `test` use disjoint partitions of the 48 seed bits used by the simulator's Java random
generator. The same caller seed, split, settings, curriculum ceiling and attempt produce the same request; a fresh
catalogue and identical simulator produce the same scenario. Sampled requests, their split, target, status and measured
router count are persisted in the lock-protected JSONL catalogue. Concurrent runs reserve a request before creating it,
so sampling never repeats it, even after a restart. Interrupted or failed requests remain recorded as pending or failed;
inspect the catalogue before intentionally retrying one. `catalogue.entries` exposes accepted and rejected requests for
reuse; neither the session's unique temporary name nor the reward weights are part of the request identity.
Catalogue records are frozen Pydantic models, validated when loaded and serialized to JSON when appended;
the persisted field names remain snake_case.

## Data store

`DataStore` keeps what the simulator answered, so that any later network can be trained on it without simulating again. A
**scenario** is a network with its traffic and actions; an **episode** is one sequence of actions on it, from its initial
state. Its operations are described in [api.py](src/mnetcast_training/store/api.py). `open_store` alone chooses the
implementation, today `DirectoryStore`, so another kind of store changes no code that uses one. `EpisodeRecorder`
carries out the actions and keeps everything seen on the way:

```python
from mnetcast_training.engine import TrainingEngine
from mnetcast_training.settings import load_settings
from mnetcast_training.store import EpisodeRecorder, open_store

settings = load_settings()
store = open_store(settings.paths.data)
with TrainingEngine(settings) as engine, engine.sampler.open(42, max_routers=64) as sampled:
    scenario_id = store.add_scenario(sampled.entry.request, sampled.session)
    recorder = EpisodeRecorder(sampled.session)
    for _ in range(3):
        recorder.step(recorder.mask.mask.index(True))  # recorder.observation is what a policy sees
    episode_id = store.add_episode(scenario_id, recorder.episode(policy="first", seed=0, truncated=True))

episode = store.episode(scenario_id, episode_id)
print(episode.routers.names, episode.rewards.select(["loss", "delay"]))
```

```
data/
  scenarios/<scenario-id>/scenario.json, static.npz              request, simulator settings; network, receivers, actions
  episodes/<scenario-id>/<episode-id>/episode.json, steps.npz    policy, length, column names; states, actions, penalties
```

- An episode has one state more than actions: action `i` leads from state `i` to state `i + 1`.
- **Penalties are stored without their weights**: the measured value, such as 0.02 for 2 % loss, not 0.02 × 1080 = 21.6.
  `DataStore` returns them unweighted; multiply by the current `REWARD__*` weights and negate the sum to get the reward. So
  a changed weight applies to old episodes too. The scenario id leaves the weights out for the same reason.
- **Columns are read by name** with `select`. Features that the simulator adds do not matter; a missing one is an error.
- Scenarios and episodes appear only when they are complete. A killed process can leave files in `data/.incomplete/`, which are
  never read; delete them while nothing is being written.
- The simulator's own `MNETCAST_*` settings also shape a network, but are not part of the request. If a stored scenario
  comes out differently after they changed, `add_scenario` refuses it; use another data directory then.

## Graphs

`mnetcast_training.graph` turns a state into the input of a graph neural network, a `HeteroData` of PyTorch Geometric. A
`GraphBuilder` serves one network and gives the same graph for a live state and for the stored one:

```python
from mnetcast_training.graph import EDGE_FEATURES, NODE_FEATURES, GraphBuilder
from mnetcast_training.settings import load_settings
from mnetcast_training.store import open_store

store = open_store(load_settings().paths.data)  # filled by "training collect"
scenario_id = store.scenario_ids[0]
episode = store.episode(scenario_id, store.episode_ids(scenario_id)[0])
builder = GraphBuilder(store.scenario(scenario_id).network)  # live: StaticNetwork.of(session)
graph = builder.from_episode(episode, 0)  # live: from_observation(session.observe())
print(graph["router"].x.shape, NODE_FEATURES["router"])
print({edge_type: graph[edge_type].edge_index.shape[1] for edge_type in EDGE_FEATURES})
```

| Part | What it is | Features |
|---|---|---|
| `router`, `stream` | the nodes, in the order of the observation | those of the simulator; a router also has its number of links |
| `router` → `router`: `link` | one edge per direction of a link | the link's features in this direction, then in the opposite one |
| `stream` → `router`: `tree` | the routers that forward the stream | the fan-out |
| `stream` → `router`: `source`, `rendezvous_point` | none where a stream has no rendezvous point | – |
| `stream` → `router`: `receiver` | one edge per receiver port | the viewers |
| `router` → `router`: `override_upstream`, `override_neighbor` | per RPF override in force, the router it leads to and the next one on the way; edge `i` of both is the same override | – |
| `global_x` | the network-wide features | those of the simulator |

All edges except links also lead back, as `reverse_tree` and so on. Features whose name starts with `log_` are on a logarithmic
scale, because their values span several orders of magnitude.

`builder.actions_in(graph, which)` describes actions in that state as an `ActionTable`, for a mask or for some of the
simulator's action indices. Most actions are not allowed in a given state, so pass the mask. Every row has:

- the simulator's index and the type, whose number is the same in every network;
- the rows of the stream and routers it touches (-1 for none), and its argument;
- for an action that chooses the root of a stream's tree (`MoveRendezvousPoint`, `UseSourceTree`), how far the root is from the source
  and from the receivers. Distances follow the routing metrics; 1 is the average between two routers of the network.

## Network

`mnetcast_training.model` has the neural network that scores actions, `ActionValueNetwork`. It has no fixed size of input or output,
so the same weights serve a topology of 12 routers and one of 500. [Neural network architecture](docs/neural-network.md) explains
how it works, with diagrams. To score the actions of stored states:

```python
import torch

from mnetcast_training.graph import GraphBuilder, ModelInput, batches
from mnetcast_training.model import ActionValueNetwork
from mnetcast_training.settings import load_settings
from mnetcast_training.store import open_store
from mnetcast_training.utils.device import choose_device

settings = load_settings()
store = open_store(settings.paths.data)  # filled by "training collect"
states = []
for scenario_id in store.scenario_ids[:3]:  # three different networks
    builder = GraphBuilder(store.scenario(scenario_id).network)  # serves only this network
    episode = store.episode(scenario_id, store.episode_ids(scenario_id)[0])
    for number in range(2):  # two states of each
        graph = builder.from_episode(episode, number)
        allowed = builder.actions_in(graph, torch.as_tensor(episode.mask(number)))
        states.append(ModelInput(graph, allowed))

device = choose_device(settings.device)
network = ActionValueNetwork(settings.model).to(device)  # random weights: it has learned nothing yet
for batch in batches(states, settings.learning.max_batch_elements):
    inputs = batch.to(device)
    rows = network.best_rows(*inputs)  # one per state, in the order of the states
    print(network(*inputs).shape, inputs.actions.index[rows])
```

A batch may join states of different networks; each action gets the same score as if its state were alone. The
simulator's index of an action means something only in the network of its state. A batch is limited by its number of
nodes, edges and actions and not of states, because a state of a large network needs far more memory than one of a small
network. Training with the default network needs about 3 KB for each of them, and twice the width and four layers about 7 KB. A state above
the limit gets a batch of its own.

1. **Layers.** Every router and stream starts with its own features. In each of the `MODEL__LAYERS` layers it adds what its neighbors
   in the graph know and what the edges to them are like, such as the loss of a link, and learns which of them to attend to. A stream is connected directly to its whole tree, so a few layers are enough.
2. **Summary.** The averages over all routers and streams, with the network-wide features, describe the whole state.
3. **Scores.** The summary gives the value of doing nothing. Each type of action has a small network of its own that adds
   the action's advantage over that, from the summary, the stream and routers it touches, its argument and its distances.

`save_model` keeps a network in a file with its architecture and the names of its features; `load_model` restores it from that
alone, and refuses a file whose features no longer match.

The score of an action does not depend on which others are scored with it. The network only sees the actions it is given, so
it never chooses one that is not allowed, as long as it gets the allowed ones.

## Collecting episodes

`training collect` fills the data store with new training networks. It needs a running simulator:

```shell
uv run training collect
```

On each network, every baseline policy acts for one episode, from the same initial state. They learn nothing; they provide
first data, and show what a trained model has to beat:

| Policy | Chooses |
|---|---|
| `noop` | nothing, ever |
| `random` | a random type of action, then a random allowed action of that type, because most actions move a rendezvous point |
| `greedy` | the best of `COLLECTION__GREEDY_TRIES` different actions, drawn like those of `random` and only tried; nothing if none pays |

At the end, the command prints what an episode of each policy improved on average, by network size. An action's
**improvement** is how much better the network became, in units of the reward, less the cost of the reconfiguration.

- Every run adds other networks: it continues with the seed after the highest known training seed.
- After Ctrl+C or a failure, complete episodes are kept and the sessions are deleted.
- The number of sessions at the same time is `SIMULATOR__PARALLEL_SESSIONS`.

## Learning

`mnetcast_training.rl` trains the network from stored episodes with double deep Q-learning:

```python
import numpy as np

from mnetcast_training.model import ActionValueNetwork
from mnetcast_training.rl import DqnLearner, ReplayBuffer
from mnetcast_training.settings import load_settings
from mnetcast_training.store import open_store
from mnetcast_training.utils.device import choose_device

settings = load_settings()
store = open_store(settings.paths.data)  # filled by "training collect"
buffer = ReplayBuffer(store, settings.learning, settings.reward)
for scenario_id in store.scenario_ids:
    for episode_id in store.episode_ids(scenario_id):
        buffer.add(scenario_id, episode_id)

network = ActionValueNetwork(settings.model).to(choose_device(settings.device))
learner = DqnLearner(network, settings.learning)
random = np.random.default_rng(1)
for _ in range(10):
    print(learner.update(buffer.sample(settings.learning.batch_size, random)))
```

1. **Sample.** The buffer draws a network and then one of the actions stored for it, so networks with many steps do not count more than others.
2. **Target.** The score of an action should be what it and the next actions earned (`LEARNING__RETURN_STEPS` together), plus the best
   score in the state after them. Each later step counts `LEARNING__DISCOUNT` times as much as the one before. If the policy ended the episode,
   nothing follows; if the episode was only cut off, its last state still counts.
3. **Two networks.** The trained network chooses that best action, and the *target network* rates it. One network alone would choose the action
   that it overrates most. The target network follows the trained one slowly, by `LEARNING__TARGET_RATE` per update.
4. **Compress.** Most actions change the reward by about 0.01, but a few by more than 100, and those few would decide nearly every update. The
   network therefore learns scores on a compressed scale, `sign(x) * log(1 + |x| / unit)`, with `MODEL__SCORE_UNIT` as the unit. With 1, 0.01 stays 0.01, and 100
   becomes 4.6. With 0.01 they become 0.7 and 9.2, so small differences count more. The order of actions stays the same. The rating in step 3 is converted back before it is added to what was earned. It is also limited to the
   penalties that are left in that state, because no action can earn more than a perfect network. Without this limit, a few scores grew without end.
5. **Update.** Errors above `LEARNING__HUBER_DELTA` count only linearly, and the gradient is cut to `LEARNING__MAX_GRADIENT_NORM`.

The reward weights are applied when the buffer reads an episode, so new weights also apply to old data. The buffer is in memory, and drops its
oldest episodes above `LEARNING__REPLAY_CAPACITY` actions. 100,000 take about 5 GB with networks like those of `training collect`.
`UpdateSchedule` says how many updates are due after actions in the simulator, for any `LEARNING__UPDATES_PER_STEP`.

## Training runs

`training train` lets the network act in new training networks and trains it at the same time. It needs a running simulator:

```shell
uv run training train            # start a run; Ctrl+C suspends it
uv run training resume           # continue the run started last
uv run training resume <run>     # continue another one
```

1. `SIMULATOR__PARALLEL_SESSIONS` networks are open at once. On each, `RUN__EPISODES_PER_SESSION` episodes start from the same initial
   state; then a new network takes its place. At first networks have up to `CURRICULUM__FIRST_MAX_ROUTERS` routers, and larger ones are added
   as the run goes on.
2. In every state, the action is the one with the best score, or a random one with the probability of the `EXPLORATION__*` settings. The
   states of all waiting sessions are scored together.
3. Every episode goes to the data store and from there to the replay buffer. After `RUN__WARMUP_STEPS` actions, every action earns
   `LEARNING__UPDATES_PER_STEP` updates. The sessions wait for them if they take longer than the simulator.

**Output.** Progress goes to stderr, and the last lines, which say how the run ended, to stdout. In a terminal, the speed is in a bar at the
bottom; otherwise it is at the end of each line. `train.log` gets every line, with the time.

| Shown | Meaning |
|---|---|
| `step`, `episode`, `update` | Actions, episodes and updates of the network so far, in all sessions together |
| `routers` | Size of the episode's network |
| `reward` | Of the state at the end of the episode: minus the sum of its penalties, so closer to 0 is better. 0 itself is out of reach, because carrying traffic already costs something. Compare it only on the same network |
| `improvement` | How much better the episode's actions made the reward, the cost of the changes included; above 0 is good |
| `exploration` | Share of random actions. While it is high, the improvement says little about the network |
| `loss` | Of the latest update: how far the scores were from their learning targets, on the compressed scale of [Learning](#learning). The targets are partly the network's own estimates, so a low loss alone does not prove that it learns |
| `mean score` | Of the latest update: how much improvement the network expects from an action and those after it, on average. If it keeps growing while `exploration` is low and `improvement` stays flat, the network overrates its actions |
| `steps/s`, `updates/s` | Speed over the last `RUN__SPEED_SECONDS` |
| `waiting for the simulator` | Share of that time in which training had nothing to do. If it is high, the simulator limits the speed, otherwise the updates do |
| `checkpoint in`, `left` | Time to the next checkpoint, and to the end of the run at the current speed; larger networks will be slower |

**Suspend.** Ctrl+C or SIGTERM lets every session finish its current step, stores the open episodes as far as they went, deletes the
sessions, writes a checkpoint and prints the command that resumes the run. If a network is just being created, this waits for it. A second Ctrl+C
stops at once: the run goes on from its last checkpoint, and the next command deletes the sessions. A failure of the simulator suspends the run too.

**Resume.** A checkpoint has both networks, the optimizer, the random numbers, the counters, the list of the episodes in the replay buffer and
the settings. Training on stored episodes goes on exactly as if it had not stopped, on the CPU bit by bit; the open networks are replaced by new ones. A
resumed run keeps all its settings, and the command names those that have another value now. The episodes themselves stay in the data
directory, so keep it.

```
runs/<run>/                    named after the time it was started (UTC)
  settings.json                the settings, to read
  checkpoints/step-<n>.pt      the latest checkpoints
  model.pt                     only the latest network, for `load_model`
  best.pt                      the network with the best evaluation of the run, likewise
  train.log                    what the command showed, with times
  metrics.jsonl                the numbers of every episode
  evaluations.jsonl            the results of all evaluations
  plots/metrics.png            what `training-plot` drew
```

One process at a time can work on a run.

### Evaluation

`training evaluate` shows whether a run has learned something useful. It lets the network of the run's latest checkpoint act on validation networks, which
training never uses, and compares it with the baseline policies. It needs a running simulator:

```shell
uv run training evaluate            # the run started last, which may still be working
uv run training evaluate <run>      # another one
uv run training evaluate --best     # its best network so far instead of the latest one
```

Every policy gets an episode of `EVALUATION__STEPS_PER_EPISODE` steps from the same initial state of each network. The model takes the
action with the best score, and never a random one. If it expects to gain less than `EVALUATION__MIN_ADVANTAGE` over doing nothing, it does nothing: such small
differences are mostly errors of the model, and every useless action costs something. The table has a row per size group:

| Column | Meaning |
|---|---|
| `random`, `greedy`, `model` | Improvement per episode: mean, and the median in parentheses. Look at both, because a few networks gain far more than the others. Doing nothing earns 0 |
| `vs noop`, `vs random`, `vs greedy` | Share of the networks on which the model was better / worse than this policy; the rest are draws |

`greedy` tries `EVALUATION__GREEDY_TRIES` actions in the simulator before every step, while the model tries none, so it is a strong opponent.

The validation networks depend on the current `SCENARIOS__*` settings and not on the run, so different runs are compared on the same ones. If a run was
trained with other limits, such as `SCENARIOS__MAX_ROUTERS=128`, set them here too. Compare only results with the same `EVALUATION__MIN_ADVANTAGE`. Results are added to `evaluations.jsonl` of the run, and
`training-plot` draws them. The episodes are not stored, so that they cannot be trained on.

**While it trains,** a run evaluates itself every `EVALUATION__EVERY_STEPS` steps and at its end, on the networks of its own settings.

Training pauses during an evaluation and continues after it. Every evaluation compares the model with three simple strategies that don't learn: doing nothing,
random actions and a greedy rule. Their results on the validation networks never change, so the program runs them once after a start or resume, remembers the
results and compares the model with them in every later evaluation too.

The sessions of the run stay open during an evaluation, so for that time the simulator has up to twice as many.
After each evaluation, the run prints a line and writes a checkpoint:

```
Evaluation at step 20003: median improvement +0.16 (random -0.40, greedy +0.72), mean +0.36, worst -14.23, better than noop on 59%; the best so far
```

- **The best network** is kept in `best.pt`, because later ones can be worse. It is the one with the highest **median** improvement: a few networks can change
  by hundreds and would decide the mean. Look at `worst` too, which the median hides.
- **How long to train:** until the median has stopped rising over several evaluations. `EVALUATION__PATIENCE=5` ends a run by itself after five in a row
  without a new best result, and it cannot be resumed then. Choose it so that the run gets well past the decay of the exploration and the growth of the networks.
- **Small differences are chance.** With 100 networks, a share such as 60 % is uncertain by about 10 points. The best of many evaluations also looks a little
  better than it is, because luck helps to be chosen.

### Metrics and plots

```shell
uv run training-plot            # draw the run started last
uv run training-plot <run>      # draw another one
```

The command draws the metrics into `runs/<run>/plots/metrics.png`, replaces the image that was there, and prints its path. It only reads files, so it
needs no simulator and works while the run does. Each point is the mean of the episodes in one of `PLOT__POINTS` equal parts of the run.

| Panel | What to look for |
|---|---|
| Improvement per episode | The actual result, by network size; 0 is doing nothing. It should rise as exploration falls. The scale is logarithmic away from 0, because a few networks gain far more than the others |
| Mean score | How much improvement the network expects from an action and those after it. If it keeps growing while exploration is low and the improvement stays flat, the network overrates its actions |
| Loss | How far the scores were from their learning targets. The targets are partly the network's own estimates, so a low loss alone does not prove that it learns. New, larger networks can raise it |
| Action types | What the network does, random actions included. A single type taking over is worth a look |
| Exploration | Share of random actions |
| Network size | Mean routers, which grow with the curriculum |
| Validation: won, Validation: improvement | The latest [evaluation](#evaluation) by network size, if there is one |
| Validation over time | All evaluations on the same networks as the latest one. When the line of the model has stopped rising, more training will hardly help |

`metrics.jsonl` has one JSON object per episode, with these values and more: reward, length, learning targets, gradient norm and speed. The fields are described in
`EpisodeMetrics` in [metrics.py](src/mnetcast_training/run/metrics.py). `loss`, `mean_score`, `mean_target` and `gradient_norm` are means over all updates since the
episode before, and `null` if there were none, which is usual because episodes end together. A run that goes on from a checkpoint first
removes the episodes after it, so each one is there once. Runs from before this file existed have metrics only from when they are resumed.

## Reward weights

`training calibrate` derives the `REWARD__*` weights from networks of every size. It needs a running simulator and takes
a few minutes with the default settings:

```shell
uv run training calibrate
```

It measures how much random allowed actions change each term of the reward, pools the changes of all networks (an action
without an effect counts as zero), and sets each weight to `share / typical change`. So a term's share says how much a
typical action should move the reward through it. There are two exceptions:

- **Delay** is the loss weight times the ratio of their shares. With its own calibrated weight, some actions that lose
  traffic in order to cut delay would be rewarded.
- **Switchover** keeps its configured weight, because the scenarios have no failures. So does a term that changes by less than
  `CALIBRATION__MIN_CHANGE`.

The command prints the weights that each size group alone would give, and a `[reward]` section for
[defaults.toml](src/mnetcast_training/defaults.toml); it changes no file. The same settings and simulator give the same
result. Expect weights to move by up to a factor of about 2 with other networks, because loss and headroom rarely change.
The measured networks are not added to the scenario catalogue.

## License

MIT + NO CLAUDE License (MITNC-1.0) — see [LICENSE](../LICENSE).
