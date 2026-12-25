# Training component: plan and status

The shared memory of the training work. It says what is decided, what is done and what comes next, so that any agent
can continue without the earlier conversation.

**Now:** planning finished, nothing implemented. **Next task:** T0.1.

## How to use this file

1. Take the first task in [Tasks](#tasks) that is `todo` and whose dependencies are `done`; set it to `doing`.
2. Do that task only. It is `done` when its "Done when" holds and the checks pass: skills `run-training-tests`,
   `check-training-code`, `format-training-code`.
3. In the same change, update the status, the **Now** line above, the [Log](#log), and whatever harness file or README
   section the task names.
4. If a decision turns out wrong, change it in [Decisions](#decisions) and say why in the log. Do not work around it.

Statuses: `todo`, `doing`, `done`, `blocked` (say on what).

## Goal

Train a graph neural network that improves multicast delivery by choosing simulator actions, on topologies of 12 to
500 routers **with background traffic**, using the simulator's REST API in its Docker container. The original target was
1024 routers; the owner limited it to 500 for now, because larger loaded networks need far more simulator memory (T6.3).

| Requirement | Where |
|---|---|
| Status file for agents | this file |
| GNN + RL algorithm, dependencies | D1–D4, T0.1, T3.* |
| REST API, simulator unchanged unless necessary | D8, T1.* |
| Suspend and resume, save and load the model | D6, T4.2 |
| Stored simulator data, reusable by new networks | D5, T2.*, T6.1 |
| PyTorch Geometric, CPU and CUDA | D1, T0.1, T3.3 |
| Harness and README kept current | each task's "Also update" |
| Hyperparameters from the environment, none in code | D7, T0.2 |
| Simple `uv` command with informative output | D9, T4.3 |
| Metrics in files, separate plotting script | D9, T5.1 |
| Topologies of 12–500 nodes for now, 1024 later | D8, T1.3, T5.3, T6.3 |

## Training machine

96 GB RAM and a GPU with 16 GB of memory. A cloud machine with about 512 GB RAM and 128 GB of GPU memory is available if
needed; the plan does not depend on it. Consider it only if T5.2 or T5.3 shows that memory or GPU speed is the limit. The
simulator runs on the CPU, so a larger GPU does not make collecting data faster.

## Facts measured on 2026-12-25

Image `mnetcast-simulator` with `--memory 2g` (1.5 GB heap), on a laptop with 8 cores, 7.6 GB RAM and no GPU. Few
samples per value: use them as orders of magnitude. RPF override actions are off unless stated.

| Routers | Links | Streams | Background load | Create session | Observe | Mask | Step (median / max) | Actions |
|---|---|---|---|---|---|---|---|---|
| 24 | 58 | 10 | 0.4 | 0.3 s | 5 ms | 5 ms | 19 / 33 ms | 889 with RPF |
| 117 | 322 | 100 | 0.4 | 0.7 s | 15 ms | 8 ms | 50 / 148 ms | 2,155 (13,041 with RPF) |
| 296 | 834 | 100 | 0.4 | 2.2 s | 19 ms | 20 ms | 84 / 790 ms | 56,838 with RPF |
| 529 | 1,451 | 100 | 0.4 | 7.1 s | 24 ms | 5 ms | 366 / 2,456 ms | 4,819 |
| 1,054 | 2,894 | 100 | 0 | 12.5 s | 39 ms | not timed | about 100 / 160 ms | 10,523 |
| 1,054 | – | 100 | 0.4 | **out of memory** | | | | |

- **Large loaded networks run out of memory.** The background traffic matrix has one demand per pair of edge routers,
  each with its whole path (`simulator/.../routing/TrafficMatrixRouting.kt`, `prepared`), so it grows faster than the
  square of the router count. The limit at a 1.5 GB heap is somewhere above 529 routers. See T6.3.
- **Out of memory looks like a dropped connection**, not a 500: the server catches `Exception`, not `Error`.
- **Lookahead masking is expensive:** 358 ms instead of 8 ms per mask at 117 routers.
- **Sizes are means.** `clusterCount 1, meanGalaxySize 12, meanClusterSize 1` gave 24 routers. The real count is known
  only after creating the session.
- **There is no reset endpoint**; going back to the start means creating the session again. Sessions never expire, so
  the client must delete them.
- **Observations lack the receivers' locations.** They do not change during a session and can be read once from
  `GET /session/streams/{id}`.
- **Python 3.15 does not work with PyTorch Geometric.** Its message passing fails there (`typing._eval_type` needs a
  new argument), also on `master`. PyG 2.8.1 also fails with torch 2.16, which removed `torch.jit.script`. Python 3.14
  + torch 2.15 + PyG 2.8.1 ran a heterogeneous GATv2 layer; it prints deprecation warnings.
- **Prototype of the network in D3 on the CPU**, at 1,054 routers with 10,500 actions and random inputs: 22 ms to score
  all actions and 36 ms to train on one sample (width 64, 3 layers, 280 k parameters); 58 ms and 109 ms (width 128,
  4 layers, 1.46 M parameters).

## Decisions

### D1. Python 3.14, torch 2.15, PyG 2.8

`requires-python = ">=3.14,<3.15"`, `torch>=2.15,<2.16`, `torch-geometric>=2.8.1,<2.9`, plus `numpy`, `httpx`,
`pydantic-settings`, `rich` and `matplotlib`. No compiled PyG extensions (`pyg-lib`, `torch-scatter`).

Plain `uv sync` installs the PyPI build of torch, which on Linux supports CUDA and also runs on a CPU. `--extra cpu`
picks the much smaller CPU build. Declare **both** extras, `cpu` and `cuda`, in `[tool.uv] conflicts`: with `cpu` alone,
uv silently gave the default install the CPU build too. This was checked with `uv lock` and dry-run syncs. Plain
`uv run` switches the environment back to the default build, so CPU-only users pass `--extra cpu` every time.

The device setting is `auto` (CUDA if available), `cpu` or `cuda`.

### D2. Double DQN, not PPO

The simulator is the bottleneck, and stored data must be able to train a new network. That needs an off-policy
algorithm. PPO learns only from data its current policy produced, so it would throw stored transitions away.

- Double DQN with a dueling head, n-step returns, a target network and Huber loss.
- Exploration: with probability ε, pick an action **type** uniformly, then an allowed action of that type. Picking
  uniformly among all actions would choose `MoveRendezvousPoint` most of the time, because most actions are of that type.
- Training on stored data only (T6.1) adds a conservative (CQL) penalty against overrating actions the data lacks.
- **Reward for learning:** `quality(s') − quality(s) − reconfiguration`, where quality is minus the other seven terms.
  An action then earns what it improved and `NoOp` earns 0, so the agent can learn to stop. The simulator's raw terms
  are stored, so this formula can change later without simulating again.
- **Reward weights** are the same for every session. Calibrating per session would change the meaning of the reward
  between topologies without the network seeing it. T1.4 calibrates a sample of sessions and takes the median. Every
  weight must be above 0 (the `efficiency` default is 0), or that term cannot be recovered from the stored data.
- Failure scenarios (switchover term) start off: each costs one more evaluation per step.

Fallback if learning is unstable in T5.2: discrete SAC on the same network and data.

### D3. Heterogeneous graph network that scores actions

The action count changes with the topology, so the network has no fixed output layer. It embeds the graph and scores
each allowed action from the embeddings of what the action touches. One model then fits every size.

- **Nodes:** routers (16 features + static ones such as degree), streams (15 features). The 12 global features are
  joined with pooled embeddings.
- **Edges, both directions:** router–router links (7 features), stream–router tree entries (fan-out), stream–source,
  stream–rendezvous point, stream–receiver (viewers).
- **Body:** per-type input encoders, then GATv2 layers with edge features, residual connections and LayerNorm.
- **Why few layers are enough:** large topologies are many hops wide, but a stream node connects its source, RP,
  tree and receivers directly, so information crosses a whole tree in two layers.
- **Heads:** one small MLP per action type over the stream and router embeddings, the action's argument and the global
  embedding. `MoveRendezvousPoint` also gets routing distances (source to RP, RP to receivers), computed once per
  topology from the link metrics.
- **Start with** width 64 and 3 layers; compare with width 128 and 4 layers in T5.2.
- **Batches** are limited by total nodes and edges, not by graph count, so large graphs do not exhaust memory. The loss
  scores only the taken action; scoring all actions is needed only without gradients, for the target.

### D4. Start without RPF overrides and without lookahead

RPF overrides make up most of the action space (13,041 actions instead of 2,155 at 117 routers) and can create loops
that only the slow lookahead mask catches. The other levers remain: source tree, RP moves, Bidir, MoFRR and SPT
thresholds. T6.2 revisits this.

### D5. Data store: JSON for facts, `.npz` for arrays

```
training/data/                         (ignored by Git)
  scenarios/<scenario-id>/
    scenario.json                      request, sizes, reward weights, simulator settings, schema version
    static.npz                         links, static features, receivers, action table
  episodes/<scenario-id>/<episode-id>/
    episode.json                       policy, model version, seed, length, truncated or not, feature names
    steps.npz                          observations, packed masks, actions, all reward terms, metrics
```

- The scenario id is a hash of the create request, so static data is stored once per scenario.
- **Raw** observations are stored, not model inputs. A new architecture can derive other inputs from them.
- Arrays are `.npz` because one observation is up to 0.47 MB of JSON and is read many times during training. Everything
  a person wants to read is JSON.
- Columns are matched by feature name, so added simulator features do not break old data; a missing one is an error.
- An episode is written to a temporary directory and renamed, so an interrupted write never leaves a broken episode.
- Do not create `.csv` or `.bin` files or `testdata/` directories: some agents may not read them.

### D6. Suspend and resume

- **Ctrl+C** (or SIGTERM) finishes the current step, saves the open episode as truncated, writes a checkpoint, deletes
  the simulator sessions and prints the resume command. A second Ctrl+C stops at once; the last periodic checkpoint
  remains. `uv run` may deliver one key press twice, so signals within a short interval count as one.
- A checkpoint holds the online and target networks, optimizer, random states, counters, exploration and curriculum
  position, the list of episodes in the replay buffer and all settings. It is written atomically and loads with
  `weights_only=True`.
- Resuming starts new episodes; the simulator cannot restore a session in the middle.
- `model.pt` holds only weights, architecture settings and feature names, for evaluation and fine-tuning.

### D7. Settings

All defaults live in one committed file, `src/mnetcast_training/defaults.toml`. The settings classes have no default
values, so a missing one fails at startup. Environment variables override it, e.g.
`MNETCAST_TRAINING_MODEL__HIDDEN_SIZE=128`, and a `.env` file may hold them. The simulator ignores variables with this
prefix. Each run saves the settings it used. Resuming keeps the saved ones, and changing the architecture needs a new run.

### D8. Scenarios and the simulator

- A scenario is a create request with explicit seeds. The sampler draws the size log-uniformly, creates the session and
  rejects results outside 12–500 routers (both limits are settings). Real sizes are kept in a catalogue, so nothing is sampled twice.
- Every scenario has background traffic (`meanInterfaceLoad` above 0; the value is a setting).
- Three seed sets that never mix: training, validation and test.
- Curriculum: start small and allow larger networks as training goes on; small ones stay in the mix.
- Several sessions are stepped in parallel by a thread pool (setting, start with 2); the simulator already
  parallelises each evaluation.
- Simulator changes need a measured reason. Two candidates: less memory for the background matrix (T6.3), and
  `POST /session/reset` if creating sessions takes a large share of the time (T5.2). `SimulationSession` already
  keeps the initial state.

### D9. Commands, output and metrics

```shell
uv run training train                 # start a run
uv run training resume [RUN]          # continue the last run, or the named one
uv run training collect               # only fill the data store
uv run training pretrain              # train on stored data, without the simulator
uv run training evaluate [RUN]        # compare a model with the baselines
uv run training-plot [RUN]            # draw the metrics (separate script)
```

- `training/runs/<run>/` (ignored by Git) holds `settings.json`, `metrics.jsonl`, `train.log`, `checkpoints/`,
  `model.pt` and `plots/`.
- The console shows the device, step, episode, topology size, ε, loss, mean Q, reward, improvement since the start of
  the episode, simulator and learner speed, share of time spent waiting for the simulator, and time to the next
  checkpoint.
- **There is no accuracy in RL.** The counterparts plotted are TD loss, mean Q, episode improvement, the action type
  mix, and the validation **win rate** and improvement compared with the baselines, per size group.
- **Baselines:** `NoOp`, a random allowed action, and greedy search, which tries K actions with `"commit": false` and
  takes the best.

## Module layout

`training/src/mnetcast_training/`: `cli.py`, `settings.py`, `defaults.toml`, `simulator/` (client, response models,
scenarios), `store/` (writer, reader, replay buffer), `graph/` (observation to `HeteroData`, action table), `model/`
(network, action heads), `rl/` (agent, loss, exploration, baselines), `run/` (trainer, checkpoint, signals, metrics,
console), `plot.py`.

## Tasks

| Id | Task | Needs | Status |
|---|---|---|---|
| T0.1 | Python 3.14 and dependencies | – | todo |
| T0.2 | Settings | T0.1 | todo |
| T1.1 | Simulator client | T0.2 | todo |
| T1.2 | Session wrapper | T1.1 | todo |
| T1.3 | Scenario sampler | T1.2 | todo |
| T1.4 | Reward weights | T1.3 | todo |
| T2.1 | Data store | T1.2 | todo |
| T2.2 | `collect` command and baselines | T1.3, T1.4, T2.1 | todo |
| T3.1 | Graph building | T2.1 | todo |
| T3.2 | Network | T3.1 | todo |
| T3.3 | Device handling and batching | T3.2 | todo |
| T4.1 | DQN learner and replay buffer | T3.3 | todo |
| T4.2 | Trainer, checkpoints, suspend and resume | T4.1, T2.2 | todo |
| T4.3 | CLI and console output | T4.2 | todo |
| T5.1 | Metrics and plots | T4.3 | todo |
| T5.2 | Evaluation and first real run on small networks | T5.1 | todo |
| T5.3 | Networks up to 500 routers | T5.2 | todo |
| T6.1 | Training on stored data and fine-tuning | T5.2 | todo |
| T6.2 | RPF overrides and failure scenarios (optional) | T5.3 | todo |
| T6.3 | Networks up to 1024 routers | T5.3 | blocked (owner's decision) |

**T0.1 Python 3.14 and dependencies.** Change `.python-version`, `pyproject.toml` (also Ruff's `target-version` and
Pyright's `pythonVersion`) and `uv.lock` as in D1. Ignore `training/data/`, `training/runs/` and `training/.env` in Git.
*Done when* a test runs a GATv2 layer on a small `HeteroData`, and `uv sync --dry-run` shows the CPU build with
`--extra cpu` and the CUDA-capable one without it.
*Also update:* `instructions/training.md`, README (Python version, CPU install), skill `run-training`.

**T0.2 Settings.** `settings.py` and `defaults.toml` as in D7.
*Done when* tests cover an override, an invalid value and a missing default.
*Also update:* rule "no hyperparameters in code" in `instructions/training.md`; README settings table.

**T1.1 Simulator client.** Typed calls for every endpoint in D8 and D9, with timeouts and connection reuse. Retry only
calls that change nothing. A committed `step` is never retried blindly: compare the session's version first. A dropped
connection during a create is reported as probably out of memory.
*Done when* unit tests pass against a fake server and an opt-in test passes against the container.
*Also update:* new skill `run-simulator-container`; "Simulator integration" in `instructions/training.md`.

**T1.2 Session wrapper.** Create, read static data (topology, actions, receivers), observe, mask, step, and always
delete the session, also after an error. Ids are kept in a file so that a crashed run's sessions are deleted at the next
start; sessions of others are never touched.
*Done when* `GET /sessions` is empty after a normal, a failed and a killed-then-restarted run.

**T1.3 Scenario sampler.** Sizes, seed sets and catalogue as in D8. Stream count grows with size (setting).
*Done when* a sample of scenarios covers every size group within 12–500, all with background traffic, and the same seed gives the same scenario.

**T1.4 Reward weights.** Calibrate a sample of sessions per size group, compare the weights and put the medians in
`defaults.toml`.
*Done when* the values and their spread between sizes are in the log. If the spread is large, reconsider D2.

**T2.1 Data store.** Writer and reader as in D5.
*Done when* tests cover a round trip, an interrupted write, an added feature and a missing feature.

**T2.2 `collect` command and baselines.** Run the baseline policies and store their episodes.
*Done when* a small mixed-size data set is collected, and its size on disk per step and size group is in the log.
*Also update:* new skill `collect-training-data`.

**T3.1 Graph building.** Stored or live observation to `HeteroData` (D3), plus the action table with type, stream,
router and argument per action.
*Done when* tests on a hand-made network check every edge type, the `-1` indices for "no RP", and the action order
against `GET /session/actions`.

**T3.2 Network.** As in D3.
*Done when* tests show that one model handles 12 and 500 routers, that masked actions are never chosen, that
renumbering routers only renumbers the scores, and that gradients reach every parameter.

**T3.3 Device handling and batching.** `auto`, `cpu` and `cuda`, and batches limited by size.
*Done when* batched and single scores agree. CUDA tests skip without a GPU; say in the log whether they were ever run.

**T4.1 DQN learner and replay buffer.** As in D2. The buffer reads from the data store.
*Done when* tests check n-step returns and double-DQN targets by hand-calculated values, and the learner overfits a
small stored data set.

**T4.2 Trainer, checkpoints, suspend and resume.** As in D6.
*Done when* a test shows that training on stored data for N updates equals N/2, save, load, N/2 on the CPU, and a real
Ctrl+C under `uv run` followed by `resume` continues the counters without leaving sessions behind.
*Also update:* new skill `resume-training`.

**T4.3 CLI and console output.** Commands and output of D9, with clear messages when the simulator is not running or no
run exists.
*Done when* `uv run training train` works on a fresh checkout with only the container started.
*Also update:* skills `run-training` and `run-training-tests` (both mention the placeholder), `training/AGENTS.md`, the
"Status" rule in `instructions/training.md`, README tutorial.

**T5.1 Metrics and plots.** `metrics.jsonl` and `training-plot`, which works during a run and needs no simulator.
*Done when* it draws the metrics in D9 from a real run, including one that was resumed.
*Also update:* new skill `plot-training-metrics`; README.

**T5.2 Evaluation and first real run.** `evaluate` on the validation seeds, then training on 12–128 routers. Compare both
network sizes in D3. Measure the share of time spent creating sessions.
*Done when* the model beats `NoOp` and random on validation scenarios, and its result against greedy search is in the
log, whatever it is. If it does not, find out why before T5.3.
*Also update:* new agent `.opencode/agents/training-analyst.md`, which reads a run's metrics and explains problems.

**T5.3 Networks up to 500 routers.** Extend the curriculum from 128 to 500 routers. First, on the training machine, set
the container's heap (`JAVA_TOOL_OPTIONS=-Xmx…`), the number of parallel sessions and the batch limits: one session with
529 routers and background load worked in a 1.5 GB heap, but several at once have not been measured. No simulator change
is expected.
*Done when* validation covers every size group up to 500, reported separately, with the test seeds used once at the end,
and the chosen heap, session count and peak GPU memory are in the log.
*Also update:* skill `run-simulator-container` and README with the recommended heap.

**T6.1 Training on stored data and fine-tuning.** `pretrain` with the CQL penalty, and starting a run from a `model.pt`.
*Done when* a network of a different width learns from the existing store with the simulator stopped, and the log
compares it with training from scratch.

**T6.2 RPF overrides and failure scenarios (optional).** Only if T5.3 leaves room for improvement.

**T6.3 Networks up to 1024 routers.** Start only when the owner asks for it. Measure the heap that 700 and 1024 routers
with background load need on the training machine. If it fits, raise the size limit. If not, choose between the cloud
machine and a more compact background matrix in the simulator (needs an identical result fingerprint and `run-benchmark`
before and after). Check first how well the model trained on up to 500 routers does on larger networks.

## Open questions for the owner

None.

## Log

- **2026-12-25** Plan written. Simulator API reviewed and measured, dependency versions checked, network prototype timed.
  The prototypes were temporary; no code was added.
- **2026-12-25** Owner's decisions: background traffic stays on, so networks are limited to 500 routers for now. Training
  machine: 96 GB RAM, 16 GB GPU memory; cloud optional. 1024 routers moved to T6.3.
