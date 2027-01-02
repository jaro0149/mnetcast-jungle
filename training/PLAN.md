# Training component: plan and status

The shared memory of the training work. It says what is decided, what is done and what comes next, so that any agent
can continue without the earlier conversation.

**Now:** dependencies, settings, the simulator client, the scenario sampler, calibrated reward weights with the `training calibrate` command, the data store, `training collect` with the baseline policies, the graphs and action tables, the network that scores actions, batches limited by size, the choice of CPU or GPU, the replay buffer and the DQN learner, the `TrainingEngine` resource facade, and training runs with checkpoints that Ctrl+C suspends (`training train`, `training resume`), which show and log their progress and write metrics that `training-plot` draws, and `training evaluate`, which compares a run with the baselines on validation networks, are in place; a run also evaluates itself on the way and keeps its best network; Ruff exceptions remain only for intentional patterns. **Next task:** T5.3.

## How to use this file

1. Take the first task in [Tasks](#tasks) that is `todo` and whose dependencies are `done`; set it to `doing`.
2. Do that task only. It is `done` when its "Done when" holds and the checks pass: skills `run-training-tests`,
   `check-training-code`, `format-training-code`.
3. In the same change, update the status, the **Now** line above, the [Log](#log), and whatever harness file or README
   section the task names. README means `training/README.md` unless another is named.
4. If a decision turns out wrong, change it in [Decisions](#decisions) and say why in the log. Do not work around it.

Statuses: `todo`, `doing`, `done`, `blocked` (say on what).

## Goal

Train a graph neural network that improves multicast delivery by choosing simulator actions, on topologies of 12 to
500 routers **with background traffic**, using the simulator's REST API in its Docker container. The original target was
1024 routers; the owner limited it to 500 for now. The reason was simulator memory; on the current machine about 1,050
loaded routers fit, and time is the limit instead (T6.3).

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

Development and training both happen on this machine: Intel Core Ultra 9 275HX (24 cores, no hyper-threading), 96 GB RAM
(93 GiB usable), NVIDIA RTX 5080 Laptop with 16 GB of memory. The earlier laptop (8 cores, 7.6 GB RAM, no GPU) is no longer
used. A cloud machine with about 512 GB RAM and 128 GB of GPU memory is available if needed, but nothing measured so far
calls for it: neither RAM nor GPU memory is the limit.

## Facts measured on 2026-12-25

Measured on the training machine with the image `mnetcast-simulator`, a 48 GB heap (`JAVA_TOOL_OPTIONS=-Xmx48g`), 100
streams and one session at a time. RPF override actions are off unless stated. Runs lasted seconds per size: treat
differences of 10–20 % as noise.

| Routers | Links | Background load | Create session | Step (median) | Observe | Mask | Actions | Live heap |
|---|---|---|---|---|---|---|---|---|
| 117 | 322 | 0.4 | 0.3 s | 13 ms | 3 ms | 1 ms | 2,155 | 0.03 GB |
| 296 | 834 | 0.4 | 1.5 s | 49 ms | 5 ms | 2 ms | 4,219 | 0.2 GB |
| 524 | 1,441 | 0.4 | 4.7 s | 112 ms | 6 ms | 2 ms | 6,267 | 0.5 GB |
| 764 | 2,123 | 0.4 | 12 s | 0.3 s (10 steps) | 8 ms | 2 ms | 9,635 | – |
| 1,049 | 2,934 | 0.4 | 28 s | 0.7 s (12 steps) | 10 ms | 2 ms | 14,053 | 4.3 GB |
| 1,049 | 2,934 | 0 | 8 s | 34 ms | 11 ms | 3 ms | 14,053 | – |

Create request (clusters, galaxy size, cluster size), topology seed 11, state seed 12: 117 = 4, 12, 2; 296 = 4, 16, 4;
524 = 8, 20, 3; 764 = 12, 20, 3; 1,049 = 16, 16, 4.

Parallel sessions, one client process each, observe + mask + step including JSON parsing. Actions are drawn as in D2, so
about one in six is a `NoOp`, which takes only 1 ms:

| Sessions | 117 routers | 524 routers | 524 routers, `MNETCAST_PARALLEL_ENABLED=false` |
|---|---|---|---|
| 1 | 48 steps/s | 9.6 steps/s | 8.1 steps/s |
| 2 | – | 17.5 | – |
| 4 | 185 | 31 | 30 |
| 8 | 304 | 55 | 51 |
| 16 | 383 | 82 | 73 |

Prototype of the network in D3 with random inputs. An update trains on B samples and scores all actions twice for the
double-DQN target; it leaves out loading and collating the batch.

| Routers | Network | Score all actions, CPU / GPU | Update B=32, GPU | Update B=128, GPU | Peak GPU memory, B=128 |
|---|---|---|---|---|---|
| 117 | width 64, 3 layers | 22 / 6 ms | 27 ms | 64 ms | 1.5 GiB |
| 117 | width 128, 4 layers | 44 / 9 ms | 37 ms | 172 ms | 3.9 GiB |
| 524 | width 64, 3 layers | 31 / 6 ms | 28 ms | 124 ms | 2.4 GiB |
| 524 | width 128, 4 layers | 34 / 8 ms | 73 ms | 324 ms | 6.1 GiB |
| 1,049 | width 64, 3 layers | 20 / 7 ms | 49 ms | 215 ms | 3.7 GiB |
| 1,049 | width 128, 4 layers | 68 / 10 ms | 121 ms | 582 ms | 9.1 GiB |

### Bottlenecks

- **The background traffic is what makes large networks slow:** at 1,049 routers a step takes 0.7 s with it and 34 ms
  without it.
- **Creating a session is expensive:** 4–5 s at 524 routers, as much as about 40 steps. Reuse a session
  for several episodes with `POST /session/reset`.
- **One step hardly uses several cores:** turning parallel evaluation off costs only 10–20 %. More sessions, not more
  cores per session, give speed: 8 sessions give about 6 times the steps of one, 16 give 8 times.
- **Which side limits training depends on size.** With one B=32 update per step (width 64), the GPU does about 36 updates
  per second. With 8 sessions the simulator is faster than that on small networks (304 steps/s at 117 routers) and
  only somewhat faster at 524 (55 steps/s). The number of updates per step therefore has to be a setting.
- **Memory no longer limits the size.** A 2 GB container still runs out of memory at 1,049 loaded routers, but
  with a 48 GB heap four such sessions ran at once (container at 42 GiB, 5.8 steps/s in total).
- **Lookahead masking is expensive:** 101 ms instead of 1 ms per mask at 117 routers. RPF overrides raise the actions there
  from 2,155 to 13,041 but keep the step time (12 ms).

### Behaviour to know

- **Out of memory looks like a dropped connection**, not a 500: the server catches `Exception`, not `Error`.
- **Sizes are means.** `clusterCount 1, meanGalaxySize 12, meanClusterSize 1` gave 24 routers. The real count is known
  only after creating the session.
- **`POST /session/reset`** takes a session back to its initial state and version 0 without generating it again; a calibrated
  reward is kept. Repeating it is harmless, so it can be retried.
- **Sessions never expire**, so the client must delete them.
- **Observations lack the receivers' locations.** They do not change during a session and can be read once from
  `GET /session/streams/{id}`.
- **Python 3.15 does not work with PyTorch Geometric.** Its message passing fails there (`typing._eval_type` needs a
  new argument), also on `master`. PyG 2.8.1 also fails with torch 2.16, which removed `torch.jit.script`. Python 3.14
  + torch 2.15 + PyG 2.8.1 ran a heterogeneous GATv2 layer; it prints deprecation warnings.
- torch 2.15.0 (`cu132`) with PyG 2.8.1 on Python 3.14 runs on the GPU of this machine without extra packages.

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

Simulator steps are expensive on large networks (see [Bottlenecks](#bottlenecks)), and stored data must be able to
train a new network. That needs an off-policy
algorithm. PPO learns only from data its current policy produced, so it would throw stored transitions away.

- Double DQN with a dueling head, n-step returns, a target network and Huber loss.
- The network learns **compressed scores**, `sign(x) * log(1 + |x|)`: gains range from about 0.01 to several hundred, and the rare huge
  ones decided nearly every update (log of T5.2). The value of the later state is limited to the penalties left in it, which no action can
  exceed; without that, some scores grew without end (log of 2027-01-02).
- Discount 0.8 with 3-step returns. 0.95 was less stable on the same data.
- Updates per simulator step are a setting; 0.25 updates of 32 samples, because more varied data per update helped more than more updates. A step is one action carried out in one
  session, so 8 sessions that each take a step count as 8. Fractions are allowed: 0.25 is one update every four steps. The
  learner carries the remainder over, so that the ratio holds over time.
- Samples: draw a network first and then one of its stored actions, so that networks with more steps do not count more.
- Exploration: with probability ε, pick an action **type** uniformly, then an allowed action of that type. Picking
  uniformly among all actions would choose `MoveRendezvousPoint` most of the time, because most actions are of that type.
- Training on stored data only (T6.1) adds a conservative (CQL) penalty against overrating actions the data lacks.
- **Reward for learning:** `quality(s') − quality(s) − reconfiguration`, where quality is minus the other seven terms.
  An action then earns what it improved and `NoOp` earns 0, so the agent can learn to stop. The simulator's raw terms
  are stored, so this formula can change later without simulating again.
- **Reward weights** are the same for every session. Calibrating per session would change the meaning of the reward
  between topologies without the network seeing it. T1.4 calibrated a sample of sessions, with as many from each size
  group, and set each weight to `share / rms`, with the simulator's shares and the root mean square over the sampled actions
  of **all** sessions together. Actions without an effect count as zero. A median of the weights per session does not
  work: it leaves out the sessions where a term never changed and follows those where it changed by almost nothing.
  The weights fit the traffic of the scenarios (D8), so run `training calibrate` after changing it.
  The delay weight is the exception: it is the loss weight times the ratio of the simulator's shares (1,080 × 0.15 / 0.4 = 405),
  because the calibrated one rewarded some actions that cause loss to cut delay (log of T1.4). Every
  weight must be above 0 (the `efficiency` default is 0), or that term cannot be recovered from the stored data.
- Failure scenarios (switchover term) start off: each costs one more evaluation per step.

Fallback if learning is unstable in T5.2: discrete SAC on the same network and data.

### D3. Heterogeneous graph network that scores actions

The action count changes with the topology, so the network has no fixed output layer. It embeds the graph and scores
each allowed action from the embeddings of what the action touches. One model then fits every size.

- **Nodes:** routers (16 features + static ones such as degree), streams (15 features). The 12 global features are
  joined with pooled embeddings.
- **Edges, both directions:** router–router links (8 features of each direction, because a router
  must also know the load of the links it sends on), router–upstream and router–neighbor per RPF override in force, stream–router tree entries (fan-out), stream–source,
  stream–rendezvous point, stream–receiver (viewers).
- **Body:** per-type input encoders, then attention layers (`TransformerConv`) whose messages contain the edge features, residual connections and LayerNorm.
- **Why few layers are enough:** large topologies are many hops wide, but a stream node connects its source, RP,
  tree and receivers directly, so information crosses a whole tree in two layers.
- **Heads:** one small MLP per action type over the stream and router embeddings, the action's argument and the global
  embedding. `MoveRendezvousPoint` also gets routing distances (source to RP, RP to receivers), computed once per
  topology from the link metrics.
- **Width 64 and 3 layers.** Width 128 and 4 layers was not better up to 128 routers (T5.2).
- **Batches** are limited by total nodes, edges and actions, not by graph count, so large graphs do not exhaust memory. The loss
  scores only the taken action; scoring all actions is needed only without gradients, for the target.

### D4. RPF overrides only behind overloaded links, no general lookahead

Without RPF overrides, most of the loss that can be fixed stays (log of 2026-12-27). All of them would be most of the action
space (70,872 of 93,554 actions at 418 routers), and many create loops. So the simulator's mask allows an override only on the
router directly behind an overloaded link, towards the source or RP of a stream that loses packets there, and only if it cuts off no
receiver (`actionMaskOverridesBehindLoss`). That leaves 0 to 226 in the networks measured.

- The mask depends on the state; the numbering of the actions does not. Score only allowed actions, never the whole action space.
- Other actions are not checked for loops: none of 15,448 tree actions cut off a receiver, before or after setting overrides.
- Failure scenarios stay off; T6.2 revisits them, and overrides further away from the overloaded link.

### D5. Data store: JSON for facts, `.npz` for arrays

```
training/data/                         (ignored by Git)
  scenarios/<scenario-id>/
    scenario.json                      request without reward weights, sizes, simulator settings, schema version
    static.npz                         links, static features, receivers, action table
  episodes/<scenario-id>/<episode-id>/
    episode.json                       policy, model version, seed, length, truncated or not, feature names
    steps.npz                          observations, packed masks, actions, all reward terms at weight 1, metrics
```

- A scenario is a network with its traffic and actions; an episode is one sequence of actions on it, from its initial state.
- The scenario id is a hash of the create request **without the reward weights**, so static data is stored once per scenario, also
  after the weights change. The request id of the scenario catalogue leaves them out too.
- Reward terms are stored at weight 1: the simulator's terms divided by the session's weights when the episode is written. The
  weights come from the settings when training reads the data, so a change applies to old and new episodes alike. The
  switchover term still contains the loss, delay and jitter weights after that; settle this before failure scenarios are used.
- **Raw** observations are stored, not model inputs. A new architecture can derive other inputs from them.
- Arrays are `.npz` because one observation is up to 0.47 MB of JSON and is read many times during training. Everything
  a person wants to read is JSON.
- Columns are matched by feature name, so added simulator features do not break old data; a missing one is an error.
- Scenarios and episodes are written to `.incomplete/` and renamed, so an interrupted write never leaves a broken one.
- An episode has one state more than actions. Row 0 of the reward terms and metrics is the initial state.
- The simulator's own settings shape a network without being in the request. `scenario.json` keeps them, and storing a
  known scenario again fails if the network or a stored setting differs.
- Link delays are not in `static.npz`: they are a feature of every observation, divided by `observationDelayScale`.
- Do not create `.csv` or `.bin` files or `testdata/` directories: some agents may not read them.

### D6. Suspend and resume

- **Ctrl+C** (or SIGTERM) finishes the current step, saves the open episode as truncated, writes a checkpoint, deletes
  the simulator sessions and prints the resume command. A second Ctrl+C stops at once; the last periodic checkpoint
  remains. `uv run` may deliver one key press twice, so signals within a short interval count as one.
- A checkpoint holds the online and target networks, optimizer, random states, counters, exploration and curriculum
  position, the list of episodes in the replay buffer and all settings. It is written atomically and loads with
  `weights_only=True`.
- Resuming starts new episodes; the simulator cannot restore a session in the middle.
- Exploration and curriculum depend only on the number of steps, so the counters are enough to restore them.
- A failure of the simulator suspends the run like Ctrl+C. After any other error nothing is saved, and the last checkpoint remains.
- `model.pt` holds only weights, architecture settings and feature names, for evaluation and fine-tuning.

### D7. Settings

All defaults live in one committed file, `src/mnetcast_training/defaults.toml`. The settings classes have no default
values, so a missing one fails at startup. Environment variables override it, e.g.
`MNETCAST_TRAINING_MODEL__HIDDEN_SIZE=128`, and a `.env` file may hold them. The simulator ignores variables with this
prefix. A task adds the settings its code needs, to both files and the README table. Each run saves the settings it used. Resuming keeps the saved ones, and changing the architecture needs a new run.

### D8. Scenarios and the simulator

- A scenario is a create request with explicit seeds. The sampler draws the size log-uniformly, creates the session and
  rejects results outside 12–500 routers (both limits are settings). Real sizes are kept in a catalogue, so nothing is sampled twice.
- Every scenario has background traffic (`meanInterfaceLoad` above 0; the value is a setting).
- 0.4 streams per router. With 0.2 almost no network was congested, so there was hardly any loss to improve; with 1.0 half of
  the traffic was lost above 255 routers. Changing the background load does not help: 0.4, 0.6 and 0.8 gave nearly the same.
- Three seed sets that never mix: training, validation and test.
- Curriculum: start small and allow larger networks as training goes on; small ones stay in the mix.
- Several sessions are stepped in parallel by a thread pool (setting, start with 8). The simulator parallelises little
  within a step, so sessions are what fills the cores. The measurements used one process per session; if threads fall well
  behind them, JSON parsing under Python's lock is the first suspect.
- A session runs several episodes on its scenario, with `POST /session/reset` in between (setting: episodes per session).
  More episodes save creation time, fewer give more varied networks. One, since T5.2: creating networks does not hold up training.
- Simulator changes need a measured reason. Candidate: a faster background evaluation (T6.3).

### D9. Commands, output and metrics

```shell
uv run training calibrate             # derive the reward weights (done, T1.5)
uv run training train                 # start a run
uv run training resume [RUN]          # continue the last run, or the named one
uv run training collect               # only fill the data store
uv run training pretrain              # train on stored data, without the simulator
uv run training evaluate [RUN]        # compare a model with the baselines
uv run training-plot [RUN]            # draw the metrics (separate script)
```

- `training/runs/<run>/` (ignored by Git) holds `settings.json`, `metrics.jsonl`, `evaluations.jsonl`, `train.log`, `checkpoints/`,
  `model.pt`, `best.pt` and `plots/`.
- The console shows the device, step, episode, topology size, ε, loss, mean Q, reward, improvement since the start of
  the episode, simulator and learner speed, share of time spent waiting for the simulator, and time to the next
  checkpoint.
- **There is no accuracy in RL.** The counterparts plotted are TD loss, mean Q, episode improvement, the action type
  mix, and the validation **win rate** and improvement compared with the baselines, per size group.
- **Baselines:** `NoOp`, a random allowed action, and greedy search, which tries K actions with `"commit": false` and
  takes the best.

## Module layout

`training/src/mnetcast_training/`: `settings.py`, `defaults.toml`, `utils/` (device, files, signals), `simulator/` (client, response
models, scenarios), `store/` (writer, reader), `graph/` (observation to `HeteroData`, action table), `model/` (network, action
heads, model file), `rl/` (agent, loss, replay buffer, exploration, baselines), `engine/` (resources and state of a run), `run/` (commands, trainer,
directory with checkpoints, schedules, metrics), `preparation/` (calibration, collection), `cli/` (one module per command
or related ones, the display of a run, errors), `plot.py`.

## Tasks

| Id | Task | Needs | Status |
|---|---|---|---|
| T0.1 | Python 3.14 and dependencies | – | done |
| T0.2 | Settings | T0.1 | done |
| T1.1 | Simulator client | T0.2 | done |
| T1.2 | Session wrapper | T1.1 | done |
| T1.3 | Scenario sampler | T1.2 | done |
| T1.4 | Reward weights | T1.3 | done |
| T1.5 | `calibrate` command | T1.4 | done |
| T2.1 | Data store | T1.2 | done |
| T2.2 | `collect` command and baselines | T1.3, T1.4, T2.1 | done |
| T3.1 | Graph building | T2.1 | done |
| T3.2 | Network | T3.1 | done |
| T3.3 | Device handling and batching | T3.2 | done |
| T4.1 | DQN learner and replay buffer | T3.3 | done |
| T4.2 | Trainer, checkpoints, suspend and resume | T4.1, T2.2 | done |
| T4.3 | CLI and console output | T4.2 | done |
| T5.1 | Metrics and plots | T4.3 | done |
| T5.2 | Evaluation and first real run on small networks | T5.1 | done |
| T5.3 | Networks up to 500 routers | T5.2 | todo |
| T6.1 | Training on stored data and fine-tuning | T5.2 | todo |
| T6.2 | More RPF overrides and failure scenarios (optional) | T5.3 | todo |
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
calls that change nothing, and `reset`. A committed `step` is never retried blindly: compare the session's version first. A dropped
connection during a create is reported as probably out of memory.
*Done when* unit tests pass against a fake server and an opt-in test passes against the container.
*Also update:* new skill `run-simulator-container`; "Simulator integration" in `instructions/training.md`.

**T1.2 Session wrapper.** Create, read static data (topology, actions, receivers), observe, mask, step, reset, and always
delete the session, also after an error. Names are kept in a file so that a crashed run's sessions are deleted at the next
start; sessions of others are never touched.
*Done when* `GET /sessions` is empty after a normal, a failed and a killed-then-restarted run.

**T1.3 Scenario sampler.** Sizes, seed sets and catalogue as in D8. Stream count grows with size (setting).
*Done when* a sample of scenarios covers every size group within 12–500, all with background traffic, and the same seed gives the same scenario.

**T1.4 Reward weights.** Calibrate a sample of sessions per size group, compare the weights and put the pooled values (D2) in
`defaults.toml`.
*Done when* the values and their spread between sizes are in the log. If the spread is large, reconsider D2.

**T1.5 `calibrate` command.** The calculation of T1.4 as `training calibrate`, with the shares as settings and delay relative to
loss (D2). In the simulator, do not calibrate a term on a change that is only noise.
*Done when* the result does not depend on the number of parallel sessions, and a component test calibrates small networks.
*Also update:* new skill `calibrate-reward-weights`; README.

**T2.1 Data store.** Writer and reader as in D5. Take the reward weights out of the catalogue's request id.
*Done when* tests cover a round trip, an interrupted write, an added feature and a missing feature, and show that other reward
weights give the same scenario id and the same stored terms.
*Also update:* README, which says that the weights are part of the request's identity.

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
*Done when* tests check n-step returns and double-DQN targets by hand-calculated values, a fractional and a whole
`updates_per_step` give the right number of updates, and the learner overfits a
small stored data set.

**T4.2 Trainer, checkpoints, suspend and resume.** As in D6. Includes the policy that explores with the network (D2).
*Done when* a test shows that training on stored data for N updates equals N/2, save, load, N/2 on the CPU, and a real
Ctrl+C under `uv run` followed by `resume` continues the counters without leaving sessions behind.
*Also update:* new skill `resume-training`.

**T4.3 CLI and console output.** Commands and output of D9, with clear messages when the simulator is not running or no
run exists.
*Done when* `uv run training train` works on a fresh checkout with only the container started.
*Also update:* skills `run-training` and `run-training-tests`, `training/AGENTS.md`, the
"Status" rule in `instructions/training.md`, README tutorial.

**T5.1 Metrics and plots.** `metrics.jsonl` and `training-plot`, which works during a run and needs no simulator.
*Done when* it draws the metrics in D9 from a real run, including one that was resumed.
*Also update:* new skill `plot-training-metrics`; README.

**T5.2 Evaluation and first real run.** `evaluate` on the validation seeds, then training on 12–128 routers. Compare both
network sizes in D3. Measure the share of time spent creating sessions.
*Done when* the model beats `NoOp` and random on validation scenarios, and its result against greedy search is in the
log, whatever it is. If it does not, find out why before T5.3.
*Also update:* new agent `.opencode/agents/training-analyst.md`, which reads a run's metrics and explains problems.

**T5.3 Networks up to 500 routers.** First find out why the model does not beat `NoOp` on 64–127 routers (log of T5.2). Extend the curriculum from 128 to 500 routers. Start the
container with `JAVA_TOOL_OPTIONS=-Xmx48g` and 8 sessions: 16 sessions with 524 routers and background load ran with that
heap. Then set the batch limits from the measured GPU memory. No simulator change is needed for memory.
*Done when* validation covers every size group up to 500, reported separately, with the test seeds used once at the end,
and the chosen heap, session count and peak GPU memory are in the log.
*Also update:* skill `run-simulator-container` and `simulator/README.md` with the recommended heap.

**T6.1 Training on stored data and fine-tuning.** `pretrain` with the CQL penalty, and starting a run from a `model.pt`.
*Done when* a network of a different width learns from the existing store with the simulator stopped, and the log
compares it with training from scratch.

**T6.2 More RPF overrides and failure scenarios (optional).** Overrides elsewhere than directly behind an overloaded link (D4). Only if T5.3 leaves room for improvement.

**T6.3 Networks up to 1024 routers.** Start only when the owner asks for it. Memory is not the obstacle on the training
machine: 1,049 loaded routers need 4.3 GB of live heap per session, and four sessions ran in a 48 GB heap. Time is: about
28 s to create a session and 0.7 s per step. Check first how well the model trained on up to 500 routers does on larger
networks. If training on them is needed, make the background evaluation in the simulator faster (needs an identical
result fingerprint and `run-benchmark` before and after).

## Open questions for the owner

None.

## Log

- **2026-12-25** Plan written. Simulator API reviewed and measured, dependency versions checked, network prototype timed.
  The prototypes were temporary; no code was added.
- **2026-12-25** Owner's decisions: background traffic stays on, so networks are limited to 500 routers for now. Training
  machine: 96 GB RAM, 16 GB GPU memory; cloud optional. 1024 routers moved to T6.3.
- **2026-12-25** Development and training moved to the 96 GB / RTX 5080 machine; everything measured again there and the laptop
  numbers replaced. With the same 2 GB container, median steps went from 50 to 11 ms at 117 routers and from 366 to 99 ms
  at about 525. Changed: parallel sessions start at 8 instead of 2 (D8), updates per step are a setting (D2), 1,024 routers are
  limited by time, not memory (T6.3). New finding: a session's first changing step prepares the background matrix again. The
  benchmark scripts were temporary; no code was added.
- **2026-12-25** Simulator fixed: the state generator and the control plane of a session now share one `Routing`, so the background
  matrix is prepared once, while creating the session, and no longer again in the first changing step. That step went from
  1.4 s to 0.1 s at 524 routers and from 12–14 s to 0.7 s at 1,049; creating a session takes as long as before. All API
  responses were identical before and after in five seeded sessions.
- **2026-12-25** Added `POST /session/reset` to the simulator, so that several episodes can share one created session (D8, T1.1,
  T1.2). At 524 routers a reset takes 1–2 ms, creating the session 4.4 s; the same episode run three times gave identical
  responses.
- **2026-12-25** T0.1 done. Locked torch 2.15.0, PyG 2.8.1 and Python 3.14 as in D1. `tests/unit/test_graph_stack.py` passes with the
  CUDA build and with the CPU build; the installed CUDA build sees the GPU. The test itself runs on the CPU. PyG has no type
  stubs, so its test imports the modules dynamically at the third-party boundary. PyG prints a deprecation warning on Python
  3.14, which is expected.
- **2026-12-25** T0.2 done. `load_settings()` reads `defaults.toml`, `.env` and the environment. It holds the settings this plan
  already gives a value for; later tasks add theirs (for example ε, learning rate, timeouts, episodes per session).
  pydantic-settings ignores a variable whose section is misspelled, so `load_settings()` refuses those itself.
- **2026-12-25** `updates_per_step` accepts fractions (D2), because with 8 sessions the GPU, not the simulator, limits training at
  one update per step, most of all on small networks.
- **2026-12-25** T1.1 done, with component tests against the real simulator (`tests/component/`, `pytest -m component`), as
  the owner asked. Testcontainers 4.16 runs the container; it cannot build our image, because the Dockerfile needs
  BuildKit, so the tests build it with `docker build`. They also confirm that running out of memory looks like a dropped
  connection. A create, delete or calibration that broke off is not repeated, and neither is a step that timed out, because
  the simulator may still be working on it. After a create that timed out, a session with an unknown id may be left over
  (for T1.2).
- **2026-12-25** T1.2 done: `SimulatorSessions` and `NetworkSession`. Changed: the file holds names, not ids. An id is known
  only after a create that takes seconds, so a run killed or timed out in between could not have cleaned up. The unique
  name is the topology's name, which `GET /sessions` lists; it does not change the generated network, so leave it out of
  the scenario id (T2.1). Each run has its own file in `runs/.sessions/` and holds a lock on it, which tells crashed runs
  from working ones. Component tests kill a run with an open session and during a create.
- **2026-12-26** T1.3 done: `ScenarioSampler` targets sizes log-uniformly, scales streams with size, and records actual
  sizes in a concurrent, persistent catalogue. Rejected, failed and interrupted creates remain recorded, so sampling does
  not repeat them; measured requests can be reused explicitly. Training, validation and test seeds occupy disjoint bits
  within Java's 48-bit random seed. The real-simulator test covers all five size groups, background traffic and repeated
  seeds.
- **2026-12-26** Added `TrainingEngine` as a context-managed facade for the configured simulator client, sessions,
  scenario catalogue and sampler. It closes resources in order and preserves session-startup errors if client cleanup
  also fails; callers can continue using the lower-level APIs directly.
- **2026-12-26** Changed `ScenarioRequest` and `CatalogueEntry` to frozen Pydantic models. The JSONL catalogue now
  validates entries with model JSON parsing and appends model-serialized records while preserving existing snake_case
  fields, request IDs, and partial-tail recovery.
- **2026-12-26** Kept router size grouping in the test suite only and made sampler request generation and catalogue
  reservation/update helpers private; supported sampler and catalogue reads remain public.
- **2026-12-26** Restricted sampler split arguments to `ScenarioSplit` members and documented why the curriculum ceiling
  is keyword-only.
- **2026-12-26** Removed inline Ruff/Pyright suppression comments, fixed the related test and implementation issues, and
  kept only narrow file-scoped Ruff exceptions for intentional API shape, deterministic sampling, and safe subprocess use.
  Added a training OpenCode rule requiring diagnostics to be fixed rather than silenced with inline comments.
- **2026-12-26** Refactored session reads into a shared client base and grouped request body, timeout, and retry policy;
  removed the client Ruff ignores, verified create/calibration timeouts and documented suppressions as a last resort.
- **2026-12-26** T1.4 done, with two changed decisions, both approved by the owner: 0.4 instead of 0.2 streams per router (D8), and
  weights pooled over all sampled actions instead of medians per session (D2). At 0.2, loss changed in only 2 of 120
  sessions and the delay weights ranged from 5 to 1e9. The final calibration used 240 training scenarios, 48 per size group,
  with 4 walks of 5 states and 6 actions each. The calibration script was temporary; no code was added for it.
  Pooled weights per size group (–: no sampled action changed the term):

  | Term | 12–31 | 32–63 | 64–127 | 128–255 | 256+ | All | Two halves of the sample | Sessions where it changed |
  |---|---|---|---|---|---|---|---|---|
  | loss | – | – | 1.33e6 | 10,300 | 660 | 1,460 | 1,290 / 1,730 | 47 |
  | delay | 29,200 | 197,000 | 32,200 | 12,900 | 1,950 | 4,260 | 4,000 / 4,570 | 81 |
  | jitter | 326 | 1,240 | 2,660 | 2,310 | 692 | 639 | 518 / 926 | 240 |
  | efficiency | 1.09 | 0.567 | 0.671 | 0.622 | 0.754 | 0.688 | 0.670 / 0.708 | 240 |
  | headroom | 23.4 | 19.4 | 45.0 | 10.9 | 10.9 | 15.1 | 17.4 / 13.5 | 19 |
  | reconfiguration | 0.00616 | 0.00440 | 0.00281 | 0.00210 | 0.00148 | 0.00236 | 0.00240 / 0.00232 | 240 |
  | protection | 2.69 | 5.94 | 20.3 | 114 | 380 | 5.51 | 5.20 / 5.89 | 152 |

  Switchover keeps the simulator's 1.0, because there are no failure scenarios. The spread between sizes stays large for loss,
  delay and protection: loss and delay matter mostly above 255 routers, where the median loss at the start is 9 %, and
  protection mostly in small networks. Rewards therefore differ in scale between sizes, from below 1 to hundreds; T4.1 has
  to cope with that. **Delay weight lowered:** at the calibrated 4,260, one budget of extra delay cost more than losing the viewer (1,460),
  so actions could earn reward by trading loss for delay. Checked by trying 11,150 allowed actions in 61 networks of 64 routers and
  more: no action left a receiver unreached (0 of 33,069 after the walks), but 13 in 5 networks above 255 routers raised the loss
  by more than 0.01 percentage points and were still rewarded, all `SetBidirectional` and all because of the delay term. The
  worst raised the loss by 4.9 points. Walks that took the best action found ended with more loss in 3 networks, by up to 5.8
  points. Scoring the same actions again gave 10 such actions at 1,460 (worst still 4.9 points), 6 at 547 (worst 0.13 points) and
  4 at 146; all 23 actions that cut delay without adding loss stay rewarded at 547. The owner chose 547 (D2).
- **2026-12-26** T1.5 done, asked for by the owner. `training calibrate` replaces the temporary script of T1.4. It takes the first
  networks of each size group by seed, so the result does not depend on timing: 3 and 6 parallel sessions gave the same output.
  With the default settings (240 networks) it gave loss 1,080, delay 405, jitter 824, efficiency 0.684, headroom 21.5,
  reconfiguration 0.0024 and protection 7.26. The owner chose these as the new defaults, so that the command reproduces them; every weight is
  within a factor of 1.5 of those of T1.4. In the simulator, a term is calibrated only if its typical change
  is at least `minChange` (new setting, 1e-6, the precision of its evaluation); before, a change of 1e-10 gave a weight of 1e9.
- **2026-12-26** D5 changed, approved by the owner: reward terms are stored at weight 1, and the weights are left out of the
  scenario id and the catalogue's request id. Since T1.4 the create request contains the weights, so every change of them would
  have made known networks look new and stored their static data again. To be implemented in T2.1.
- **2026-12-27** T2.1 done: `store/` with `DataStore` and `EpisodeRecorder`. Changed: the recorder carries out the steps itself, so
  that observation, mask, terms and metrics always belong together; a calibrated session is refused, because its weights are not
  in its settings. Against the real simulator, the same actions with weights 1 and 3 times the defaults gave one scenario and
  equal stored terms. Whether a scenario is for training, validation or test is only in the catalogue, under the same id.
- **2026-12-27** `simulator` and `store` have explicit interfaces, requested by the owner: `api.py` with `NetworkSession`,
  `SessionProvider`, `ScenarioProvider` and `DataStore`, exported from the package root. `open_store` chooses the store, today
  `DirectoryStore` (before: `DataStore` in `store/store.py`). Names that only one module uses are private now.
- **2026-12-27** T2.2 done: `collection.py` and the package `rl/` with `Policy` and three baselines. `improvement`, the reward for
  learning of D2, is there too. Every episode has the full number of steps and is stored as truncated. A run continues with the seed after the highest
  known training seed. The default run (40 networks of 12-500 routers, 20 steps, greedy with 16 tries, 8 sessions, heap 48 GB) took 2 min and
  14 MB in `training/data/`. Size per step, with little difference between policies, and mean improvement per episode (`noop` is always 0):

  | Routers | Networks | KB per step | Static KB per scenario | `random` | `greedy` |
  |---|---|---|---|---|---|
  | 12-31 | 8 | 0.4 | 13 | +0.06 | +1.79 |
  | 32-63 | 7 | 0.6-0.7 | 14 | -0.52 | +0.97 |
  | 64-127 | 9 | 1.1-1.3 | 16 | -0.65 | +0.50 |
  | 128-255 | 9 | 4.1-4.3 | 19 | -0.82 | +0.23 |
  | 256-500 | 7 | 20-21 | 26 | -1.63 | +8.17 |

  Greedy chose `NoOp` in 629 of 800 steps, because none of its 16 tries paid. The mean of the largest group comes mostly from two
  networks (+29.97 and +19.17), so compare policies per network, not only by means.
- **2026-12-27** Experiment, requested by the owner: is there anything to improve in the collected networks of 64-255 routers? On
  these 18 networks, greedy with 200 tries (ended after two `NoOp` in a row) earned +0.52 on average, with 16 tries +0.36, from a mean penalty
  of 61.5. Trying all 17,543 allowed first actions once: 213 (1.2 %) improve the reward, and only 4 networks have one that improves it by
  more than 1 %. 14 of the 18 have next to no loss or delay penalty at the start; in the other 4, no action found reduces them noticeably. So a model has little
  to learn there from single actions; combinations of actions were not searched. Open: why the loss of some networks does not
  respond to actions (one of 370 routers has a loss penalty of 253 although no utilization exceeds the headroom threshold), and whether other
  traffic settings give more networks that can be improved.
- **2026-12-27** Why loss does not respond to actions, found with the simulator's findings per stream in the 11 collected networks with
  loss or delay. No sign of a simulator error. Loss by the place where it arises: 21 % at the source's own port (1 Gbps port, 1.7 Gbps
  demand), 38 % at the receiver's own port, where no route can help, and 41 % on links inside, which 14-84 streams share. In the 4 networks of 67-261 routers with the loss at the
  receivers' ports, nearly all the delay penalty arises there too. The losses inside do have another physical path, but today's actions often cannot use it: a
  router takes the cheapest route towards the source or RP, and only an RPF override changes that. Search around the worst link of 6 networks, up to
  30 streams with today's actions and all overrides of the router behind it:

  | Routers | Today's actions, gain | Overrides, gain | Overrides used | Loss penalty with overrides | Actions without / with overrides |
  |---|---|---|---|---|---|
  | 162 | 0 | +209.7 | 3 | 37.8 to 0 | 1,466 / 12,469 |
  | 256 | +2.6 | +13.2 | 1 | 104.3 to 90.7 | 3,201 / 37,470 |
  | 293 | +43.7 | +47.3 | 9 | 29.5 to 14.9 | 4,784 / 57,546 |
  | 303 | +0.8 | +41.2 | 5 | 40.3 to 0 | 3,985 / 49,097 |
  | 370 | +0.2 | +84.2 | 2 | 252.6 to 173.4 | 5,890 / 71,746 |
  | 418 | +21.4 | +74.5 | 3 | 117.0 to 47.0 | 7,253 / 93,554 |

  This questions D4, which leaves overrides out. Open, for the owner: offer them from the start, and how to limit their number.
  **Correction (2026-12-28):** the overrides for 293 routers were not a real solution: every one that does anything cuts receivers off,
  and the gain came from the others. That search did not check for loops.
- **2026-12-28** Owner's decision: offer RPF overrides from the start, only directly behind overloaded links (D4 rewritten). Measured first
  on the 40 collected networks: 6 have an overloaded link inside. Of the 1,176 overrides there, 476 (40 %) cut receivers off,
  199 change nothing and 501 are usable, so a loop check is needed, but only for these. Added to the simulator as a mask setting, off by default there
  and on in training. The mask allows exactly the usable ones:

  | Routers | Actions without / with overrides | Overrides allowed | Mask, ms | Step with observation and mask, ms |
  |---|---|---|---|---|
  | 162 | 1,466 / 12,469 | 3 | 2.5 / 4.6 | 47 / 34 |
  | 256 | 3,201 / 37,470 | 67 | 1.5 / 46 | 55 / 92 |
  | 293 | 4,784 / 57,546 | 0 | 1.5 / 41 | 61 / 91 |
  | 303 | 3,985 / 49,097 | 16 | 1.4 / 10 | 69 / 69 |
  | 370 | 5,890 / 71,746 | 189 | 2.0 / 74 | 87 / 168 |
  | 418 | 7,253 / 93,554 | 226 | 1.6 / 146 | 108 / 232 |

  `training collect` on the same 40 networks: greedy +11.16 instead of +2.12 per episode, random +0.29 instead of -0.70; still about 2 minutes
  and 14 MB. In 34 networks no link inside is overloaded at the start, so they offer no overrides there. The networks collected before had no overrides among their
  actions; they were deleted and collected again.
  `training calibrate` with the overrides (240 networks, 4 minutes) gives loss 465 instead of 1,080, and delay 174 instead of 405; the others move by
  less than 4 %. The loss weight falls because a typical action now changes the loss more, not because loss matters less. The weights
  are left as they are. Owner's decision: keep them.
- **2026-12-28** T3.1 done: package `graph` with `GraphBuilder` (live or stored state to `HeteroData`) and `ActionTable`. All 2,520 stored
  states were converted: every value finite; at 418 routers 0.4 ms per graph, 21 ms once per network, 17,148 edges, and 6,398 of 93,554
  actions allowed. Differences from D3: a link edge carries the features of both directions; the number of links per router,
  the fan-out, the viewers and `max_delay` are logarithmic (`max_delay` had a median of 0.015 and reached 1,591). The routing distances for
  `MoveRendezvousPoint` come with the heads in T3.2. Two things that the **observation does not show**, both from the simulator:
  which link loses packets (its utilization can stay below 0.8 while it does), and which neighbor an RPF override in force leads to. The mask
  hints at both, because it allows overrides only behind overloaded links, and removing one only where it is set. Owner's decision:
  add them to the simulator's observation before the first training run (next entry).
- **2026-12-28** The simulator's observation now has the link feature `loss` (share of the multicast sent over a link that is lost because the
  link is overloaded, by the same causes as the override mask) and `rpfOverrides` (router, upstream and neighbor of each override in
  force). In the graph, the loss is an eighth link feature per direction; an override is an edge to its upstream and one to its neighbor,
  at the same position in both types, so that a head can look up which belong together. The store keeps the overrides, so
  `SCHEMA_VERSION` is 2 and older data is refused. The same 40 networks were collected again (2.3 minutes, 14 MB): all 120 episodes equal the
  earlier ones in everything that both have. Of 2,520 states, 310 have a link that loses packets. **592 of the 736 rows of such links (80 %) have
  a utilization below 0.8**, so the utilization did not show them. 157 states have overrides, at most 11, and 84 have several on one router.
- **2026-12-29** T3.2 done: package `model` with `ActionValueNetwork` (width 64, 3 layers, 4 attention heads, which is a new setting: 403,528
  parameters). Every fifth stored state (600) scored: all finite, and the best action always allowed. At 418 routers with 6,398 allowed
  actions, one state takes 42 ms on the CPU and 7 ms on the laptop's RTX 5080; with gradients 123 and 23 ms, 91 MB of GPU memory. The GPU
  gives the CPU's scores to within 2.4e-7. Differences from D2 and D3:
  - **Dueling without a mean.** A score is the value of doing nothing plus the action's advantage, so `NoOp` has no head. Subtracting the mean over all
    allowed actions, as usual, would need all of them scored for every sample; now the loss needs only the action taken.
  - **No attention over a stream's source and rendezvous point.** There is at most one of each, so its attention weights would never
    get a gradient (a test found that). These two edge types pass the message on through a linear layer.
  - **Distances** are relative to the average between two routers, because metrics have no unit (median 80, up to 8,191). `UseSourceTree` gets
    them too, with the source as the root. They are computed once per network (0.2 s at 418 routers) and do not leave out failed links.
  - `builder.actions` became `builder.actions_in(graph, which)`, because the source and the neighbor of an override to be removed
    are only known from the state.
- **2026-12-29** T3.2 corrected: the attention layer is now `TransformerConv` instead of `GATv2Conv`. GATv2 uses edge features only to weigh the messages
  of a node against each other, so a router with one link could not tell what that link is like, and one whose links are all overloaded alike
  hardly could. Now they are part of the message too. A test for each type of edge with features failed before and passes now. The network has 673,864
  parameters, because this layer also transforms the node's own embedding per type of edge. At 418 routers, one state takes
  12 ms on the CPU with 12 threads and 8 ms on the GPU, with gradients 28 and 21 ms (the earlier CPU times used the default number of threads).
- **2026-12-30** T3.3 done: `choose_device` (`auto`, `cpu`, `cuda`; `cuda` without a usable GPU is an error), and in `graph` `ModelInput`, a graph with its
  actions, and `batches`, which joins states up to a size. Joined states are one graph with unconnected parts, and each action names its state.
  `best_action` became `best_rows`: per state, the row in the action table, because a double-DQN target scores that row with the other network.
  The GPU test ran on the RTX 5080 and passed; it skips without a GPU. 480 stored states of all 40 networks: batched and single scores differ by at most
  2.9e-7 on the CPU and 3.8e-7 on the GPU, and all best actions are the same.
  Peak GPU memory for a forward and backward pass, per node, edge and action of large batches: 2.4 to 2.9 KB at width 64 with 3 layers, 5.7 to 7 KB at
  width 128 with 4 layers; without gradients 0.6 and 1.1 KB. The new setting `learning.max_batch_elements` is therefore 1,000,000: about 2.8 or 7 GB. 32 states
  at 418 routers with all their allowed actions are 767,000: 1.8 GiB and 69 ms with gradients, 29 ms without, plus 13 ms to join them on the CPU.
  128 such states with gradients do not fit at width 128, so there the limit is needed.
  Actions count too, unlike in the first version of D3, because scoring all of them for the target needs memory as well. The gradients of split batches add up
  to those of the whole one, so an update larger than the limit can be split.
- **2026-12-30** T4.1 done: `ReplayBuffer`, `DqnLearner` and `UpdateSchedule` in `rl/`. The buffer keeps whole episodes in memory and builds graphs when it
  draws; its list of episode ids is enough to restore it. New settings, not tuned yet: discount 0.95, 3-step returns, learning rate 3e-4, Huber delta 1,
  gradient norm 10, target rate 0.005 and capacity 100,000 steps. The policy that explores with the network is left to T4.2, because it depends on how
  the trainer steps its sessions.
  - **Rewards are very uneven.** Of 800 random actions the middle half earned between -0.04 and +0.02, but the extremes were -208 and +108; hence the Huber loss.
  - **Speed** with 32 samples from all 40 networks: 20 ms to draw them and 61 ms to update, on the RTX 5080, with 0.6 GiB at most. That is about 12 updates per
    second, not the 36 of the prototype, which left out building and joining the graphs. With one update per step the learner is therefore
    slower than 8 sessions up to 524 routers (55 steps/s). Building the samples in the background would save up to a third.
  - **Learning works:** on two networks (120 steps) the mean loss fell from 0.016 to 0.005 between the first and second 200 updates; the unit test learns
    two episodes by heart.
  - **To watch:** on all 40 networks, the mean score rose from 0.45 to 2.4 within 600 updates, while the stored actions earned -0.13 on average (discounted). Good actions
    are worth more than the stored ones, so some rise is right, but overrating actions that the data lacks looks the same. New
    episodes should correct that in a run; training on stored data only needs the CQL penalty of T6.1.
  - **CPU threads:** with the default of 24 threads, the tests' small networks learned about 10 times slower than with one. The trainer should set the number.
- **2026-12-31** T4.2 done: package `run` with `Trainer`, `TrainingState` (what a checkpoint keeps), `RunDirectory` and `StopSignal`, `ExploringAgent` in `rl`,
  `save_model` and `load_model` in `model`, and the commands `training train` and `training resume` with plain output, which T4.3 improves.
  - **How sessions are stepped:** one thread per session; the main thread scores the states of all waiting sessions together and then runs the updates that
    are due. Slow updates make the sessions wait, so the ratio of updates to steps holds: 478 updates after 1,478 steps with 1,000 steps of warm-up.
  - **Trial with the default settings** on the RTX 5080, networks up to 64 routers: 1,000 steps of warm-up in about 5 s, then 14 steps and updates per second,
    limited by the learner. The 200,000 steps of a run would take about 4 hours at that rate; larger networks were not timed. Ctrl+C in a terminal took 1.7 s to suspend, the resumed run
    continued at the same counters, and no session was left. A checkpoint has 11 MB, `model.pt` 3 MB.
  - **Resuming is exact:** 10 updates equal 5, a checkpoint and 5 more, bit by bit on the CPU. For that the buffer now draws networks in the order of its
    episodes; before, a restored buffer that had dropped episodes could draw others.
  - **`uv run` without a terminal delivers one Ctrl+C twice,** 0.2 s apart. After a quick stop the second one arrived when the handler was gone
    and ended the process with code 130. The signals are now ignored once a stopped run is over.
  - **New settings, not tuned:** exploration from 1 to 0.05 in 50,000 steps, networks from 64 to the largest size in 100,000 steps, 20 steps per episode, 4 episodes per
    network, 200,000 steps. All episodes count as cut off, because the policy never ends one.
  - **CPU threads:** 8. An update of 32 samples from all 40 networks took 0.58 s with 1 thread, 0.29 with 4, 0.23 with 8, 0.26 with 12 and 0.37 with 24; on the GPU
    0.085 s with 1 to 8 threads and 0.11 with 24.
  - **Restoring the buffer** reads every episode again: 1.2 s for the 120 collected ones. A full buffer has about 5,000, on many more networks.
- **2026-12-31** `TrainingEngine` checks the simulator's health on entry and, with `training=True`, also owns the `StopSignal` and the new `TrainingState`
  of a run; `start_run` and `resume_run` only open it. `state.py` and `signals.py` moved out of `run`, because the engine needs them and `run` needs the
  engine. `training collect` uses the engine without `training=True`, so Ctrl+C still interrupts it.
- **2026-12-31** The root modules are grouped into `cli/`, `engine/`, `preparation/` and `utils/`; only `settings.py` and `defaults.toml` stay at the root.
  `next_seed` moved to `simulator`, so that `run` does not depend on `preparation`. Imports between packages go one way, see `AGENTS.md`.
- **2027-01-01** T4.3 done: `RunDisplay` in `cli/` prints what the run works with and a line per episode, with a bar for the speed in a terminal, and writes all of it to
  `train.log`. `EpisodeReport` also has the reward, the latest update, the speed from `SpeedMeter` and the time to the next checkpoint, so T5.1 can write it to `metrics.jsonl`.
  - **Trial on a fresh checkout** with the default settings and only the container started: trained on the GPU, Ctrl+C took 1.8 s, `resume` went on from
    1,385 steps and 385 updates, and no session was left.
  - **The updates limit the speed**, not the simulator: with networks up to 64 routers, 12.8 steps and 12.2 updates per second, and 1 % of the time waiting for the simulator.
  - **Clear errors:** a simulator that does not run, no run to resume, wrong settings and a missing GPU end every command with what to do, without a traceback.
  - **Reports come in bursts,** up to 12 s apart, because the 8 sessions run in step. The bar moves only with them.
  - **Left as it is:** PyTorch Geometric prints a `FutureWarning` about `torch.jit.script` at every start. Python 3.14 causes it, and it is harmless.
  - New setting `RUN__SPEED_SECONDS`. The rules had no "Status" section any more; they got one about console output instead.
  - `pretrain`, `evaluate` and `training-plot` from D9 belong to T6.1, T5.2 and T5.1.
- **2027-01-01** T5.1 done: every episode adds a line to `metrics.jsonl` (`EpisodeMetrics` in `run/metrics.py`), and `training-plot` (`plot.py`) draws improvement by size
  group, mean score, loss, action types, exploration and network size into `plots/metrics.png`. New setting `PLOT__POINTS`; Matplotlib's own types fail the strict checks, so
  `typings/matplotlib/` describes what is used.
  - **Trial:** a real run of 2,008 steps was drawn while it worked, suspended, resumed, killed, resumed and finished. All 208 episodes are in the file once: a resumed
    run removes the lines after its checkpoint.
  - **Loss and scores are means** over all updates since the episode before. Episodes end together, so most lines have none.
  - **The improvement is very uneven:** one network of 32 to 63 routers gained about 57 per episode, most others between -1 and 2. So its scale is logarithmic away from 0, and
    T5.2 should not compare policies by the mean alone.
  - **Not drawn yet:** the validation win rate and improvement against the baselines in D9, because they need `evaluate` (T5.2).
- **2027-01-01** T5.2 done: `training evaluate` (`run/evaluation.py`) lets the model, `NoOp`, random and greedy act on the same validation networks and adds the
  result to `evaluations.jsonl`; `training-plot` draws it. New: skill `evaluate-training-run`, agent `training-analyst`.
  - **Result** on 100 validation networks of 12–127 routers, after 80,000 steps; improvement per episode as mean (median), then networks better / worse:

    | | Improvement | vs `NoOp` | vs random | vs greedy |
    |---|---|---|---|---|
    | Width 64, 3 layers | +0.61 (+0.30) | 65 % / 35 % | 92 % / 8 % | 16 % / 84 % |
    | Width 128, 4 layers | +0.45 (+0.38) | 65 % / 34 % | 89 % / 11 % | 15 % / 85 % |
    | Random | -0.45 (-0.40) | | | |
    | Greedy | +1.06 (+0.72) | | | |

  - **Both sizes are equal:** the large one was better on 50 networks and worse on 49. Its worst result was -9.6, against -1.1. The small one stays.
  - **Not solved: 64–127 routers.** Both beat `NoOp` there on only 41 % and 44 % of 27 networks. Many of the losses are small; the models hardly ever choose
    `NoOp`, and every useless action costs a little. Few large networks in the data is another possible cause. Neither is proven.
  - **Checkpoints differ a lot:** on the same networks, one of the small run had a worst result of -161 and one of the large run -884, with good ones before and
    after. The last checkpoint is not always the best, so keeping the one with the best validation result is worth trying.
  - **Some scores grow without limit** (solved on 2027-01-02). The median of the mean score stayed near 1, but from about step 45,000 single updates of the small run had
    means above 1,000, 19 % of them at the end and up to 6e7; the large run had 4 % and up to 7e10. The largest real gain was about 1,600. So the
    defaults are not safe for longer runs yet, and `RUN__STEPS` is 200,000. Likely cause, not tested: on the logarithmic scale a discount only subtracts a
    constant from a large score, so it no longer shrinks errors. Try first: limit the later value to what rewards can reach, or a square-root scale.
  - **The first settings failed** (one update per step, discount 0.95, scores not compressed, about 27,000 steps): 46 % and 44 % better than `NoOp`. Several
    settings changed together, and the new runs were longer, so the share of each is known only from trials on stored data, where compression with discount 0.8
    did best. Those trials used the same validation networks, so the results may be slightly flattering; the test networks are still unused.
  - **New defaults:** discount 0.8, 0.25 updates per step, one episode per session, 2,000 warm-up steps, exploration down to 0.1 in 30,000 steps. The runs
    also used networks up to 128 routers, `CURRICULUM__GROWTH_STEPS=20000` and `RUN__STEPS=80000`, which are not defaults.
  - **Creating sessions** took 0.7 % of the session time up to 128 routers, measured before the change to one episode per session. In the final runs training waited
    for the simulator 0–2 % of the time; the updates limit the speed.
  - Checkpoints have format 2, because older ones hold scores that are not compressed.
- **2027-01-02** Scores no longer grow without limit: the later value in a learning target is at most the penalties left in that state (`most_to_gain` in `rl/reward.py`).
  - **Cause:** states that lead to each other raised each other's scores, though their actions earned almost nothing. Of 3,000 sampled actions, only 2 in each run
    of T5.2 had such scores (up to e^28).
  - **Check on stored data,** from the broken checkpoint: after 1,000 updates the largest mean score was 118 with the limit and 2.4e7 without it.
  - **Check in a new run** (width 64, 80,000 steps, same seed and settings as in T5.2): the largest mean score was 121, against 6.3e7.
  - **The results did not change clearly:** median +0.20, 59 % better than `NoOp`, 90 % better than random, 9 % better than greedy. It was better than the run of
    T5.2 on 44 networks and worse on 55, which can be chance. On 64–127 routers it beat `NoOp` on only 6 of 27.
  - **Its last checkpoint was worse than earlier ones:** one network lost 161 and the mean was -1.05; about 4,000 steps before, the worst was -0.6 and the mean +0.65.
  - A test of the trainer failed at times, because it allowed too few steps after the end; the limit in the test was wrong, not the trainer.
- **2027-01-02** A run evaluates itself every `EVALUATION__EVERY_STEPS` steps and at its end (`Validator` in `run/evaluation.py`), keeps the network with the best
  median in `best.pt` (`training evaluate --best`), and can end early with `EVALUATION__PATIENCE` (off by default). `ValidationProgress` in the checkpoint
  remembers the best result; `training-plot` draws the evaluations over time.
  - **Trial** on the GPU: Ctrl+C during an evaluation suspended the run in 0.9 s, and the resumed run began with that evaluation.
  - **The median is a weak measure early on:** in the trial of 4,000 steps, a network that was better than `NoOp` on only 2 % of the networks stayed the best, because
    it also lost little. So a patience must not take effect before exploration has fallen.
- **2027-01-02** Looked into networks above 64 routers, on which the model did not beat `NoOp`. Measured with the latest run on new validation networks (seeds from 1000), not the usual 100.
  - **It did not stop:** `NoOp` in 2 % of its steps against 81 % of greedy's. After two actions, 1–9 % of its actions helped; the typical one cost 0.0024, while it expected +0.015.
  - **It misses useful actions:** the best of its 16 favorites, tried in the simulator, gave a median of +0.02; greedy's 16 random ones gave +0.19. Useful `SetMofrr` actions gain about
    0.03 there and 0.26 on small networks. Useful actions of other types are ranked about as well as by guessing, on small networks too.
  - **Too few large networks is not the main cause:** 27 % of the training networks had 64 or more routers.
  - **`EVALUATION__MIN_ADVANTAGE` (0.03):** the model does nothing unless it expects to gain more. On 50 new networks of 64–128 routers it was worse than `NoOp` on 20 % instead of 84 %, on 50
    smaller ones on 32 % instead of 58 %. On the usual 100: median +0.34 instead of +0.20, 65 % better and 16 % worse than `NoOp`. It prevents harm but finds no new gains.
  - **`MODEL__SCORE_UNIT` (stays 1):** five networks learned from scratch on stored data, 5,000 updates each, units 1 (two seeds), 0.1 and 0.01 (two seeds). With the threshold of 0.03, a unit of 0.01
    was worse than `NoOp` on 25–40 % of 40 large networks against 62 % with 1, but the median stayed 0 and on small networks it was not better. Seeds differed about as much as units.
  - **Next idea, not tested:** learn from the gains of many tried actions per state (`try_action`), because useful actions of most types are only 1–3 % of the stored ones on large networks.
