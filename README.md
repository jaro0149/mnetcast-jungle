# mnetcast-jungle

A collection of components for simulating and experimenting with multicast delivery networks.

| Component | What it is |
|---|---|
| [Simulator](#simulator) | A deterministic, steady-state simulator of a multicast delivery network, written in Kotlin |
| [Training](#training) | A Python component for developing RL agents, managed with uv |

## Simulator

A deterministic, steady-state simulator of a multicast delivery network, written in Kotlin.
Its purpose is to serve as a near-realistic environment for reinforcement learning: an agent
moves multicast replication points — rendezvous point placement, tree types, router
configuration — and is rewarded by the stream quality the simulator measures per receiver.

The simulation deliberately has **no time dimension**. Every state is a steady state: a
converged network, or the state right after a failure before re-convergence. Failures and
repairs are not events in time, they are other states.

| Path | What it is |
|---|---|
| `simulator/` | The simulator: a Kotlin/Gradle library with tests and a benchmark |

### Key concepts

- **Static topology vs. runtime state.** The `Topology` is the infrastructure: routers (hardware,
  buffers, QoS, state limits) and links. A `NetworkState` is an immutable snapshot on top of it:
  multicast streams with their forwarding entries, background unicast traffic and the routers'
  multicast configuration. Every action returns a new state instead of changing one.
- **Native multicast trees.** Replication works the way PIM does it, not as an overlay. Every
  router on a tree holds forwarding state, and copies are made where the tree branches. The agent
  steers the trees with the levers a real network has: the RP per group, the tree type (source,
  shared or bidirectional), static RPF routes, SPT switchover thresholds and MoFRR.
- **Quality is measured per receiver.** Evaluation walks each tree hop by hop and reports delay,
  jitter and loss for every receiver, weighted by the viewers behind it. Background unicast
  traffic shares the links and yields to multicast.
- **Everything is seeded and cached.** Generators are deterministic and evaluations are cached
  and updated incrementally, so a few-hundred-stream network evaluates in a fraction of a second.

### Packages

All source lives under `simulator/src/main/kotlin/` (package `sk.open.mnetcast.jungle.simulator.*`).

| Package | Role |
|---|---|
| `model/` | The static model: `Topology`, `Router`, `Link`, hardware, buffers, QoS, replication limits |
| `runtime/` | The immutable `NetworkState` and its evaluation: `endToEndDelay`, `networkSummary`, protection analysis |
| `routing/` | Unicast `Routing` (SPF, ECMP, RPF, failures), `MulticastTreeBuilder` and `MulticastControlPlane`, the action interface |
| `env/` | The RL layer: `MulticastEnvironment`, `ActionSpace`, `ActionMasker`, `ObservationEncoder`, `RewardFunction`, `RewardCalibration` |
| `settings/` | `ApplicationSettings` and all configuration models, loadable from environment variables |
| `builder/` | Kotlin DSLs `topology { … }` and `networkState(topology) { … }` for hand-built networks |
| `generator/` | Seeded generators: `GalaxyTopologyGenerator` and `NetworkStateGenerator` |
| `units/` | Type-safe bandwidth, data size, length and rate units |
| `logging/` | The REST session that log entries belong to |

### Example

The whole workflow in one place: load settings, generate a network, calibrate the reward and run
a training loop. `policy` and `learn` stand for your agent.

```kotlin
import sk.open.mnetcast.jungle.simulator.env.MulticastEnvironment
import sk.open.mnetcast.jungle.simulator.generator.state.NetworkStateGenerator
import sk.open.mnetcast.jungle.simulator.generator.topology.GalaxyTopologyGenerator
import sk.open.mnetcast.jungle.simulator.routing.Routing
import sk.open.mnetcast.jungle.simulator.settings.ApplicationSettings
import sk.open.mnetcast.jungle.simulator.settings.FailureScenario
import sk.open.mnetcast.jungle.simulator.units.mbps

// 1. Settings: library defaults, overridden by MNETCAST_* environment variables (see Configuration).
val settings = ApplicationSettings.loadFromEnvironment()       // once, at startup

// 2. A seeded topology and a network state on it. The generator and the environment share one routing, so that the
// background traffic is prepared only once; without it, each makes its own.
val topology = GalaxyTopologyGenerator(
    clusterCount = 4,
    meanGalaxySize = 12.0,
    meanClusterSize = 2.0,
    seed = 11,
    settings = settings.generators.galaxy,
).generate()
val routing = Routing(topology, tieBreak = settings.environment.routingTieBreak)
val initial = NetworkStateGenerator(
    topology,
    meanInterfaceLoad = 0.4,
    streamCount = 500,
    meanStreamBandwidth = 20.mbps,
    meanSubscribersPerStream = 6.0,
    meanReplicationPointsPerStream = 2.0,
    seed = 12,
    ecmpTieBreak = settings.environment.routingTieBreak,
    settings = settings.generators.networkState,
    routing = routing,
).generate()

// 3. The environment. Failure scenarios are optional; each adds a switchover-window penalty.
val scenarios = listOf(FailureScenario(failedLinks = setOf(topology.links.first().id), weight = 0.01))
val defaults = MulticastEnvironment(topology, initial, settings, scenarios, routing)

// 4. Calibrate the reward weights for this network, and use them.
val calibration = settings.newRewardCalibration().calibrate(defaults, initial)
calibration.uncalibrated                                       // terms no sampled action changed
val env = with(defaults) {
    MulticastEnvironment(topology, initial, control, actionSpace, calibration.reward, masker, encoder)
}

// 5. Train. There is no step() or reset(): you pass each state to the next call.
var state = initial
repeat(100) {
    val observation = env.observe(state)                       // feature tables and graph
    val mask = env.mask(state)                                 // which actions are allowed
    val index = policy.choose(observation, mask)               // an index into env.actionSpace
    val transition = env.apply(state, index)                   // next state, reconfiguration, reward
    learn(observation, index, transition.reward.total)         // 0 is best; transition.reward lists every term
    state = transition.after
}
```

States never change, so you can also branch: apply several actions to the same `state` and
compare their `reward.total`, for search, planning or extra training samples.

To act without the environment layer, call the control plane directly, for example
`MulticastControlPlane(Routing(topology)).moveRendezvousPoint(state, streamId, rp)`, and evaluate
the result with `state.endToEndDelay(topology, streamId)`.

### Configuration

`ApplicationSettings.loadFromEnvironment()` reads variables that start with `MNETCAST_`. Unset
variables keep the library defaults, and an invalid value fails at startup with a message naming
the variable. Sizes, counts, seeds and failure scenarios are not settings: pass them in code, as
in the example.

| Prefix / variable | What it sets |
|---|---|
| `MNETCAST_GALAXY_STRUCTURE_*`, `_GALAXY_LINKS_*`, `_GALAXY_ROUTERS_*` | Topology generator distributions |
| `MNETCAST_NETWORK_STATE_*` | Network state generator: stream and background classes, spreads |
| `MNETCAST_ENV_ACTION_SPACE_*` | Which actions exist, e.g. `SPT_THRESHOLDS` |
| `MNETCAST_ENV_REWARD_WEIGHTS_*` | Reward weights (see [Reward](#reward)) |
| `MNETCAST_ENV_REWARD_SHARES_*`, `_ENV_REWARD_CALIBRATION_*` | Reward calibration |
| `MNETCAST_ENV_ROUTING_TIE_BREAK` | ECMP tie break |
| `MNETCAST_ENV_CONTROL_PLANE_EXACT` | Reproducible rewards: states depend on their content only (slower) |
| `MNETCAST_ENV_ACTION_MASK_LOOKAHEAD` | Mask actions by building their trees first (slower, stricter) |
| `MNETCAST_ENV_OBSERVATION_DELAY_SCALE` | Delay scale of the observation features |
| `MNETCAST_PARALLEL_ENABLED` | Parallel evaluation; sets the JVM property `sk.open.mnetcast.jungle.simulator.parallelEvaluation` |
| `MNETCAST_API_HOST`, `MNETCAST_API_PORT`, `MNETCAST_API_THREADS` | Where the REST API listens and how many threads serve it (see [REST API](#rest-api)) |
| `MNETCAST_LOG_LEVEL` | `trace`, `debug`, `info` (default), `warn`, `error` or `off` (see [Logging](#logging)) |

Field names map to uppercase snake case. Value formats:

- booleans `true` / `false`; durations `250ms`, `2s`; quantities `8Mbps`, `1.5km`, `1200B`, `400kpps`; ranges `1.2..1.5`;
- SPT thresholds: comma-separated bandwidths, `none` for "never switch", empty for no SPT actions;
- stream classes: `;`-separated `name|share|bandwidth|dscp|maxDelay|frameRate|iFrameFactor|audience`
  (`null` frame rate for a non-frame stream); background classes: `name|dscp|share`.

```shell
MNETCAST_GALAXY_ROUTERS_SOFTWARE_REPLICATION_PROBABILITY=0.1
MNETCAST_ENV_ACTION_SPACE_SPT_THRESHOLDS=none,0bps,500Mbps
MNETCAST_NETWORK_STATE_STREAM_CLASSES='hd|1|8Mbps|34|100ms|50|4|1'
```

### The environment layer

`MulticastEnvironment` keeps no state between calls. Built from `ApplicationSettings`, it gets
its control plane, action space, reward, masker and encoder from the settings; the primary
constructor lets you pass each of them yourself instead.

- **Actions.** The action space is a fixed numbered list, so index `i` always means the same
  action: `NoOp`; per stream `UseSourceTree`, `MoveRendezvousPoint` to each candidate and Bidir
  on/off; per router MoFRR on/off and the SPT threshold levels; per router and upstream, remove
  or set a static RPF route. The benchmark network (500 streams, 117 routers) has about 20,000.
- **Observation.** Feature tables for routers (16), link directions (7), streams (15) and the
  network (12), plus graph indices for a graph neural network.
- **Mask.** `true` marks an allowed action. It rules out actions that change nothing, refer to
  unknown or failed elements, or break a hard constraint. With lookahead it also masks actions
  that would lose receivers (RPF loops) or overflow state tables. `masker.reason(state, action)`
  tells why an action is masked. `apply` does not check the mask; filtering is the caller's job.
- **Transition.** `apply` returns the next state, the `Reconfiguration` (changed streams, routers
  and entries), the evaluation metrics and the reward. `env.rewardOf(state)` scores a state
  without a reconfiguration term, e.g. the first state of an episode.

Observing, masking and rewarding the same state object evaluates it only once.

### Reward

The reward is minus the sum of eight weighted penalties, so 0 is best and it is never positive.
`transition.reward` (`RewardBreakdown`) holds each penalty separately; `total` is the reward.

```
reward = −(L + D + J + E + H + R + P + S)

L = α · Σ_r w_r · loss_r                                              / W   loss
D = β · Σ_r w_r · min(cap, max(0, (delay_r − budget_s) / budget_s))   / W   delay over budget
J = γ · Σ_r w_r · jitter_r / budget_s                                 / W   jitter
E = δ · multicast bandwidth on links, in Gbps                               tree cost
H = ε · max(0, U_max − threshold)                                           headroom
R = ζ · routers the action reconfigured                                     reconfiguration
P = η · unprotected viewers                                           / W   protection
S = θ · Σ_k weight_k · (L_k + D_k + J_k without / W)                  / W   switchover windows
```

- `r` runs over the receivers, `w_r` is the number of viewers behind one, and `W` is all viewers
  (or 1 with `perViewer = false`). An unreached receiver counts with loss 1.
- `budget_s` is the stream's delay budget; a stream without one has no delay or jitter term.
- `U_max` is the highest link, fabric or replication utilization.
- `R` counts routers whose forwarding entries, PIM state or configuration changed.
- `P` counts viewers a single link or router failure would cut off until PIM re-converges.
- `S` sums, per `FailureScenario`, the loss, delay and jitter right after the failure. Each
  scenario costs one extra evaluation per reward, so keep the list short.

| Weight | Property | Default | Calibration share |
|---|---|---|---|
| α | `loss` | 1.0 | 0.4 |
| β | `delay` | 0.1 | 0.15 |
| γ | `jitter` | 0.05 | 0.05 |
| δ | `efficiency` | 0.0 per Gbps | 0.1 |
| ε | `headroom` | 0.5 | 0.1 |
| | `headroomThreshold` | 0.8 | |
| ζ | `reconfiguration` | 0.001 per router | 0.05 |
| η | `protection` | 0.05 | 0.1 |
| θ | `switchover` | 1.0 | 0.05 |
| cap | `maxDelayExcess` | 10 budgets | |
| | `perViewer` | `true` | |

**Calibration.** The terms have different units, so the defaults are only a starting point.
`RewardCalibration` takes random walks from the start state, measures how much a typical
allowed action changes each term, and sets each weight to `share × target / rms` (target 1).
A share of 0 turns a term off; a term no sampled action changed keeps its weight and is listed in
`uncalibrated`. On the benchmark network this takes about 3 s. Calibrate on states like the ones
training will see.

### REST API

The simulator also runs as an HTTP service exposing the whole environment-layer workflow, so agents in any
language can use it:

```shell
./gradlew run --args="--port 8080"    # the defaults come from MNETCAST_API_HOST / MNETCAST_API_PORT
```

Each **session** is one RL use case: `POST /api/v1/sessions` generates a seeded topology and state, builds a
`MulticastEnvironment` from the `MNETCAST_*` settings (plus the request's failure scenarios) and keeps the current
state; the RL loop is observe, mask and step against it. The response carries the session's id in the `Session-Id`
header; send it back in the same request header to every `/api/v1/session/...` endpoint, whose responses repeat it.
A missing header is a `400`, an unknown session a `404`. `GET /api/v1/sessions` lists the live sessions with their ids
in the body. All bodies are `application/json`; bandwidths are numbers
of bit/s (or strings like `"20Mbps"`), durations are strings (`"100ms"`). Observe, mask and step on the same state
evaluate it once, like the library. All endpoints are listed under
[Endpoints](#endpoints).

```shell
# 1. A session: a seeded topology and state, failure scenarios, and calibration right away if asked for.
# The id is in the Session-Id response header.
SID=$(curl -s -o /dev/null -w '%header{session-id}' -X POST localhost:8080/api/v1/sessions -d '{
  "topology": {"clusterCount": 4, "meanGalaxySize": 12.0, "meanClusterSize": 2.0, "seed": 11},
  "state": {"streamCount": 500, "meanStreamBandwidth": "20Mbps", "seed": 12}
}')

# 2. The loop: observe, mask, choose, step. The session holds the current state between calls.
curl -X POST -H "Session-Id: $SID" localhost:8080/api/v1/session/observe    # feature tables and graph indices
curl -X POST -H "Session-Id: $SID" localhost:8080/api/v1/session/mask       # allowed actions; ?reasons=true says why not
curl -X POST -H "Session-Id: $SID" localhost:8080/api/v1/session/step -d '{"actionIndex": 42}'   # reward, reconfiguration, metrics
curl -X POST -H "Session-Id: $SID" localhost:8080/api/v1/session/calibrate  # calibrate the reward weights (optional overrides)
curl -X POST -H "Session-Id: $SID" localhost:8080/api/v1/session/reset      # back to the initial state, for the next episode

# 3. Inspect the network, the state and a stream; drop the session when done.
curl -H "Session-Id: $SID" localhost:8080/api/v1/session/topology
curl -H "Session-Id: $SID" localhost:8080/api/v1/session/state
curl -H "Session-Id: $SID" localhost:8080/api/v1/session/streams/generated-stream-00001
curl -X DELETE -H "Session-Id: $SID" localhost:8080/api/v1/session
```

A create request can override the server's `MNETCAST_*` settings for its own session, with a `settings` object that holds
only the fields to change:

```shell
SID=$(curl -s -o /dev/null -w '%header{session-id}' -X POST localhost:8080/api/v1/sessions -d '{
  "topology": {"seed": 11},
  "settings": {"environment": {"rewardWeights": {"loss": 2.0}, "actionMaskLookahead": true}}
}')
curl -H "Session-Id: $SID" localhost:8080/api/v1/session/settings    # what the session was built from
```

- `environment` and `generators` can be overridden, with the names and value formats of `GET /api/v1/settings` (bandwidths
  and sizes are plain numbers here, without units). `api`, `parallel` and `logging` are server-wide.
- Objects are merged field by field; lists such as `streamClasses` or `sptThresholds` are replaced whole.
- An unknown setting, a wrong type or a value out of range is a `400`, and no session is created.
- The settings are fixed once the session exists. `calibrate` falls back to the session's own calibration settings; it
  replaces the reward weights in use, not the `rewardWeights` setting.

`step` takes `{"actionIndex": i}` or an explicit action (`{"action": {"type": "MoveRendezvousPoint", …}}`), and
`"commit": false` evaluates a what-if without advancing the session — the REST counterpart of branching over
immutable states.

`reset` takes the session back to the state it was created with and to version 0, so the next episode on the same network
starts without generating it again. A calibrated reward is kept.

#### Endpoints

Paths are below `/api/v1`. Every `/session` endpoint needs the `Session-Id` request header. Errors are
`{"status": int, "message": string}`. The bodies named here are documented in
[ApiDto.kt](simulator/src/main/kotlin/api/dto/ApiDto.kt).

| Method and path | What it does |
|---|---|
| `GET /health` | Liveness. |
| `GET /settings` | The server's `ApplicationSettings` (as loaded from `MNETCAST_*` variables). |
| `POST /sessions` | Generate topology + state, create the session. Body: `CreateSessionRequest`, all fields optional. Returns `SessionInfo`, and the id in the `Session-Id` header. |
| `GET /sessions` | List the live sessions (`SessionEntry` each: the id and its `SessionInfo`; no evaluation). |
| `GET /session` | `SessionInfo`. |
| `DELETE /session` | Drop the session. `204`. |
| `GET /session/settings` | `SessionSettings`: the generator and environment settings the session was built from. Read-only. |
| `GET /session/topology` | `TopologyInfo`: routers (interfaces, speeds, subscribers, RP candidates) and links. |
| `GET /session/state` | `StateInfo`: version, stream count, viewers, `NetworkSummary`, multicast policy. Evaluates the state once. |
| `GET /session/streams` | `StreamInfo` per stream: ids, addresses, bandwidth, viewers, RP, tree size. |
| `GET /session/streams/{streamId}` | `StreamDetailInfo`: intent, forwarding entries, control state, per-receiver quality, findings (`?findings=true` for the full list). |
| `GET /session/actions` | `ActionsInfo`: the numbered action space. |
| `POST /session/observe` | `ObservationInfo`: the feature tables and graph indices. Empty body. |
| `POST /session/mask` | `MaskInfo`: the action mask. `?reasons=true` adds why each masked action is masked. |
| `POST /session/step` | Apply an action. Body: `{"actionIndex": i}` or `{"action": {...}}`, `commit` (default true). Returns `TransitionInfo`. |
| `POST /session/reset` | Back to the session's initial state and version 0; keeps a calibrated reward. Empty body. Returns `SessionInfo`. |
| `POST /session/reward` | `RewardInfo`: the reward breakdown of the current state. |
| `POST /session/calibrate` | Calibrate the reward weights from random walks (from the session's initial state); adopts the calibrated reward. Body: optional overrides. |

### Logging

The simulator logs to the console with [tinylog](https://tinylog.org): warnings and errors to stderr, the rest to stdout.
Every line starts with the id of the REST session it belongs to, also for what the simulator does deep below the endpoint:

```
[no-session] 2026-12-23 10:15:02.118 INFO  [pool-1-thread-3] ApiServer: Started POST /api/v1/sessions
[0b8e…] 2026-12-23 10:15:02.603 INFO  [pool-1-thread-3] SessionStore: Created the session: 96 routers, 151 links, …
[0b8e…] 2026-12-23 10:15:02.611 INFO  [pool-1-thread-3] ApiServer: Completed POST /api/v1/sessions: 200 in 493 ms
```

`no-session` stands for no session: direct Kotlin or Java calls, startup, endpoints outside a session, and the first line
of a creation, whose id does not exist yet (the thread name links it to the rest).

`MNETCAST_LOG_LEVEL` sets the level:

- `info`: the start and completion of every request, sessions created and dropped, calibrations; `warn` why a request was
  refused, `error` internal errors with their stack trace.
- `debug`: also request bodies, generator parameters, and each observation, mask, reward and action.
- `trace`: also whole structures: response bodies, topologies, streams, reward breakdowns. These lines can be megabytes long.

An application that uses the simulator as a library can replace the configuration (`tinylog.properties`) with its own file:
`-Dtinylog.configuration=my.properties`.

### Docker image

`simulator/Dockerfile` puts the REST API into a `scratch` image of about 50 MB: the jars, a JVM that `jlink` cuts down to
the modules they use, and the glibc libraries it loads. Run from the repository root:

```shell
docker build -t mnetcast-simulator simulator
docker run --rm -p 8080:8080 mnetcast-simulator
docker run --rm -p 8080:8080 -e MNETCAST_API_THREADS=4 mnetcast-simulator    # any MNETCAST_* setting
docker run --rm -p 8080:8080 -e MNETCAST_LOG_LEVEL=debug mnetcast-simulator  # log more; read it with docker logs
docker run --rm -p 8080:8080 -e JAVA_TOOL_OPTIONS=-Xmx2g mnetcast-simulator  # default: 75 % of the container's memory
```

The image has no shell and no JDK tools. To look inside a running JVM, use `./gradlew run` instead.

### Building and testing

Run from the `simulator/` directory (the JDK toolchain is provisioned automatically):

```sh
./gradlew build              # compile main and test sources
./gradlew test               # run the tests (benchmark-tagged tests are excluded)
./gradlew check              # tests + ktlint + coverage verification (80 % line coverage)
./gradlew ktlintFormat       # format the code
./gradlew run                # run the REST API (see above)
./gradlew benchmark          # time evaluation, environment steps, masking and calibration
./gradlew benchmark -Pstreams=500 -Prounds=10 -Pparallel=false -Pjfr=profile.jfr
```

## Training

The `training/` Python package is the starting point for training reinforcement-learning agents using the simulator.
It is currently only a scaffold: the `training` command prints a placeholder, and no training loop, RL algorithm or
simulator client is implemented yet. For Python integration, the simulator's REST API is the intended boundary.

Python 3.14 is pinned in `training/.python-version`, because PyTorch Geometric does not work with 3.15 yet. Install `uv`, then
run from `training/`:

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

### Training settings

Every default is in [defaults.toml](training/src/mnetcast_training/defaults.toml). Environment variables override it, and
`training/.env` may hold them; the environment wins over that file. The names start with `MNETCAST_TRAINING_`, and two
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

MIT + NO CLAUDE License (MITNC-1.0) — see [LICENSE](LICENSE).
