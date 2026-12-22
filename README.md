# mnetcast-jungle

A collection of components for simulating and experimenting with multicast delivery networks.

## Components

| Component | What it is |
|---|---|
| [Simulator](#simulator) | A deterministic, steady-state simulator of a multicast delivery network, written in Kotlin |

## Simulator

A deterministic, steady-state simulator of a multicast delivery network, written in Kotlin.
Its purpose is to serve as a near-realistic environment for reinforcement learning: an agent
moves multicast replication points — rendezvous point placement, tree types, router
configuration — and is rewarded by the stream quality the simulator measures per receiver.

The simulation deliberately has **no time dimension**. Every state is a steady state: a
converged network, or the state right after a failure before re-convergence. Failures and
repairs are not events in time, they are other states.

### Layout

| Path | What it is |
|---|---|
| `simulator/` | The simulator: a Kotlin/Gradle library with tests and a benchmark |
| `docs/rl-simulation-gap-analysis.md` | Detailed architecture, model decisions, performance analysis and roadmap |

### Key concepts

**Static topology vs. runtime state.** The model has two layers. The static `Topology` is the
infrastructure — routers with their hardware, buffers, QoS policies and state limits, and the
links between them. The runtime `NetworkState` is an immutable snapshot on top of it: multicast
streams with their forwarding entries, background unicast traffic, and the routers' multicast
configuration. States reference the topology by id, so one topology can carry many snapshots,
and every control-plane action returns a new state instead of mutating one.

**Native multicast trees.** Replication is modelled the way PIM does it, not as an overlay:
every router on a tree holds forwarding state, at most one copy of a stream crosses a link, and
copies are made where the tree branches. Replication points are not placed freely — they emerge
where receivers' paths split. The agent steers them with the levers a real network has: the RP
per group, the tree type (source, shared or bidirectional), static RPF routes, SPT switchover
thresholds and MoFRR fast reroute.

**Quality is measured per receiver.** Evaluation walks each stream's tree hop by hop and reports
expected delay, jitter and loss for every receiver, weighted by the viewers behind it, plus
structured findings (overloads, state-table overflow, MTU, RPF problems). A network summary
aggregates utilization, tree cost and protection headroom. Background unicast traffic is routed
through the same network and yields to multicast, so moving a tree squeezes or frees background
where it really would.

**Everything is seeded and cached.** Generators are deterministic, evaluations are cached per
state, and control-plane actions update evaluation state incrementally. A full evaluation of a
few-hundred-stream network takes a fraction of a second, which is what makes the simulator
usable as an RL environment.

**An environment layer, without episodes.** The `env/` package is what a training loop
consumes: feature tables of routers, links and streams (plus the graph that connects them), a
fixed numbered action space with action masks, the reward (viewer-weighted loss, delay and
jitter against budgets, tree cost, headroom, reconfiguration cost, protection), and the
reconfiguration cost of an action. It maps a state to an observation and an action to the next
state; since there is no time, there is no step / episode API — the caller decides where an
episode starts and ends.

### Key services

All source lives under `simulator/src/main/kotlin/` (package `sk.open.mnetcast.jungle.simulator.*`).

| Package | Role |
|---|---|
| `model/` | The static model: `Topology`, `Router`, `Link`, hardware, buffers, QoS, multicast replication limits |
| `runtime/` | The immutable `NetworkState` and the evaluation: `endToEndDelay`, `networkSummary`, delivery fixed point, protection analysis |
| `routing/` | Unicast `Routing` (SPF, ECMP, RPF, link and router failures), `MulticastTreeBuilder` (source / shared / bidirectional trees, MoFRR), and `MulticastControlPlane` — the action interface that keeps trees in line with streams' intents |
| `env/` | The RL environment layer: `MulticastEnvironment` (observe, mask, apply), `ActionSpace` and `ActionMasker`, `ObservationEncoder`, `RewardFunction` and `RewardCalibration`, `Reconfiguration` |
| `settings/` | Application-wide startup profiles loaded from environment variables |
| `builder/` | Kotlin DSLs: `topology { … }` and `networkState(topology) { … }` for hand-built networks |
| `generator/` | Seeded generators: `GalaxyTopologyGenerator` (multi-tier topologies with geography) and `NetworkStateGenerator` (streams, audiences, background traffic); all distributions are public settings |
| `units/` | Type-safe bandwidth, data size, length and rate units |

### Application settings from environment variables

Load one immutable startup snapshot, then pass its profiles to generators and the environment. Unset variables retain
the corresponding library defaults; set variables override them. The settings models use generated serializers from
`kotlinx.serialization`, avoiding reflection and hand-written per-setting object reconstruction.

All serializable configuration models are declared in `sk.open.mnetcast.jungle.simulator.settings`; import moved settings
classes directly from that package. Their former generator, environment and routing package aliases have been removed.

`kotlinx.serialization` supports Kotlin/JVM, JavaScript and Kotlin/Native (LLVM). This simulator module currently
targets the JVM, and its process environment and parallel system-property bridge are JVM-specific; the serialization
models and custom unit serializers can be reused by a future Kotlin/Native target, but this change does not make the
simulator itself multiplatform.

```kotlin
import sk.open.mnetcast.jungle.simulator.env.MulticastEnvironment
import sk.open.mnetcast.jungle.simulator.generator.state.NetworkStateGenerator
import sk.open.mnetcast.jungle.simulator.generator.topology.GalaxyTopologyGenerator
import sk.open.mnetcast.jungle.simulator.settings.ApplicationSettings
import sk.open.mnetcast.jungle.simulator.units.mbps

val appSettings = ApplicationSettings.loadFromEnvironment() // call once at startup
val topology = GalaxyTopologyGenerator(
    clusterCount = 4,
    meanGalaxySize = 12.0,
    meanClusterSize = 2.0,
    settings = appSettings.generators.galaxy,
).generate()
val state = NetworkStateGenerator(
    topology,
    meanInterfaceLoad = 0.4,
    streamCount = 50,
    meanStreamBandwidth = 20.mbps,
    meanSubscribersPerStream = 8.0,
    meanReplicationPointsPerStream = 2.0,
    ecmpTieBreak = appSettings.environment.routingTieBreak,
    settings = appSettings.generators.networkState,
).generate()
val env = MulticastEnvironment(topology, state, appSettings)
val calibration = appSettings.newRewardCalibration().calibrate(env, state)
```

All supported variable names begin with `MNETCAST_`. The generator profile fields map to uppercase snake case, grouped
as `GALAXY_STRUCTURE_*`, `GALAXY_LINKS_*`, `GALAXY_ROUTERS_*` and `NETWORK_STATE_*`. Environment controls use
`ENV_ACTION_SPACE_*`, `ENV_REWARD_WEIGHTS_*`, `ENV_REWARD_SHARES_*`, `ENV_REWARD_CALIBRATION_*`,
`ENV_ROUTING_TIE_BREAK`, `ENV_CONTROL_PLANE_EXACT`, `ENV_ACTION_MASK_LOOKAHEAD` and
`ENV_OBSERVATION_DELAY_SCALE`. `MNETCAST_PARALLEL_ENABLED` selects parallel evaluation and, when explicitly set,
updates the existing JVM property `sk.open.mnetcast.jungle.simulator.parallelEvaluation`; absent that variable, an
existing JVM property remains in effect.

Booleans are `true` or `false` (case-insensitive). Durations use Kotlin duration notation such as `250ms` or `2s`;
quantities accept SI units such as `8Mbps`, `1.5km`, `1200B` and `400kpps`. The route-factor range uses `1.2..1.5`.
SPT thresholds are comma-separated bandwidths, with `none` or `null` for “never switch”; an empty value disables SPT
actions. Stream classes use semicolon-separated records of
`name|share|bandwidth|dscp|maxDelay|frameRate|iFrameFactor|audience` (write `null` for a non-frame stream), and
background classes use `name|dscp|share`. For example:

```shell
MNETCAST_GALAXY_ROUTERS_SOFTWARE_REPLICATION_PROBABILITY=0.1
MNETCAST_ENV_ACTION_SPACE_SPT_THRESHOLDS=none,0bps,500Mbps
MNETCAST_NETWORK_STATE_STREAM_CLASSES='hd|1|8Mbps|34|100ms|50|4|1'
```

Invalid values fail at startup; parse errors name the variable, while model-invariant errors describe the violated
constraint. Generator means, counts, seeds, topologies, failure scenarios and calibrated reward weights remain
per-use-case inputs/results rather than global settings.

### Reward

`RewardFunction` (`env/Reward.kt`) scores one state, usually the state an action led to. The
reward is minus the sum of eight weighted penalties, so it is never positive. 0 means no loss, no
delay or jitter problem, no headroom problem, no change and full protection. `RewardBreakdown`
returns each penalty separately, and `total` is the reward:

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

- **Receivers and viewers.** `r` runs over every receiver port of every stream `s`, and `w_r` is
  the number of viewers behind it (`ReceiverQuality.viewers`). `W` is the total number of viewers
  when `perViewer` is on (the default), and 1 otherwise. Dividing by `W` makes `L` equal to α ×
  the viewer-weighted loss rate, so the reward does not grow with the audience.
- **Loss, delay and jitter.** These come from the per-receiver evaluation:
  - `loss_r` is the share of packets lost on the receiver's path.
  - `delay_r` is the expected delay and `jitter_r` the jitter.
  - `budget_s` is the stream's delay budget (`MulticastStream.maxDelay`).
  - A receiver the tree does not reach counts with loss 1 and no delay or jitter term.
  - A stream without a budget has no delay or jitter term.
  - The delay excess is capped at `cap` budgets per receiver.
- **Tree cost.** `E` is bandwidth × hops of all trees (`NetworkSummary.multicastLinkBandwidth`):
  shorter, better-shared trees cost less. Its scale depends on the network, so δ is 0 by default.
  [Calibrate](#calibrating-the-weights) it for your topology.
- **Headroom.** `U_max` is the highest of three utilizations:
  - any link's egress utilization,
  - any router's fabric utilization (its core, or one forwarding engine's fabric links in either
    direction),
  - any router's replication utilization (the larger of its packet rate and throughput use).

  Only the part above `threshold` counts.
- **Reconfiguration.** `R` counts `Reconfiguration.routers`: routers whose forwarding entries or
  PIM control state changed (they had to process joins or prunes), plus routers whose
  configuration changed (static RPF routes, SPT threshold, MoFRR). Re-routed background traffic
  is not counted.
- **Protection.** `P` counts viewers behind receivers that a single link or transit-router failure
  would cut off until PIM re-converges (`NetworkSummary.unprotectedViewers`). MoFRR lowers it.
- **Switchover windows.** `S` is optional. For each `FailureScenario(failedLinks, failedRouters,
  weight)`, `L_k`, `D_k` and `J_k` are the loss, delay and jitter terms of the state right after
  that failure, before re-convergence (`MulticastControlPlane.switchoverWindow`). Choose the
  weight as, for example, the failure's probability × the re-convergence time. Each scenario
  costs one extra evaluation per reward, so keep the list short.

Hard violations (RPF loops, state-table overflow, actions that change nothing) are not
penalised. They are kept out of the policy's choice by `ActionMasker` instead.

Default weights (`RewardWeights`). Loss should dominate.

| Weight | Property | Default |
|---|---|---|
| α | `loss` | 1.0 |
| β | `delay` | 0.1 |
| γ | `jitter` | 0.05 |
| δ | `efficiency` | 0.0 (per Gbps) |
| ε | `headroom` | 0.5 |
| threshold | `headroomThreshold` | 0.8 |
| ζ | `reconfiguration` | 0.001 (per router) |
| η | `protection` | 0.05 |
| θ | `switchover` | 1.0 (no scenarios by default) |
| cap | `maxDelayExcess` | 10 budgets |
| | `perViewer` | `true` |

```kotlin
val reward = RewardFunction(
    RewardWeights(loss = 1.0, efficiency = 0.001),
    scenarios = listOf(FailureScenario(failedLinks = setOf("core1-core2"), weight = 0.01)),
)
val env = MulticastEnvironment(topology, state, reward = reward)
env.apply(state, index).reward     // RewardBreakdown(loss = …, delay = …, …); .total is the reward
```

#### Calibrating the weights

The default weights are only starting values. The terms use different units (loss rates, delay
budgets, Gbps, routers), and how much one action changes each term depends on the network and
its traffic. `RewardCalibration` sets the weights for a given topology and state from sampled
actions:

1. It takes `walks` random walks of `walkLength` states from the start state. In each state it
   carries out `actionsPerState` random allowed actions (never the no-op), then continues from
   one of the results.
2. For each term, it measures the root mean square of the change those actions make at weight 1.
   For the reconfiguration term, this is the number of routers changed.
3. It sets each weight to `share × target / rms`, so that a typical action changes each term by
   its share of `target`.

The default `target` is 1, and the default shares (`RewardShares`) are:

| Term | Default share |
|---|---|
| loss | 0.4 (largest, so loss still dominates) |
| delay | 0.15 |
| efficiency | 0.1 |
| headroom | 0.1 |
| protection | 0.1 |
| jitter | 0.05 |
| reconfiguration | 0.05 |
| switchover | 0.05 |

Setting a share to 0 turns that term off. θ (switchover) is measured with the calibrated α, β
and γ.

Some terms might not change in any sampled action, for example headroom in a lightly loaded
network. Such a term keeps its weight and is listed in `uncalibrated`.

```kotlin
val env = MulticastEnvironment(topology, state, reward = RewardFunction(scenarios = scenarios))
val calibration = RewardCalibration(seed = 7).calibrate(env, state)
calibration.weights            // α … θ for this network; δ included
calibration.uncalibrated       // terms no sampled action changed
val calibrated = MulticastEnvironment(topology, state, reward = calibration.reward)
```

On the benchmark network the default sampling takes 60 actions, about 3 s. Calibrate on states
like the ones training will see. To tune the shares against training results, use your trainer.

### Example workflow

```kotlin
// 1. Generate a seeded topology and a network state on it.
val topology = GalaxyTopologyGenerator(clusterCount = 4, meanGalaxySize = 12.0, meanClusterSize = 2.0, seed = 11)
    .generate()
val state = NetworkStateGenerator(
    topology,
    meanInterfaceLoad = 0.4,
    streamCount = 500,
    meanStreamBandwidth = 20.mbps,
    meanSubscribersPerStream = 6.0,
    meanReplicationPointsPerStream = 2.0,
    seed = 12,
).generate()

// 2. Act: move a stream's rendezvous point, the way PIM would.
val control = MulticastControlPlane(Routing(topology))
val stream = state.streams.first { it.intent != null }
val newRp = topology.rendezvousPointCandidates.first { it != stream.intent!!.rendezvousPoint }
val moved = control.moveRendezvousPoint(state, stream.id, newRp)

// 3. Evaluate the result.
val report = moved.endToEndDelay(topology, stream.id)

// 4. Or let the environment layer do steps 2 and 3 for an agent.
val env = MulticastEnvironment(topology, state)
val observation = env.observe(state)          // feature tables and graph
val mask = env.mask(state)                    // which of env.actionSpace's actions are allowed
val index = mask.indices.first { mask[it] && env.actionSpace[it] is EnvironmentAction.MoveRendezvousPoint }
val transition = env.apply(state, index)      // next state, reconfiguration, reward
transition.reward.total                       // minus all penalties; transition.reward lists every term
```

### Using the environment layer

`MulticastEnvironment` keeps no state of its own. Every call takes a `NetworkState`, and states are
immutable, so you can try any number of actions from the same state. Step 4 of the example
workflow does the following.

**`MulticastEnvironment(topology, state)`** creates the environment. Everything you don't pass in
gets a default:

| Parameter     | Default                                     | What it does                                       |
|---------------|---------------------------------------------|----------------------------------------------------|
| `control`     | `MulticastControlPlane(Routing(topology))`  | Carries out the actions; its routing's failures apply |
| `actionSpace` | `ActionSpace.of(topology, state)`           | The numbered list of all actions                   |
| `reward`      | `RewardFunction()`                          | The [reward](#reward) with default weights         |
| `masker`      | `ActionMasker(control)`                     | Action masks, without lookahead                    |
| `encoder`     | `ObservationEncoder()`                      | Encodes states as feature tables                   |

The action space is fixed when the environment is created, so index `i` always means the same
action. A policy network's output layer depends on this. The actions come in this order:

1. `NoOp`.
2. Per stream: `UseSourceTree`, `MoveRendezvousPoint` to each candidate, and Bidir on and off.
3. Per router: MoFRR on and off, then the SPT threshold levels.
4. Per router and upstream: remove the static RPF route, then set one through each neighbor.

On the benchmark network (500 streams, 117 routers) this comes to about 20,000 actions.

**`env.observe(state)`** evaluates the state with `StateMetrics` (delays, loads, delivery and
protection) and encodes the result as an `Observation`. The observation contains:

- `routers`: 16 features per router, such as fabric, replication and state-table utilization.
- `links`: 7 features per link direction (two rows per link).
- `streams`: 15 features per stream.
- `global`: 12 network-wide features.
- Graph indices for a graph neural network: link ends, stream sources, rendezvous points, and the
  tree entries with their fan-out.

The environment caches the evaluation of the last state it was asked about. Calling `observe`,
`mask` and `rewardOf` on the same state object therefore evaluates it only once.

**`env.mask(state)`** returns a `BooleanArray` the size of the action space, where `true` means the
action is allowed in this state. The mask rules out actions that make no sense or that break a
hard constraint:

- the stream or router is unknown, or the router has failed;
- the action changes nothing;
- the rendezvous point is not a candidate or cannot reach the source;
- Bidir is asked for without a rendezvous point;
- a static RPF route uses a link that does not work.

`ActionMasker(control, lookahead = true)` also builds the trees each action would produce, without
evaluating them. It then masks actions that lose receivers (for example an RPF loop), overflow a
router's state tables, or (for router actions) change no tree. For a router action, it builds
only the trees that the setting can change:

- MoFRR: only the standby paths. They are built on primary trees that are built once per state,
  because MoFRR does not change the primary tree.
- SPT threshold: only the shared trees whose switchover decision it flips.
- Static RPF route: only the streams whose source or rendezvous point is its upstream router.

On the benchmark network, masking the full action space with lookahead takes about 1.7 s.
`masker.reason(state, action)` returns the `MaskReason` for one action.

**Choosing `index`.** In the example, `mask.indices.first { … }` only stands in for a policy: it
picks the first allowed rendezvous-point move, and throws an exception if there is none. In
training, the agent chooses the index from the observation and the mask.

**`env.apply(state, index)`** looks up `actionSpace[index]` and then:

1. carries the action out with `action.applyTo(state, control)`, which returns a new
   `NetworkState` with rebuilt trees;
2. compares the two states with `Reconfiguration.between(before, after)`, which gives the changed
   streams and routers and the added, removed and modified entries;
3. evaluates the new state;
4. scores it with `reward.of(metrics, reconfiguration)`.

It returns everything as a `Transition(before, action, after, reconfiguration, reward, metrics)`.
`apply` does not check the mask: a masked action still runs if the control plane accepts it.
Filtering actions is the caller's job.

**`transition.reward`** is a `RewardBreakdown`. It has one field per penalty: `loss`, `delay`,
`jitter`, `efficiency`, `headroom`, `reconfiguration`, `protection` and `switchover`. `total` is
minus their sum, so 0 is the best score and lower is worse. The separate fields show why a reward
is low, for example whether delay budgets were exceeded or too many routers were changed.
`env.rewardOf(state)` gives the reward of a state as it stands, without a reconfiguration term.
Use it, for example, for the first state of an episode.

**No `step()` or `reset()`.** States are steady states with no time dimension, so the environment
has no episodes. Your code decides where an episode starts and ends, and passes each result on
to the next call:

```kotlin
var state = initial
repeat(100) {
    val observation = env.observe(state)
    val mask = env.mask(state)
    val index = policy.choose(observation, mask)
    val transition = env.apply(state, index)
    learn(observation, index, transition.reward.total)
    state = transition.after                  // continue from the new state
}
```

Because states never change, you can also branch: apply several candidate actions to the same
`state` and compare their `reward.total`. This is useful for search and planning, or to get many
training samples from one starting point.

### Building and testing

The simulator is a Gradle project (Kotlin, JDK toolchain auto-provisioned). Run all commands
from the `simulator/` directory:

```sh
cd simulator
./gradlew build              # compile main and test sources
./gradlew test               # run the test suite (benchmark-tagged tests are excluded)
./gradlew check              # tests + ktlint lint + coverage verification (80 % line coverage)
./gradlew ktlintFormat       # auto-format the code to the project's lint rules
./gradlew benchmark          # time the evaluation and the environment step; see below
```

The benchmark runs a generated network and measures evaluation speed, the cost of an environment
step, the masks' lookahead per kind of action and over the whole action space, and a reward
calibration. Useful properties:

```sh
./gradlew benchmark -Pstreams=500 -Prounds=10   # streams and evaluation rounds
./gradlew benchmark -Pparallel=false            # single-threaded analyses
./gradlew benchmark -Pjfr=profile.jfr           # record a flight recording for profiling
```

## License

MIT + NO CLAUDE License (MITNC-1.0) — see [LICENSE](LICENSE).
