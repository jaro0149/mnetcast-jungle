# Gap analysis: topology + network-state model as an RL simulation environment

Goal: use `TopologyBuilder` / `NetworkStateBuilder` (fed by `GalaxyTopologyGenerator` and
`NetworkStateGenerator`) as a near-realistic environment in which an RL agent **moves multicast replication
points** (in a native multicast network: rendezvous points and tree types) and is rewarded by the stream quality
the evaluation (`endToEndDelay`, `ReceiverQuality`) measures.

The Kotlin project lives in `simulator/` (run Gradle there, e.g. `cd simulator && ./gradlew check`). Paths below are relative to `simulator/src/main/kotlin/topology/`. Section 10 collects everything still open; section 11
is the roadmap built from it.

## 1. Verdict

The library is now **sufficient to train an agent on**: the static model is detailed where it matters, actions
change streams the way PIM would, the background reacts to them, the evaluation gives a graded, per-receiver
result with quantified loss, and one evaluation of a 500-stream network takes a fraction of a second. The
**environment layer** (`env/`, section 8) turns it into what a training loop consumes: observations, a numbered
action space with masks, the reward and the reconfiguration cost of an action.

Where things stand:

1. The **environment layer** exists (section 8): one state maps to one observation and mask, one action to the
   next state, its reconfiguration and its reward. There is deliberately no step / episode API (no time, see below).
2. **Speed** is adequate for experiments and small-scale training: ~0.15 s per full evaluation and ~0.1 s
   per action at 500 streams on a laptop, in parallel (~0.19 s and ~0.13 s on one thread; section 7). What is
   left is mostly the per-hop queueing arithmetic itself.
3. **Realism and levers:** no known gaps in what is modelled remain open. The agent can move RPs, switch trees
   (source, shared or bidirectional), set static RPF routes and SPT thresholds, and turn MoFRR on per router; how
   well the result survives single failures is measured (`protection`, `NetworkSummary.unprotectedViewers`), and
   the state right after a failure, before re-convergence, can be evaluated (`switchoverWindow`).

Deliberately out of scope (decision): a **time dimension** (churn, load variation over time, switchover
transients). Every state is a steady state; failures and repairs are new states.

## 2. Architecture

| Layer | Where | What |
|---|---|---|
| Static model | `model/` | `Topology` of `Router`s (hardware, buffers, QoS, slots, interfaces, RP eligibility, state limits) and `Link`s (medium, length, metrics, bundles) |
| Runtime state | `runtime/` | Immutable `NetworkState`: `MulticastStream`s (forwarding entries + `MulticastIntent`), `InterfaceLoad`s (background), `UnicastTrafficMatrix`, `MulticastPolicy` (router configuration) |
| Routing and control | `routing/` | `Routing` (SPF, ECMP, RPF, link and router failures), `MulticastTreeBuilder` (source, shared, bidirectional trees; MoFRR), `MulticastControlPlane` (the actions, re-convergence, switchover window), traffic-matrix routing, RPF validation |
| Evaluation | `runtime/StreamDelay.kt`, `NetworkSummary.kt`, `MulticastLoads.kt`, `FabricDemand.kt`, `Protection.kt` | Per-stream, per-receiver delay, jitter and loss; network summary; demand functions; single-failure protection |
| Builders | `builder/` | DSL: `topology { … }`, `networkState(topology) { … }` |
| Generators | `generator/topology/`, `generator/state/` | Seeded galaxy topologies and network states, all distributions in public settings |
| Environment | `env/` | Observations, action space and masks, reward, reconfiguration cost (section 8) |

Strengths worth keeping:

- Static `Topology` and runtime `NetworkState` referencing it by id: one topology, many snapshots.
- Constraints are separate functions (`egressDemand`, `replicationDemand`, `fabricDemand`, `forwardingDemand`)
  rather than a single throughput number.
- `FabricDemand` contention per `MulticastFabricPriority`; network-calculus queueing bounds with burst growth;
  per-hop decomposition (`HopDelay`).
- Deterministic seeds everywhere.

## 3. Multicast control plane

### 3.1 Replication semantics: native multicast trees (decision 2026-12-19)

mnetcast uses **native multicast trees** (PIM-SSM / PIM-SM style), not overlay replication segments. Every router
on a tree holds forwarding state, at most one copy of a stream crosses a link, and copies are made where the tree
branches (`MulticastForwardingEntry`: one entry per router, a set of outgoing interfaces). Replication points
are not placed freely; they emerge where the receivers' paths split. The agent steers them with the levers a real
network has: **RP placement per group**, the **tree type** (source tree, shared tree, or bidirectional shared
tree) and router configuration (section 3.2).

### 3.2 Streams, intents and actions

- `MulticastIntent(sourcePort, receivers, rendezvousPoint, viewers, bidirectional)` says what a stream should do;
  `rendezvousPoint = null` is the shortest-path tree, `bidirectional = true` a Bidir-PIM tree through the RP.
  `MulticastStream.intent` is optional: streams known only by their forwarding state are evaluated but cannot be
  rebuilt. Derived: `replicationPoints`, `receiverPorts`, `unreachedReceivers`.
- `MulticastTreeBuilder.sourceTree` / `sharedTree` / `bidirectionalTree` / `tree(intent, flow)` build trees from
  RPF joins. Shared trees apply PIM's (S,G,rpt) prune rule, so a router on both the source → RP path and the RP
  tree keeps one entry.
- **Bidirectional trees** (`bidirectionalTree`, Bidir-PIM). The receivers join towards the RP as on a shared tree;
  the source's router sends the stream up towards the RP until it meets that tree; on the union, a tree, the
  stream flows from the source in every direction. Compared with PIM-SM:
  - receivers below the source's path get the stream where their join meets it, without the detour through the
    RP and back; but the stream always travels up to the RP, receivers there or not (the RP's entry may then have
    no outgoing interfaces, the only entry that ends a stream);
  - no registers and no (S,G) state: routers holding a join keep one (*,G) per group whatever the number of
    sources, and routers that only send the stream up keep none (`MulticastRouteKind.GROUP_RANGE`, Bidir-PIM's
    per-range state, counted against no limit);
  - joins and the upward path are hashed on the group, so all sources of a group share the tree; no SPT
    switchover and no MoFRR.

  `setBidirectional(state, stream, enabled)` switches a stream with an RP; `moveRendezvousPoint` keeps the choice,
  `useSourceTree` clears it, and a failed RP without a fallback leaves the stream on its source tree.
- `MulticastControlPlane` is the action interface: `moveRendezvousPoint`, `useSourceTree`, `setBidirectional`,
  `join`, `leave`, `apply(intent)`, the policy levers below, `rebuild`, `rebuildAll` and `switchoverWindow`
  (failures, section 3.3), `rerouteBackground`. States are immutable; an action returns a new state in which one
  stream changed (`NetworkState.withStream`, which keeps the indices and the evaluation's starting point, see
  section 7) and the background was re-routed.
- **Router configuration levers** (`NetworkState.multicastPolicy`, `runtime/MulticastPolicy.kt`): what the routers
  are configured with, as opposed to what receivers ask for. The tree builder and every control-plane action use
  the state's policy; `setRpfOverride`, `removeRpfOverride`, `setSptThreshold`, `setMofrr` and `applyPolicy`
  change it and rebuild only the streams whose trees change (others keep their evaluation starting point).
  `validateRpf` and the state builder (`multicastPolicy = …`) honour it too.
  - **Static RPF routes** (`RpfOverride(router, upstream, neighbor)`, `ip mroute`): on `router`, the reverse path
    towards `upstream` (a source's router, or an RP) goes through the adjacent `neighbor` instead of unicast
    routing; joins and the stream follow, and the next router continues with its own lookup. This moves branch
    points without changing unicast (the background stays where it is). An override applies only while the link
    to its neighbor works. One that sends a join back to a router it already passed is an RPF loop: those
    receivers are reported as not reached, which is the cost an agent pays for a bad override.
  - **SPT switchover thresholds** (`sptThresholds`, `ip pim spt-threshold`): a last-hop router whose threshold the
    stream's bandwidth exceeds (`Bandwidth.ZERO` = every stream, PIM's default; unlisted = never) leaves the shared
    tree for this source. It joins the shortest-path tree, and, as the source branch already did, prunes the
    source from the shared tree above it: the result is a hybrid tree, the switched routers on (S,G) state and the
    others on (*,G). Their (*,G) joins stay up to the RP (control state). If every last hop switches, the branch
    through the RP is trimmed and the tree equals the source tree. Thresholds are per router, so the lever sits
    between "never" (`sharedTree`) and "always" (`useSourceTree`) per stream and per site: e.g. switch the UHD
    channels at the large sites only.
  - **MoFRR** (`mofrr`, multicast-only fast reroute): a router with it joins every source or shared tree it is on
    from a second neighbor too (`MulticastForwardingEntry.standby`). From that neighbor the join follows the RPF
    lookups towards the same upstream (the source's router for (S,G), the RP for (*,G)) until it meets the tree,
    and the routers on the way forward a standby copy, which the protected router receives and drops. Of its other
    neighbors it takes the one whose path never returns to it and does not meet the tree at or below it, meets the
    tree highest above it (the longest protected stretch of its primary path), is shortest, then has the smallest
    router id; without one it has no standby. The standby copy costs what it really costs: link bandwidth, queue
    share, the receive port (`multicastIngress`) and state on the routers of its path. Bidirectional trees are not
    protected. What it buys is measured in section 3.3.
- **RP eligibility:** `Router.rendezvousPointCandidate`; `rendezvousPointCandidates` (live candidates) is the RP
  action space; other routers are refused.
- **Multicast state limits:** `MulticastReplication.maxRoutes` / `maxOutgoingInterfaces`. Usage comes from
  `NetworkState.multicastRouteTable(router)`, one `MulticastRoute` per PIM entry, with `multicastRoutes` and
  `outgoingInterfaceEntries` as its sizes:
  - **(S,G)** (`MulticastRouteKind.SOURCE_SPECIFIC`) per group and source on shortest-path trees and on a shared
    tree's source branch,
  - **(*,G)** (`SHARED`) per group below the RP, one entry for all sources of the group, outgoing lists merged,
  - the RP of a unidirectional shared tree keeps the group's (*,G) and an (S,G) per registered source, even when
    the tree was pruned past it (Bidir-PIM has no registers),
  - none on routers of a bidirectional tree that only send the stream up to the RP (`GROUP_RANGE`, per-range
    state).

  Each `MulticastForwardingEntry` carries its `kind`, set by `MulticastTreeBuilder.sharedTree` and
  `bidirectionalTree` (default (S,G) for hand-made entries). Streams are keyed by `source`, else the intent's
  source port, else their id. Limits are reported, not enforced: in `streams` order a stream is installed on a
  router if the entries it adds there (shared ones are free) and the outgoing interfaces it adds fit; streams that
  do not are not forwarded, which the evaluation reports as a loss.

  **Shared-tree state besides forwarding** (`MulticastStream.controlState`, `MulticastControlState`). A stream has
  one forwarding entry per router, but PIM keeps more state for a shared tree. `MulticastTreeBuilder.sharedTree`
  computes that extra state (`bidirectionalTree` the (*,G) joins its entries do not list); the control plane and the generator store it on the stream. It counts against the
  limits and changes no forwarding:
  - **(*,G) joins stay in place.** Every receiver's join runs up to the RP, even where the stream's packets come
    another way. Take a router A on the source branch (the RP's path to the source) with shared-tree receivers
    below it. A forwards to them from its (S,G) entry, whose list inherits the (*,G) list, but A still holds the
    (*,G). So does every router between A and the RP, pointing back at A, and the RP's (*,G) lists its receivers'
    side.
  - **(S,G,rpt) prunes.** Routers told not to send the source's packets down the shared tree, because the
    receivers below get them on the source branch, keep prune state. Routers key it like an (S,G) entry: it is an
    (S,G) route without interfaces, and counts as one route unless the router has that (S,G) anyway.
  - Both also apply on routers that forward nothing for the stream (e.g. a (*,G) join path that leaves the source
    branch under asymmetric metrics); `streamsWithStateAt` includes them.

  Effect on the benchmark topology (117 routers, default limits):

  | Streams, shared-tree share | Routes without / with this state | Fullest table |
  |---|---|---|
  | 500, 30 % (generator default) | 12 190 / 12 960 (+6 %) | 8.3 % → 8.8 % |
  | 2 000, 100 % | 48 855 / 58 640 (+20 %) | 33 % → 45 % |

  The extra state sits on the core routers next to the source sites and RPs (one went from 2 201 to 3 687 routes).
  It grows with the length of the source branch, so an RP far from the source now costs the state it really does.
  One approximation is left: a stream that does not fit a router's table where it has only this extra state loses
  nothing there (its forwarding is unaffected); in PIM the missing join could cut off the receivers behind it.

- `validateAgainst` checks references and intents (edge ports, RP candidates, tree enters on the source and
  leaves only on receivers); `networkState(topology, validate = false)` skips it in simulation loops.

### 3.3 Failures, protection and the switchover window

Failures are not events in time (section 1) but other states: the converged one, and the one in between.

- **Failures:** `rebuildAll` with a `Routing` that has failed links or routers re-converges every stream. A
  stream whose RP failed is re-mapped to `fallbackRendezvousPoint` (highest hash of group and candidate among the
  live candidates that reach the source, as PIM's bootstrap router does), or to its source tree if there is none.
  Receivers on failed routers stay in the intent and are reported as not reached.
- **RPF validation:** `MulticastControlPlane.validateRpf(state)` (`routing/RpfValidation.kt`) compares every
  stream's entries with the tree the network would converge to and reports `RpfMismatch`es, with the receivers
  below: `ROUTER_FAILED` and `UPSTREAM_DOWN` (traffic lost now); `SWITCHED_TO_STANDBY` (the primary upstream is down
  but the MoFRR standby link works, so the router runs on its standby copy); `WRONG_INTERFACE`, `NOT_ON_TREE`,
  `MISSING_STATE`, `OUTGOING_DIFFERS`, `STANDBY_DIFFERS` (stale state). A separate check: the evaluation knows no
  routing.
- **Protection** (`NetworkState.protection`, `StreamProtection`, `ReceiverProtection`). What MoFRR buys is not
  visible in a converged state: after a failure PIM re-converges (`rebuildAll`) and the receivers get their stream
  again, only later. So, per receiver port, the analysis lists the links and transit routers whose failure would cut
  the receiver off before re-convergence. Copies stop at the failed element, and a router with a working standby
  switches to it. Without MoFRR every link and transit router of the path counts. `NetworkSummary.unprotectedViewers`
  sums the viewers of receivers with at least one such failure, for the reward. Only the forwarding counts: a
  standby path that would be overloaded once it carries the stream still counts as protection. The result depends on
  the stream's forwarding alone and is cached per stream.
- **Switchover window** (`MulticastControlPlane.switchoverWindow(state)`). The state as the data plane carries it
  right after the failures of the control plane's `Routing`, before PIM re-converges:
  - a router keeps its entry while a copy still reaches it; a MoFRR router whose primary copy stopped takes its
    standby copy (the standby interface becomes its incoming one, so no standby is left);
  - a router no copy reaches loses its entry, so its receivers are reported as not reached;
  - copies are no longer sent onto links that are down (a router may be left forwarding to nobody).

  Intents, control state and the policy stay as they are; the background is re-routed around the failures (unicast
  converges, or is protected, well before multicast is rebuilt). Streams the failures do not touch stay the same
  objects, so the evaluation starts from where the state's left off. The ordinary evaluation of this state gives what
  `protection` cannot. The standby copy's load on its links is already part of the converged state, since it flows
  all the time; what only the window shows is that the receivers now get that copy, with whatever loss and delay its
  path gives it, together with the viewers lost behind unprotected failures. A reward can weigh the window against
  the converged state (`rebuildAll`) by how long re-convergence takes.

## 4. Routing

- `Link.metric` / `reverseMetric` (`null` = automatic, `Link.autoMetric(capacity)` against a 1 Tbps reference);
  a bundle is one adjacency costed by its aggregate capacity.
- `Routing(topology, failedLinks, tieBreak, failedRouters)`: Dijkstra per destination, lazy and cached; ECMP
  next-hop sets; `distance`, `path`, `rpf`; `EcmpTieBreak.HIGHEST_NEIGHBOR` (classic PIM) or `FLOW_HASH`; bundle
  members by a stable (S,G) hash. A failed router takes its links down and cannot be reached.
- **Neighbor addresses:** `NetworkInterface.address` (dotted IPv4). `HIGHEST_NEIGHBOR` picks the equal-cost
  neighbor whose interface towards us has the highest address, as PIM does; neighbors without addresses rank
  below, by router id (the old rule, so hand-built topologies keep their trees). The galaxy generator numbers every
  physical link with a /31 from 10.0.0.0/8; endpoint ports stay unnumbered.
- `Routing.spread(from, to)` splits unicast evenly over equal-cost next hops and bundle members (used by the
  background). Multicast takes one path per flow, as RPF does.

## 5. Background traffic

A routed unicast traffic matrix (`generator/state/BackgroundTrafficPlanner.kt`, `runtime/UnicastTrafficMatrix.kt`,
`routing/TrafficMatrixRouting.kt`), independent of the multicast placement, so moving a tree frees or squeezes
background only where it really would:

- **Demands:** per connected component a gravity matrix between routers from the endpoint ports' offered rates
  (`meanInterfaceLoad`), plus **Internet transit** (`transitShare` 0.3 of the traffic comes in from outside,
  `transitUpstreamRatio` 0.25 of that goes back), weighted by **hot spots** (`hotSpotProbability`,
  `hotSpotFactor`). Scaled down if the busiest link would exceed `maximumLinkUtilization` (0.8).
- **Transit providers:** a port with `NetworkInterface.transitProvider` connects to a network outside the
  topology (transit, peering); it has no link and no subscribers, and is not an endpoint port
  (`Topology.isEndpointPort`, `Topology.transitPorts`), so no source or receiver is placed there. Transit traffic
  enters and leaves on these ports: each provider carries its volume share, split over its ports by speed. The
  state generator ranks providers at random with weights `1 / rank^transitProviderSkew` (1.0: with three
  providers the largest carries ~55 %). The ports are real ingress and egress interfaces, so a provider's port can
  saturate and the gateway's fabric sees the traffic. A component without transit ports falls back to the
  `transitGateways` best-connected portless routers, whose traffic enters on no modelled port.
- **Routing:** each demand is spread over its equal-cost paths; flow is conserved at every router; demands to
  unreachable routers are not sent (`RoutedTraffic.unroutable`).
- **Back-off:** background (TCP) gets only what multicast (UDP) leaves on each interface, shared weighted max-min
  fairly; background never overloads an interface, multicast can. Routed around the **delivered** multicast
  (packets dropped upstream leave room behind).
- **Re-routing:** the matrix is kept in `NetworkState.backgroundMatrix`; every control-plane action and
  `rebuildAll` re-route it (`rerouteBackground`). Queue mix, bursts and packet sizes of each port survive
  (`InterfaceLoad.backgroundMix`).
- **Fabric:** the routed matrix tells which part of each port's background comes from / goes to another
  forwarding engine (`backgroundFromFabric`, `ingressBackgroundToFabric`), which `fabricDemand` uses.

## 6. Evaluation (`StreamDelay`)

`endToEndDelay` / `endToEndDelays` walk each stream's tree hop by hop (fixed transit, queueing, link delay,
replication skew) and give a `StreamDelayReport` with one `ReceiverPath` and one `ReceiverQuality` per receiver,
plus structured `QosFinding`s.

- **Service rate:** `Router.workConservingServiceRate` gives a queue what it really gets with the other queues at
  their demand (priority queues first, then weighted max-min sharing, shapers respected). Guaranteed figures are
  kept separately (`guaranteedServiceRate`, `guaranteedDelayBound`); exceeding the guarantee within the actual
  share is a warning.
- **Delay and jitter:** per hop `expectedQueueingDelay` (M/D/1 wait + half the own burst + blocking by other
  queues' frames) and its deviation; per receiver `expectedDelay`, `jitter` = 2.33·sqrt(Σ deviation²) (queues,
  at most their bound, plus replication, see below), and `delayBound` (network-calculus bound at the current
  load).
- **Loss per cause** (`HopDelay.losses`): ingress overload, queue overload, buffer overflow, fabric, replication,
  forwarding, state tables, MTU. `ReceiverPath.lossRate = 1 − Π(1 − hop loss)`.
- **Delivery fixed point:** dropped packets do not load later hops. `NetworkState.delivery(topology)` gives the
  share of each stream arriving at each router and each queue, and the bursts streams bring into each queue;
  every demand function takes it. All streams are analysed together until shares and bursts settle (tolerance
  1e-6, at most 50 rounds; rounds are taken undamped while they converge fast and averaged when they stall or
  oscillate). Bursts grow per hop by carried rate × queueing delay, capped by the queue depth; competing streams
  bring their own grown bursts. Peak rate behind the entry router is what the upstream queue can send.
- **Replication:** software replication (`MulticastReplication.softwareLatency`) adds CPU-path latency and
  sequential copies; ingress replication skews copies to other engines (`Router.replicationSkew`).
- **Replication jitter:** the copy's place among copies made one after another varies (uniform over the skew,
  σ = skew/√12, for software and ingress replication). On the CPU path two more parts come in: the CPU's own
  latency spread (`MulticastReplication.softwareJitter`, σ; generator 20 µs) and the wait for a busy CPU,
  `HopDelay.replicationWait`, an M/D/1 wait at the router's replication utilization with the packet's copies as
  the service time (utilization capped at 0.99; above 1 the copies are lost as replication overload). The wait
  counts in `expectedDelay`; all three spreads go into `HopDelay.replicationDeviation` and into `jitter`, which
  adds them to the queues' part as independent (`sqrt(a² + b²)`). The bounds leave the CPU out: scheduling has
  no worst case. So moving replication onto a busy software router now costs jitter as well as delay.
- **MoFRR standby copies:** a copy that arrives on a router's standby interface ends there (it is dropped, never
  forwarded), after loading the links and queues on its way and the receive port (`StreamDelivery.standbyAt`, part
  of the fixed point). Receivers get it only in the switchover window (section 3.3).
- **Findings:** `QosFinding(code, severity, at, magnitude, affectedReceivers, message)`, one `FindingCode` per
  check, magnitude mostly a loss rate.
- **Viewers (subscriber weights):** every receiver has viewers, the subscribers watching the stream behind it
  (`MulticastIntent.viewers`, default 1 per receiver). They are carried into `ReceiverQuality.viewers`, which is
  the receiver's weight in a reward. `StreamDelayReport` sums them: `viewers`, `lostViewers` (Σ viewers × loss
  rate), and `viewersOverBudget` (unreached receivers included). `MulticastControlPlane.join` takes the viewers of
  the new receiver.
- **Network summary:** `NetworkState.networkSummary(topology)`: link utilization (max, p95), multicast link
  bandwidth (tree cost), active RPs, replication and state-table headroom per router, viewer totals
  (`viewers`, `lostViewers`, `viewerLossRate`, `viewersOverBudget`) and `unprotectedViewers` (section 3.3).
- Results are cached with the state instance (per topology object), so reports, `delivery` and
  `networkSummary` of one state share one evaluation.

## 7. Evaluation speed

Benchmark: `./gradlew benchmark` (`simulator/src/test/kotlin/topology/benchmark/EvaluationBenchmark.kt`, `-Pstreams=…`,
`-Prounds=…`, `-Pjfr=file` for a flight recording): a generated galaxy topology of 4 clusters (117 routers) with
a generated state; a full evaluation of a fresh state, and an RP move with its evaluation.

| Streams | Forwarding entries | Full evaluation | RP move + evaluation | Before speed II | Before the first round of work |
|---|---|---|---|---|---|
| 100 | 2 320 | 0.05 s (0.07 s) | 0.06 s (0.07 s) | — | 17.5 s / 74 s |
| 500 | 11 563 | 0.14–0.16 s (0.19 s) | 0.10–0.13 s (0.13 s) | 2.4 s / 2.4 s | did not finish in minutes |

Medians, analyses in parallel (on one thread in brackets), on a 6-core, 15 W laptop CPU (i3-1215U) with nothing
else running. Parallel runs vary most, as the CPU lowers its clock under load on all cores. The benchmark runs
without JaCoCo: its coverage probes, written by every thread, made parallel analyses slower than one thread
and the sequential code ~25 % slower (earlier measurements here were taken with them).

What made the difference:

- **Indices.** `Topology` (router by id, link by endpoint, bundle by id), `Router` (interface by name, interfaces
  per engine, engine per slot) and `MulticastStream` (entry by router) build their lookups once. `NetworkState`
  has a lazy index of stream positions per outgoing port, incoming port, router and RP, and of loads per router
  (`streamsOut`, `streamsIn`, `streamsAt`, `streamsWithStateAt`), in stream order, so results are unchanged.
- **Evaluation context.** One `Evaluation` per state shares, per egress port, the streams, background and packet
  sizes of every queue, and per stream its traffic profile at every router; one `Round` per delivery round shares
  utilizations, replication, forwarding and fabric demands, and per egress port the demand and the aggregate
  profile of every queue (each stream takes its own part out, exactly, in integer units). Hops look up their port
  once instead of every queue's values one by one.
- **Incremental update.** `NetworkState.withStream` updates the index for the one changed stream, and the new
  state's fixed point starts from the delivery the old state settled on, with only the changed stream starting
  over (`withInterfaceLoads` likewise for re-routed background). The control plane uses both.
- **Convergence.** Adaptive damping instead of averaging every round: a round is taken undamped while the
  change shrinks by at least 10 % per round, and averaged with the previous delivery otherwise. Requiring it to
  halve (the first rule) damped rounds that were converging steadily at ~0.5 per round: networks that needed ~20
  rounds now need 8–9, the others stay at 5–7.
- **Parallel analyses.** Within a round the streams' analyses only read the previous round, so they run on the
  common fork-join pool (from 32 streams; the memos are arrays or concurrent maps that read without locking).
  Each analysis also measures its own change for the convergence test. Results are identical to one thread
  (`IncrementalEvaluationTest`). Off with the system property `sk.open.topology.parallelEvaluation=false`, e.g.
  when environments already run one per core (`./gradlew benchmark -Pparallel=false`).
- **Background re-routing.** `rerouteBackground` alternates routing and delivery. It starts from the delivery the
  previous state settled on (not from the offered load), and stops once no interface's background moves by more
  than 1e-6 of its speed (instead of on exact equality, which spent passes on changes of a few hundred bps): an
  RP move takes one settle and two routings instead of 3–4 of each. `Routing.route` prepares a matrix once per
  routing (each demand's spread over its paths, its edge shares and fabric crossings, none of which depend on
  multicast); each pass only sets the capacities multicast leaves and shares them out.
- **Stored derived values.** A link's delay, a receiver path's delay sums, a policy's weighted queues and a
  stream's entry points are computed once instead of on every access (they are immutable);
  `networkSummary` builds each router's route table once.
- **Positions instead of keys.** Each stream has a layout (`StreamLayout`): its forwarding entries numbered, and
  every outgoing interface of every entry numbered as a slot. A delivery holds per stream an array of arriving
  shares by entry and arrays of offered shares and bursts by slot; the walk writes them by position, the
  convergence test compares them by position, and the per-port context records the slots of its streams, so the
  hot reads are array reads. Keyed reads (`arrivingAt`, `offeredAt`) remain for the single-interface
  `NetworkState` demand functions, and positional reads fall back to them for a delivery of another layout.
  Interfaces and routers are numbered per topology, so the per-state and per-round memos (ports, installed state,
  fabric demands) are arrays indexed by those numbers. A per-stream plan holds
  the routers, interfaces, links, next entries, transit delays and replication skews along the tree, and per
  port the queues' depths, guaranteed rates and non-preemption delays are computed once per state. Loop
  detection marks entries on the walk's path instead of copying a set per hop. Reports (unreached receivers,
  budget findings, quality) are built in the final round only.
- **Array fair sharing.** The prepared background matrix numbers its resources and records per resource its
  demands and offers; progressive filling then re-sums only the resources of the demands frozen in a step (in
  the same order, so the sums are bit-identical), and the routed loads are added up in arrays. On the parallel
  path this took background routing from ~20 % of the main thread to ~1 %. `networkSummary` computes each port's
  multicast once and builds route tables in parallel.
- **Demands in one pass.** `MulticastLoads` sums the multicast egress and ingress of every interface and the
  replication and forwarding demand of every router in one pass over the streams' positions (integer sums, so
  equal to the per-interface functions). Each round, `networkSummary` and every background routing use it
  instead of asking per interface and router.
- **Service rates.** The work-conserving service rate of each port's queues has its demand-independent parts
  (shaped rates, queues served first, weighted queues) computed once per port (`ServiceRates`); per hop it runs
  on arrays of queue demands, with the same arithmetic in the same order as
  `Router.workConservingServiceRate`, which now delegates to it.
- **Per-queue arithmetic** (~25 % less time per round). Three things allocated objects on every hop of every
  round for nothing:
  - finding messages were formatted (rates and sizes turned into text) in every round, although only the final
    round's reports keep them; they are now built when the report is (`PendingFinding.message` is a function);
  - each port's queue aggregates are added up from plain numbers instead of a thinned `TrafficProfile` per stream,
    and no longer keep a set of member ids (a stream that reaches a hop is always in its queue);
  - each slot's QoS policy and queue are looked up once per stream plan, and the expected wait takes the shorter
    of two durations without boxing them.

  Results stay bit-identical (fingerprint as below).
- **Small leftovers** (a few per cent, within the laptop's noise). Queue checks in `Router.minimumServiceRate` and
  `nonPreemptionDelay` compare by identity before the data-class comparison, and each walk fetches its stream's
  installed flags per entry once instead of asking each router's set of installed streams per round.

**Where the time goes.** An RP move is one warm settle of ~5 delivery rounds and two background routings; a full
evaluation one cold settle of ~9 rounds. On one thread a round costs ~20 ms at 500 streams, nearly all of it the
per-hop queueing arithmetic (delay bounds, expected waits in `Duration` arithmetic, service rates, burst growth).
Two options were left out because each would gain only a few per cent:
- computing the waits in raw doubles: matching `Duration`'s rounding at every step is fiddly, and without it
  results shift by a nanosecond;
- sharing receiver paths instead of copying the upstream hops per hop: this needs a linked structure behind
  `ReceiverPath`.

Parallel analyses gain ~1.3–1.6x on the 6-core laptop, which lowers its clock under load on all cores; the main
thread spends ~80 % of its time helping with analyses. The protection analysis in `networkSummary` is cached per
stream and costs ~0.1 % of an evaluation.

Every step of speed IV was checked with a fingerprint of the benchmark results (end-to-end reports, summaries
and interface loads before and after RP moves): it stayed bit-identical. The same holds for speed V and the
per-queue arithmetic.

**Rounds.** The first rounds of a cold evaluation change the delivery wholesale: round 0 meets structural losses
(full state tables, MTU, RPF), the next two or three the loss cascades through shared queues. After that each
round cuts the change 10–100 times, so acceleration of the tail (e.g. Anderson mixing) would save at most one
round in 8–9, and was not done. Seeds of the benchmark network needed 5–22 rounds under the first damping rule;
now 5–9.

What did not help (measured, so it is not tried again):

- **Dirty tracking per round** (re-analysing only streams whose inputs changed, either by router overlap or by
  recording the exact values each analysis read). Streams are coupled through shared queues, router-wide
  replication and fabric loads: during the fixed point nearly every stream's inputs move by more than the
  tolerance in every round, so ≥ 95 % of the analyses ran anyway, at the cost of the bookkeeping.
- **A larger heap** for the benchmark (2 GB instead of 512 MB): no change.

**Exact mode.** A warm-started evaluation may differ from a cold one within the fixed point's tolerance; a finding
exactly at a threshold (e.g. a port at 100 % + 1e-8) can then appear in one and not the other. Tests compare
both on significant findings and loss rates (`IncrementalEvaluationTest`). For reproducible rewards,
`MulticastControlPlane(routing, exact = true)` returns states without history (`NetworkState.withoutHistory()`,
evaluated from scratch) and re-routes the background from the offered load until it repeats exactly: the same
state then evaluates to the same result whatever actions led to it, at about the cost of a cold evaluation per
action.

## 8. Environment layer (`env/`)

The layer between the simulation and a learner. It holds no state between calls: a state maps to an observation
and a mask, a state and an action to the next state and its reward. Where an episode starts and ends, and which
state an action is taken in (e.g. resetting to a generated state, or to `rebuildAll` after a failure), is the
caller's choice; there is no step / episode API, as there is no time (section 1).

- **`MulticastEnvironment(topology, initial, control, actionSpace, reward, masker, encoder)`**: `observe(state)`,
  `mask(state)`, `apply(state, action or index)` → `Transition(before, action, after, reconfiguration, reward,
  metrics)`, `rewardOf(state)`. Observing, masking and rewarding one state evaluate it once (`StateMetrics`, kept
  for the last state asked about), so observing `transition.after` costs nothing extra.
- **`StateMetrics(state, routing)`**: the evaluation the observation and the reward share, lazily: reports,
  `networkSummary`, delivery, protection, multicast loads, fabric demand per router, and per router replication,
  forwarding, fabric and state-table utilization; `maxUtilization` over links, fabrics and replication.
- **Actions** (`EnvironmentAction`): `NoOp`; per stream `MoveRendezvousPoint`, `UseSourceTree`, `SetBidirectional`;
  per router `SetMofrr`, `SetSptThreshold`, `SetRpfOverride`, `RemoveRpfOverride`. Each is carried out by the
  control plane (`applyTo(state, control)`). Joins and leaves are not actions: they are what users do.
- **Action space** (`ActionSpace.of(topology, state, ActionSpaceSettings)`): the actions numbered in a fixed order,
  the same index meaning the same action in every state with the same streams: no-op; per stream source tree, an RP
  move per candidate, bidirectional on and off; per router MoFRR on and off; per last-hop router (one with endpoint
  ports) one SPT threshold per configured level (default: never, always); per router and upstream (the streams'
  source routers and the RP candidates) a removal and a static RPF route per adjacent neighbor. Each group can be
  turned off. On the benchmark network (117 routers, 15 RP candidates, 500 streams) this is 20 241 actions, 7 500
  of them RP moves.
- **Masks** (`ActionMasker(control, lookahead)`, `mask(state, space)`, `reason(state, action)` → `MaskReason`).
  Always masked: unknown streams or routers, streams without an intent, actions that change nothing, RPs that are
  not live candidates or cannot reach the source, bidirectional trees without an RP, failed routers, static RPF
  routes over a link that does not work. With `lookahead` each remaining action's trees are built (nothing is
  evaluated) and the action is masked if it loses receivers (`RECEIVERS_LOST`: RPF loops), overflows a state table
  that fitted (`STATE_TABLE_OVERFLOW`; the table is rebuilt only where the new routes could reach the limit), or is
  a router action that changes no tree (`NO_EFFECT`). Hard violations are thus kept out of the policy's choice
  rather than penalised in the reward. Lookahead cost per action on the benchmark network: 20–30 µs
  for RP moves and source trees, ~130 µs for bidirectional switches, ~0.2 ms for a static RPF route, ~2 ms for an
  SPT threshold and ~6 ms for MoFRR (which rebuilds every stream on the router); the whole space ~2.5 s. It masks
  about three quarters of the static RPF routes the plain mask allows. So mask the whole space without lookahead
  every step, and check the chosen action (or the space once per episode) with it.
- **Observation** (`ObservationEncoder.encode(metrics)` → `Observation`): feature tables (`FeatureTable`, row-major
  floats with names) per router (16 features: RP candidate, failed, RP of how many streams, MoFRR, SPT threshold,
  streams and replicating streams there, replication / forwarding / fabric / route-table / outgoing-table
  utilization, software replication, viewers and lost viewers behind it), per link direction (7: down, utilization,
  multicast utilization, capacity, delay, metric, streams), per stream (15: bandwidth, budget, viewers, receivers,
  intent, tree type, unreached / lost / over-budget shares of its viewers, worst delay and jitter over its budget,
  replication points, tree size, unprotected share) and network-wide (12), plus the graph: link ends, each stream's
  source and RP router, and the stream × router incidence of the trees with fan-outs, for graph policies. Rows
  follow `Topology.routers`, `Topology.links` (two rows each) and `NetworkState.streams`. Scales are of order 1:
  shares and utilizations as they are, bandwidth `log10(bps)/12`, delays per budget or per 100 ms, counts as shares.
- **Reconfiguration cost** (`Reconfiguration.between(before, after)`): per action the streams whose forwarding or
  control state changed, the routers with any change, forwarding entries added, removed or modified, control-state
  changes, and the routers whose configuration (static RPF routes, SPT threshold, MoFRR) changed. Streams that are
  the same object in both states are skipped, so a single action's diff is cheap. Background re-routing is not
  counted.
- **Reward** (`RewardFunction(RewardWeights, scenarios).of(metrics, reconfiguration)` → `RewardBreakdown`, one
  weighted penalty per term, `total` = minus their sum):

  ```
  reward = − Σ w_r · [ α·lossRate(r) + β·min(cap, max(0, expectedDelay(r) − budget_s)/budget_s) + γ·jitter(r)/budget_s ]
           − δ · multicast bandwidth on links in Gbps (NetworkSummary.multicastLinkBandwidth)
           − ε · max(0, max link / fabric / replication utilization − threshold)
           − ζ · routers the action reconfigured (Reconfiguration.routers)
           − η · viewers a single failure would cut off (NetworkSummary.unprotectedViewers)
           − θ · Σ_scenarios weight · (the first line, in the scenario's switchover window)
  ```

  `w_r` are the receivers' viewers (`ReceiverQuality.viewers`). With `perViewer` (default) the viewer sums are
  divided by all viewers, so the loss term is α × the viewer-weighted loss rate and the reward does not grow with
  the audience. Unreached receivers count with loss 1 and no delay or jitter term; streams without a budget have
  neither term. Defaults: α 1, β 0.1, γ 0.05, δ 0 (its scale depends on the network: set it per topology), ε 0.5
  above 0.8, ζ 0.001, η 0.05, θ 1, cap 10 budgets. `FailureScenario(failedLinks, failedRouters, weight)` weighs
  the switchover window (`switchoverWindow`) of likely failures, e.g. by probability × re-convergence time; each
  costs a background re-routing and an evaluation per reward, so keep the list short.

Cost of a step on the benchmark network (observe, mask without lookahead, a random allowed RP move, its
reconfiguration and reward; `./gradlew benchmark`): 57–73 ms median, against 32 ms for the RP move and its
evaluation alone, both measured on the same machine (a faster one than section 7's laptop). The difference is the
network summary, the fabric demands and route tables of the observation, and the mask over 20 241 actions.

## 9. Generators

### 9.1 Topology (`GalaxyTopologyGenerator`, `GalaxySettings`)

Galaxies (core, transport, access tiers) in clusters, bridges and island chains, with sampled bundles, media,
port speeds, MTUs, shapers, QoS overrides, router hardware, buffers (shared or VOQ), RP candidates, state limits
and optional software replication. All distributions are public settings.

- **Metrics:** Gaussian around the automatic metric (σ 25 %), biased by place and medium: core-to-core × 0.5,
  inter-galaxy × 1.5, inter-cluster × 2, island chains × 3, radio relay / FSO a further × 2.
  `GalaxyLinkSettings.UNBIASED_METRICS` turns the biases off.
- **Geography** (`geographicLengths`, default on; `generator/topology/RouterPlacement.kt`): routers stand in
  **sites** (`Router.site`, buildings / points of presence) on a plane. Galaxy centres follow a random walk
  ~`interGalaxyLength` apart; a galaxy's core routers share one site at the centre; its other routers are grouped,
  in plan order and within one tier, into sites of about `routersPerSite` (2.0) scattered by `intraGalaxyLength`;
  bridges and islands get their own sites next to their neighbours. Routers of a site are within ~20 m. A link's
  length is the distance × a route factor (1.2–1.5), so lengths are consistent with each other.
  - Inside a site a link is an in-building patch of at most 95 m: multi-mode fibre or twisted pair with
    `inSiteShortReachProbability` (0.7), otherwise single-mode; never wireless.
  - Between sites a medium is drawn by its share and used only where its reach covers the length (twisted pair
    only between neighbouring buildings, radio relay and FSO only here).
  - Off: lengths drawn per link, no sites.
  Not modelled: terrain, and fibre rings as a physical layout (rings exist in the graph: cluster closing links).
- **Transit providers:** `transitProviders` (3) providers `transit-N`, each with one `transitPortSpeed` (100G)
  port on `transitAttachments` (2) distinct core or bridge routers (routers without endpoint ports first).
- **Subscriber sites:** every edge port serves a site of `NetworkInterface.subscribers` households. Sizes are
  log-normal (`meanSiteSubscribers` 500, `siteSubscriberSpread` 1.0: many small sites, a few large ones). They are
  drawn from a random sequence of their own (as are the transit attachments, drawn before them), so the rest of a
  topology does not depend on them; `meanSiteSubscribers = 0` leaves them unknown (0). Hand-built topologies set
  them with `port { subscribers = … }`.

### 9.2 Network state (`NetworkStateGenerator`, `NetworkStateSettings`)

| Area | Now |
|---|---|
| Service classes | `StreamClass` mix (`streamClasses`, default `StreamClass.DEFAULT_MIX`): SD 3.5 / HD 10 / UHD 30 Mbps TV (AF41/AF42, 100–150 ms), contribution feeds 300 Mbps (CS5, 10 ms), market data 5 Mbps (CS4, 1 ms). Tiers are scaled so that the mix averages to `meanStreamBandwidth` |
| DSCP | The class's real marking; all default classes land in the multicast-video queue of the default QoS policy |
| Delay budget | The class's budget ± `maxDelayDeviation` |
| Burst | Video: one I-frame, `bandwidth / frameRate × iFrameFactor`, capped by `maximumStreamBurst` (256 kB); other classes a few packets |
| Popularity | Zipf: random ranks, subscriber target ∝ `1 / rank^popularityExponent` (0.8), times the class's `StreamClass.audience` (SD/HD 1, UHD 0.4, market data 0.3, contribution 0.1), normalised so that targets average `meanSubscribersPerStream`. Niche classes stay at the planner's floor of 2 receivers and one more than the branch target |
| Line-ups | `siteAffinity` (1.0): each component's edge ports are ranked by subscribers (largest first, ties at random), and receivers are picked with weight `1 / rank^siteAffinity`, so receiver sets nest. Popular channels reach nearly every site, niche ones mostly the large sites, which carry most channels. With random ranks, the busiest site of the benchmark topology carried ~60 % of the streams (~9 % with 0 = independent uniform picks) |
| Viewers | Per receiver, Poisson with mean `subscribers × meanViewingShare (1 %) × appeal`, at least 1 (the site joined because someone watches); appeal = Zipf popularity × class audience, averaging 1 over streams. Popular streams get both more sites and more viewers per site. Sites of unknown size get 1 viewer |
| Sources | `sourceSites` (2) headends per component: the routers with edge ports closest to all others; 0 = any edge port |
| Trees | Routed source trees, or with `sharedTreeProbability` (0.3) shared trees through a sampled RP candidate. The tree type is drawn first, and receivers are chosen to meet the replication-point target on that tree: for shared trees counted on the tree the builder makes, source branch included. On generated topologies this barely changes the counts (4.29 vs 4.28 branch points with all shared trees), because paths to the RP split about as often as paths to the source. It matters where they differ, e.g. an RP off the shortest paths next to the source. Exact counting makes generation with all shared trees ~2.5× slower (4.0 s vs 1.6 s for 300 streams on 117 routers). The choice is greedy, so a target can still be missed. Generated states use no bidirectional trees, no MoFRR and no other policy levers: those are the agent's to set |
| Background | Routed traffic matrix (section 5). Per port it is split into `BackgroundClass`es by real marking (`backgroundClasses`, default `BackgroundClass.DEFAULT_MIX`): best effort 72 %, business AF21 18 %, video AF41 6 %, voice EF 2.5 %, network control CS6 1.5 %. Each share varies per port (`backgroundClassDeviation`, 25 %). Each class lands in the queue its DSCP maps to on that port, the default queue if none. A shaped queue (e.g. network control, 5 % of the port) keeps at most `shapedQueueBackgroundShare` (half) of its shaped rate; the excess goes to the default queue, as a remarking policer would send it |

## 10. Leftovers

Everything known to be open, by area. IDs are referenced by the roadmap.

Nothing known is open. Possible next steps, none planned:

- Tuning the reward weights (and δ per topology) against training runs; section 8 gives starting values only.
- A cheaper lookahead for MoFRR and SPT thresholds (they rebuild every stream on the router), if masking the whole
  space with lookahead every step turns out to matter.


## 11. Roadmap

No open items: the environment layer (previous item 1, E1 and E2) is done; training can start on it.

### 11.1 Completed (previous roadmap)

| Item | Where |
|---|---|
| Replication semantics decided: native trees | 3.1 |
| Link metrics, routing service (SPF, ECMP, RPF, link failures) | 4 |
| Tree builder; source / receivers / RP on the stream; action API | 3.2 |
| Generator: routed source trees, sampled and role-biased metrics, sampled-RP shared trees | 3.2, 9.1 |
| Work-conserving service rate, quantified loss, structured findings, `ReceiverQuality` | 6 |
| Traffic-matrix background, routed and re-routed after failures; ECMP splitting; weighted gravity; fabric engines | 5 |
| Indices, evaluation context, incremental update; benchmark | 7 |
| Evaluation speed II: convergence rule, warm and tolerant background re-routing, stored derived values, exact mode (P1–P5; dirty tracking measured and dropped) | 7 |
| Evaluation speed III: parallel analyses by default, per-port evaluation context, prepared background matrix, benchmark without coverage probes (P6 analysed: no acceleration worth doing; P8 in part) | 7 |
| Evaluation speed IV: array-based deliveries by entry and slot, per-stream walk plans, per-port static values, deferred reports, array fair sharing with incremental re-summing (P7, P9) | 7 |
| Evaluation speed V: numbered interfaces and routers, array memos, demands in one pass (`MulticastLoads`), precomputed service rates (P10) | 7 |
| Per-queue arithmetic: lazy finding messages, allocation-free queue aggregates, queue per slot; identity queue checks, installed flags per stream | 7 |
| Generator realism: bitrate tiers, DSCP, budgets, frame bursts, Zipf popularity, source sites, geography | 9 |
| Multicast state limits and RP eligibility | 3.2 |
| (S,G) / (*,G) state accounting, PIM-exact for shared trees (C1, C5) | 3.2 |
| Background per queue by traffic class, within shapers (B1) | 9.2 |
| Audience per class, channel line-ups, shared-tree-aware receiver choice (G2, G3) | 9.2 |
| Subscriber sites and viewer weights in the results (G1, E3) | 6, 9 |
| Realism details: transit providers, neighbor addresses, CPU-path jitter, sites (B2, R1, V1, G4) | 4, 5, 6, 9.1 |
| Control levers: static RPF routes, SPT switchover thresholds (C2, C3) | 3.2 |
| Bidirectional trees (Bidir-PIM), MoFRR standby paths, single-failure protection analysis (C4) | 3.2, 3.3 |
| Switchover window: the state after a failure before re-convergence, MoFRR routers on their standby (C6) | 3.3 |
| Control levers: static RPF routes, SPT switchover thresholds (C2, C3) | 3.2 |
| Bidirectional trees (Bidir-PIM), MoFRR standby paths, single-failure protection analysis (C4) | 3.2 |
| Switchover window: the state after a failure before re-convergence, MoFRR routers on their standby (C6) | 3.2 |
| RPF validation, router failures with RP failover | 3.2, 4 |
| Clean-ups (section 12) | 12 |
| Environment layer: observations, actions and masks, reward, reconfiguration cost, no step / episode API (E1, E2) | 8 |

## 12. Removed or simplified (not needed for the RL use case)

Yardstick: does the piece change a quantity the agent is rewarded on (loss, delay against a budget, jitter,
utilization headroom, replication load) in topologies the generators produce? Typical magnitudes: link delay
5–40 µs, router transit ~1–3 µs, queueing tens to hundreds of µs, budgets 1–150 ms.

| Piece | What changed | Why |
|---|---|---|
| `Main.kt`; `Coax`, `Dsl`, `HollowCoreFibre`, `Satellite` media | Deleted | Unused / never generated |
| `Slot.lineCardBandwidth`, `MulticastReplication.hardwareAccelerated` | Deleted | Checks never fired; software replication is now modelled properly (6) |
| `NetworkInterface.l2Overhead` and VLAN / QinQ / VXLAN profiles | Every frame is `packet + Defaults.L2_OVERHEAD` (18 B) | Changed serialization by nanoseconds |
| Cut-through switching | Generator always uses store-and-forward; the model keeps the mode | At most ~1.2 µs per hop |
| `SchedulerAlgorithm.WRR` | Packet-based WRR, distinct from DWRR | WRR was computed like DWRR, hiding the small-packet penalty |
| Buffers | Two types: `SharedBuffer` and `VoqBuffer` | Only the multicast depth ceiling reaches the evaluation |
| Internal generator constants | Public `GalaxySettings` and `NetworkStateSettings` | Experiments vary distributions without code changes |
| `Router.packetRateOversubscription`; propagation / equipment delay split; regenerators | Deleted | No caller; only `Link.delay` is used |
| Validation on every state build | `networkState(topology, validate = false)` | Full reference check per state, wasted in a loop |

Kept although complex, because they decide where replication is cheap or lossy: the fabric model (speedup,
multicast priority, replication architecture), replication and forwarding limits, QoS with shapers, the
token-bucket `TrafficProfile` with burst growth, MTU checks, link bundles, and routing.
