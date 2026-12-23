# REST API for the MulticastEnvironment — plan and reference

Expose the whole [MulticastEnvironment](../simulator/src/main/kotlin/env/MulticastEnvironment.kt) workflow over REST:
generate a topology, generate a network state on it, create the environment (optionally with failure scenarios and
reward calibration), then run the RL loop — observe, mask, apply — over HTTP.

## Constraints

- **No new dependencies.** JSON via the already-present `kotlinx-serialization-json` (the settings models use it);
  HTTP via the JDK's built-in `com.sun.net.httpserver.HttpServer`.
- **`application/json` bodies** for every request and response.
- **Determinism.** Generators take their seeds from the request; the API adds no unseeded randomness to results
  (session ids are ephemeral handles, not results).
- The environment holds no state between calls, so the **server** holds it: one *session* per RL use case, carrying
  the topology, the environment components and the current state. States are immutable, so a session can branch.

## Design

### Session model

`POST /api/v1/sessions` generates a topology (`GalaxyTopologyGenerator`), a state on it
(`NetworkStateGenerator`), wires the environment components from `ApplicationSettings` (loaded from `MNETCAST_*`
variables at startup) and the request's failure scenarios, optionally calibrates, and returns the session id in the
`Session-Id` response header.

A session keeps:

- the `Topology` and the initial `NetworkState`,
- the `MulticastControlPlane`, `ActionSpace`, `ActionMasker`, `ObservationEncoder` built from the settings,
- the current `MulticastEnvironment` and its `StateMetrics` cache (observe/mask/reward of one state evaluate once),
- a version counter, bumped on every committed step.

`step` with `commit: false` evaluates a what-if without advancing the session — the REST counterpart of the
library's branching (apply several actions to the same state and compare rewards). All session methods are
synchronized, so concurrent clients see a consistent sequence of states.

### Endpoints

Base path `/api/v1`. All bodies are `application/json`; errors are `{"status": int, "message": string}`.

The session id travels in the `Session-Id` header, never in the URL. Every `/session` endpoint requires it in the
request (`400` when missing, `404` for an unknown session), and every response about one session carries it, errors
included. Only `GET /sessions`, which covers many sessions, has ids in the body.

| Method and path | What it does |
|---|---|
| `GET /health` | Liveness. |
| `GET /settings` | The server's `ApplicationSettings` (as loaded from `MNETCAST_*` variables). |
| `POST /sessions` | Generate topology + state, create the session. Body: `CreateSessionRequest`. Returns `SessionInfo`, and the id in the `Session-Id` header. |
| `GET /sessions` | List the live sessions (`SessionEntry` each: the id and its `SessionInfo`; no evaluation). |
| `GET /session` | `SessionInfo`. |
| `DELETE /session` | Drop the session. `204`. |
| `GET /session/topology` | `TopologyInfo`: routers (interfaces, speeds, subscribers, RP candidates) and links. |
| `GET /session/state` | `StateInfo`: version, stream count, viewers, `NetworkSummary`, multicast policy. Evaluates the state once. |
| `GET /session/streams` | `StreamInfo` per stream: ids, addresses, bandwidth, viewers, RP, tree size. |
| `GET /session/streams/{streamId}` | `StreamDetailInfo`: intent, forwarding entries, control state, per-receiver quality, findings (`?findings=true` for the full list). |
| `GET /session/actions` | `ActionsInfo`: the numbered action space. |
| `POST /session/observe` | `ObservationInfo`: the feature tables and graph indices. Empty body. |
| `POST /session/mask` | `MaskInfo`: the action mask. `?reasons=true` adds why each masked action is masked. |
| `POST /session/step` | Apply an action. Body: `{"actionIndex": i}` or `{"action": {...}}`, `commit` (default true). Returns `TransitionInfo`. |
| `POST /session/reward` | `RewardInfo`: the reward breakdown of the current state. |
| `POST /session/calibrate` | Calibrate the reward weights from random walks (from the session's initial state); adopts the calibrated reward. Body: optional overrides. |

### JSON formats

- Bandwidths: numbers in bit/s, or strings with SI units (`"20Mbps"`, `"1.5gbps"`) on input; always numbers on output.
- Data sizes: numbers in bytes on output; durations: strings (`"100ms"`, `"2s"`, as in `MNETCAST_*` variables) on
  output. Delays inside quality reports are nanosecond numbers (`null` when infinite, e.g. an unreached receiver).
- Actions: `{"type": "...", ...arguments}` — see `ActionCodec`; the same shape echoes back in responses.

### RL workflow over REST

```
POST /sessions                 → Session-Id header, {topology, ...}
POST /session/observe          → observation (feature tables, graph)
POST /session/mask             → mask (+ reasons)
POST /session/step             → {actionIndex: policy.choose(...)} → reward, reconfiguration, metrics
... repeat ...
POST /session/calibrate        → calibrated weights, adopted by the session
GET  /session/state            → inspect; DELETE /session when done
```

Observe, mask and step on a session evaluate the same state object once (the environment's metrics cache).

## Files

| File | What it is |
|---|---|
| `simulator/src/main/kotlin/api/ApiFormats.kt` | The `Json` instance, bandwidth/data-size/duration codecs. |
| `simulator/src/main/kotlin/api/ActionCodec.kt` | `EnvironmentAction` ⇄ JSON. |
| `simulator/src/main/kotlin/api/ApiDto.kt` | Request and response DTOs. |
| `simulator/src/main/kotlin/api/ApiMappings.kt` | The simulator's objects to those DTOs. |
| `simulator/src/main/kotlin/api/SimulationSession.kt` | Sessions: components, current state, step/calibrate, the store. |
| `simulator/src/main/kotlin/api/ApiServer.kt` | HTTP routing, handlers, `main`. |
| `simulator/src/test/kotlin/api/` | Codec, session and end-to-end HTTP tests. |

## Checklist

- [x] Plan and API reference written (this document).
- [x] `ApiFormats.kt`: JSON instance and unit codecs.
- [x] `ActionCodec.kt`: actions to and from JSON.
- [x] `ApiDto.kt`: DTOs (plus `ApiMappings.kt`: the simulator objects to DTOs).
- [x] `SimulationSession.kt`: session, store, creation from generator requests.
- [x] `ApiServer.kt`: routing, handlers, `main`; `application` plugin in `build.gradle`.
- [x] Tests: codec, session semantics, end-to-end HTTP workflow and error paths.
- [x] `./gradlew check` green (tests, ktlint, 80 % coverage; the api package is at 91 % lines).
- [x] README: REST API section.
- [x] Smoke test: `./gradlew installDist`, run on a free port, create/step/delete a session over curl.