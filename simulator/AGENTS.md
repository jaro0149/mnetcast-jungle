# Simulator

A deterministic, steady-state simulator of a multicast delivery network, meant as an environment for
reinforcement learning: an agent moves multicast replication points and is rewarded by the stream quality
measured per receiver. There is no time dimension; every state is a converged network or the state right after a
failure. `README.md` in this directory covers configuration, the environment layer, the reward and
the REST API.

## Layout

A Kotlin/Gradle library (JDK 25 toolchain, provisioned automatically), with this directory as the Gradle root.

| Path | What it is |
|---|---|
| `src/main/kotlin/` | Sources, package `sk.open.mnetcast.jungle.simulator.*` |
| `Dockerfile` | The REST API on a `jlink`-trimmed JVM in a `scratch` image |
| `src/test/kotlin/` | Tests (kotlin-test on JUnit 5), mirroring the main packages, plus `benchmark/` |

## Packages

| Package | Role |
|---|---|
| `model/` | Static model: `Topology`, `Router`, `Link`, hardware, buffers, QoS, replication limits |
| `runtime/` | Immutable `NetworkState` and its evaluation (delay, summary, protection) |
| `routing/` | Unicast `Routing` (SPF, ECMP, RPF, failures), `MulticastTreeBuilder`, `MulticastControlPlane` |
| `env/` | RL layer: `MulticastEnvironment`, `ActionSpace`, `ActionMasker`, observations, reward, calibration |
| `api/` | REST API over the env layer (JDK HTTP server, no new dependencies), implemented by `ApiServer` and its subpackages |
| `api/dto/` | Request and response bodies and their JSON forms (`apiJson`, `ActionCodec`) |
| `api/http/` | One HTTP request: headers, query, bodies, errors |
| `api/session/` | `SimulationSession`, its `SessionSettings` and the `SessionStore` |
| `api/route/` | Paths to handlers, and the mapping of simulator objects to the DTOs |
| `settings/` | `ApplicationSettings` and configuration models, loaded from `MNETCAST_*` environment variables |
| `builder/` | DSLs `topology { … }` and `networkState(topology) { … }` for hand-built networks |
| `generator/` | Seeded generators: `GalaxyTopologyGenerator`, `NetworkStateGenerator` |
| `logging/` | `logSession`, the REST session id that starts every log line; the format and level are in `src/main/resources/tinylog.properties` |
| `units/` | Type-safe bandwidth, data size, length and rate units |
