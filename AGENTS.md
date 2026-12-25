# mnetcast-jungle

Components for simulating and experimenting with multicast delivery networks. `README.md` is only an overview; each
component is described in full in its own `README.md`. Put component details there, not in the root file.

| Component | Path | What it is |
|---|---|---|
| Simulator | `simulator/` | Deterministic, steady-state multicast network simulator in Kotlin, an RL environment; see `simulator/AGENTS.md` and `simulator/README.md` |
| Training | `training/` | Python training component managed with uv; see `training/AGENTS.md` and `training/README.md` |

The OpenCode harness lives in `.opencode/`: `opencode.json` (config), `instructions/` (rules loaded into every
session) and `skills/` (component workflows for building, testing, benchmarking, formatting, measuring coverage and
building and running the Docker image).
