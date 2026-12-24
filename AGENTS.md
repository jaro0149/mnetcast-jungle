# mnetcast-jungle

Components for simulating and experimenting with multicast delivery networks. `README.md` describes them in
full.

| Component | Path | What it is |
|---|---|---|
| Simulator | `simulator/` | Deterministic, steady-state multicast network simulator in Kotlin, an RL environment; see `simulator/AGENTS.md` |
| Training | `training/` | Python training component managed with uv; see `training/AGENTS.md` |

The OpenCode harness lives in `.opencode/`: `opencode.json` (config), `instructions/` (rules loaded into every
session) and `skills/` (component workflows for building, testing, benchmarking, formatting, measuring coverage and
building the Docker image).
