# mnetcast-jungle

Components for simulating and experimenting with multicast delivery networks. `README.md` describes them in
full.

| Component | Path | What it is |
|---|---|---|
| Simulator | `simulator/` | Deterministic, steady-state multicast network simulator in Kotlin, an RL environment; see `simulator/AGENTS.md` |

The OpenCode harness lives in `.opencode/`: `opencode.json` (config), `instructions/` (rules loaded into every
session) and `skills/` (how to build, test, benchmark, format, measure coverage and build the Docker image).
