# mnetcast-jungle

A collection of components for simulating and experimenting with multicast delivery networks. Each component has its own
README with everything about using, configuring and developing it.

| Component | What it is | Documentation |
|---|---|---|
| Simulator | A deterministic, steady-state simulator of a multicast delivery network, written in Kotlin | [simulator/README.md](simulator/README.md) |
| Training | A Python component for developing RL agents, managed with uv | [training/README.md](training/README.md) |

The simulator is an environment for reinforcement learning: an agent changes how multicast streams are replicated in the
network and is rewarded by the stream quality at the receivers. The training component is meant to train such agents
against the simulator's REST API.

## License

MIT + NO CLAUDE License (MITNC-1.0) — see [LICENSE](LICENSE).
