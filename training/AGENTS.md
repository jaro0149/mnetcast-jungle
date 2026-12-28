# Training

Python component for developing reinforcement-learning agents against the multicast network simulator.

## Current status

The package has settings and a client of the simulator's REST API whose sessions clean up after themselves
(`src/mnetcast_training/simulator/`). `training calibrate` derives the reward weights (`src/mnetcast_training/calibration.py`).
`src/mnetcast_training/store/` keeps scenarios and episodes on disk; `training collect` fills it with episodes of the baseline
policies (`src/mnetcast_training/collection.py`, `src/mnetcast_training/rl/`).
`src/mnetcast_training/graph/` turns live and stored states into graphs for a neural network, which does not exist yet.
Without arguments, the console command still prints a placeholder, and there is no learning algorithm yet.

The packages `simulator`, `store` and `rl` describe what other code may use in their `api.py` and export it from their root.
`graph` has no interfaces, only classes to import from its root. `typings/` has type stubs for libraries without type information.

`README.md` covers setup, the CPU and GPU builds, the settings, the data store, graphs, collecting episodes and the reward weights.
