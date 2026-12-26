# Training

Python component for developing reinforcement-learning agents against the multicast network simulator.

## Current status

The package has settings and a client of the simulator's REST API whose sessions clean up after themselves
(`src/mnetcast_training/simulator/`). `training calibrate` derives the reward weights (`src/mnetcast_training/calibration.py`).
Without arguments, the console command still prints a placeholder, and there is no learning algorithm yet.

`README.md` covers setup, the CPU and GPU builds, the settings and the reward weights.
