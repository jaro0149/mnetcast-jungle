# Training

Python component for developing reinforcement-learning agents against the multicast network simulator.

## Current status

The package has settings and a client of the simulator's REST API whose sessions clean up after themselves
(`src/mnetcast_training/simulator/`). Its console command still prints a placeholder, and there is no learning algorithm yet.

`README.md` covers setup, the CPU and GPU builds and the settings.

`PLAN.md` holds the plan, the decisions and the status of every task. Read it before working on this component, take the next
open task from it, and update it in the same change.
