---
name: calibrate-reward-weights
description: Derive the training component's reward weights from sampled networks with `training calibrate`. Use after changing the scenarios' traffic, the reward shares or the simulator's reward, or when asked where the weights come from.
---

1. Start the simulator with a heap of about 32 GB (skill `run-simulator-container`).
2. From `training/`, run `uv run training calibrate`. It takes a few minutes. Progress goes to stderr, the result to stdout.
3. Compare the weights with the current ones in `src/mnetcast_training/defaults.toml`. With the same settings and simulator they
   are equal; with other networks, differences up to a factor of about 2 are sampling noise.
4. If the weights should change, copy the `[reward]` section to `src/mnetcast_training/defaults.toml`, and update the table in
   `training/README.md`. The command itself changes no file.

- To change priorities, change `[calibration.shares]`. Without measuring again, a weight can be scaled by the same factor as its
  share; when that is loss, scale delay too.
- Try a change quickly with fewer networks: `MNETCAST_TRAINING_CALIBRATION__NETWORKS_PER_GROUP=3`.
- The delay weight is the loss weight times the ratio of their shares, on purpose: its own calibrated
  weight would reward some actions that lose traffic in order to cut delay.
