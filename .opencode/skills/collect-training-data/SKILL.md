---
name: collect-training-data
description: Fill the training component's data store with episodes of the baseline policies using `training collect`. Use when training or a test of the learner needs stored episodes, or to see how doing nothing, random actions and greedy search compare.
---

1. Start the simulator with a large heap (skill `run-simulator-container`).
2. From `training/`, run `uv run training collect`. Progress goes to stderr, the comparison of the policies to stdout.
3. Look at the comparison: `noop` earns 0, and `greedy` is never negative. Anything else is a bug.

- Every run adds other networks to `training/data/`; none is collected twice. Complete episodes are kept if the run is stopped.
- Amount: `MNETCAST_TRAINING_COLLECTION__NETWORKS` and `MNETCAST_TRAINING_COLLECTION__STEPS_PER_EPISODE`. For a quick try, use 4 networks and
  `MNETCAST_TRAINING_SCENARIOS__MAX_ROUTERS=60`.
- For a trial, set `MNETCAST_TRAINING_PATHS__DATA` to a temporary directory, so that it does not mix with the real data.
- Do not delete `training/data/` without asking. The default run takes about 2 minutes and 14 MB, but the data can come from many runs.
- After changing `MNETCAST_*` variables of the simulator itself, use another data directory.
- Size on disk: `du -sh training/data/episodes`.
