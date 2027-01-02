---
name: evaluate-training-run
description: Compare the network of a training run with doing nothing, random actions and greedy search on validation networks, using `training evaluate`. Use when asked whether a model is any good, whether a run has learned something, or which of two runs is better.
---

1. Start the simulator (skill `run-simulator-container`).
2. From `training/`, run `uv run training evaluate [RUN]`. Progress goes to stderr, the table to stdout. The run may still be working.
   `--best` takes the best network of the run (`best.pt`) instead of the latest one.
3. Read the table as described under "Evaluation" in `training/README.md`. Quote mean and median: a few networks dominate the mean.

- **Use the scenario settings of the run.** The networks come from the current settings. Look at `scenarios` in `runs/<run>/settings.json` and set what
  differs, for example `MNETCAST_TRAINING_SCENARIOS__MAX_ROUTERS=128`.
- **The model does nothing** unless it expects to gain more than `EVALUATION__MIN_ADVANTAGE`. Each result has it as `min_advantage` (older ones: 0).
- **To compare two runs**, evaluate both with the same settings; they then get the same networks. Compare the results per seed in `evaluations.jsonl`.
- **A run also evaluates itself** every `EVALUATION__EVERY_STEPS` steps; the lines `Evaluation at step` in `train.log` and `evaluations.jsonl` have the results.
- `noop` always earns 0, and `greedy` is never negative. Anything else is a bug.
- A quick look: `MNETCAST_TRAINING_EVALUATION__NETWORKS=20`. Do not draw conclusions from so few.
- Do not choose settings by the test networks; they are for one final check.
