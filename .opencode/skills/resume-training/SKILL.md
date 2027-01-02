---
name: resume-training
description: Start, suspend and resume a training run with `training train` and `training resume`, and find its checkpoints and model. Use when asked to train the network, to stop or continue a run, or when a run ended early.
---

1. Start the simulator with a large heap (skill `run-simulator-container`).
2. From `training/`, start a run with `uv run training train`. It prints the name of the run and a line per episode on stderr; the README explains each value.
3. Suspend it with Ctrl+C or SIGTERM, once. It finishes the current steps, stores the open episodes, deletes its sessions, writes a
   checkpoint and prints the command that resumes it.
4. Resume with `uv run training resume` (the run started last) or `uv run training resume <run>`.

- **A second Ctrl+C** later than `MNETCAST_TRAINING_RUN__REPEATED_SIGNAL_SECONDS` stops at once. The run then goes on from its last
  periodic checkpoint, and the next command deletes the sessions that were left. So do not send the signal again out of impatience.
- **Settings.** A resumed run keeps the settings it was started with, also the address of the simulator and the device; the command names
  those that have another value now. To change one, start a new run.
- **A failed simulator** suspends the run in the same way. Find the cause (`docker logs mnetcast-simulator`), then resume.
- **Files** are in `training/runs/<run>/`: `settings.json` to read, `checkpoints/` to resume from, `model.pt` with only the network,
  `best.pt` with the one that had the best evaluation, `evaluations.jsonl` with the results,
  `train.log` with everything the command showed, `metrics.jsonl` with the numbers of every episode (skill `plot-training-metrics`).
  Read the log instead of starting a second command to see how a run does. Do not delete a run without asking.
- A checkpoint lists the episodes to learn from, but does not contain them, so a run needs its data directory.
- For a trial, use other directories (`MNETCAST_TRAINING_PATHS__DATA`, `MNETCAST_TRAINING_PATHS__RUNS`), few steps
  (`MNETCAST_TRAINING_RUN__STEPS`) and small networks (`MNETCAST_TRAINING_SCENARIOS__MAX_ROUTERS=60`). Updates begin only after
  `MNETCAST_TRAINING_RUN__WARMUP_STEPS`.
- Check that nothing was left behind: `curl -s localhost:8080/api/v1/sessions`.
