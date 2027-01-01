---
name: plot-training-metrics
description: Read and draw the metrics of a training run with `training-plot`, also while the run works. Use when asked how a run does, whether the network learns, or for plots of a run.
---

Run from `training/`; no simulator is needed, and a working run is not disturbed:

- The run started last: `uv run training-plot`
- Another one: `uv run training-plot <run>` (the names are the directories in `training/runs/`)

It prints the path of the image, `runs/<run>/plots/metrics.png`. Look at the image before you describe the run. "Metrics and plots" in
`training/README.md` says what each panel means.

- **Judge by the improvement**, per network size, and only where exploration is low. The loss and the mean score are about the network's own
  estimates, and do not prove that it learns.
- **The mean score grows but the improvement does not:** the network overrates its actions.
- **Short runs are noisy.** Each network is played several times, so a few episodes can come from a single one.
- **For exact numbers**, read `metrics.jsonl`, one JSON object per episode, for example the mean improvement of the last 200 episodes:
  `tail -n 200 runs/<run>/metrics.jsonl | jq -s 'map(.improvement) | add / length'`
- **Smoother or finer lines:** `MNETCAST_TRAINING_PLOT__POINTS=20 uv run training-plot`.
- "No metrics yet" means that no episode has ended, or that the run is older than the metrics file.
