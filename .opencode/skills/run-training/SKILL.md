---
name: run-training
description: Set up the Python training component and run its console command with the locked uv environment.
---

Run from `training/`:

- Check that the lockfile matches the project: `uv lock --check`
- Sync only runtime dependencies from the committed lockfile: `uv sync --locked`
- Include optional development tools when needed: `uv sync --locked --group dev`
- Run the console command: `uv run training`
- Without a GPU, use the smaller CPU build of PyTorch: `uv sync --locked --extra cpu` and `uv run --extra cpu training`
- Check which build is installed and whether it sees the GPU:
  `uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`

The default build supports CUDA and also runs on a CPU. Pass `--extra cpu` every time: a command without it switches the
environment back to the default build.

The `dev` group is not installed by default. Plain sync/run commands can remove it from an existing environment; use
`uv run --group dev ...` for each test or quality-check command that needs those tools.

Without arguments, the command only prints a placeholder; no training algorithm is implemented yet. `uv run training calibrate`
derives the reward weights, see the skill `calibrate-reward-weights`; `uv run training collect` fills the data store, see the
skill `collect-training-data`.