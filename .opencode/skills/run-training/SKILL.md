---
name: run-training
description: Set up the Python training component and run its console command with the locked uv environment.
---

Run from `training/`:

- Check that the lockfile matches the project: `uv lock --check`
- Sync only runtime dependencies from the committed lockfile: `uv sync --locked`
- Include optional development tools when needed: `uv sync --locked --group dev`
- Run the console command: `uv run training`

The `dev` group is not installed by default. Plain sync/run commands can remove it from an existing environment; use
`uv run --group dev ...` for each test or quality-check command that needs those tools.

The current command only prints a placeholder; no training algorithm or simulator client is implemented yet.