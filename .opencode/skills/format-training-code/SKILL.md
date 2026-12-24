---
name: format-training-code
description: Format the Python training component with Ruff's formatter and verify formatting without changing files.
---

Run from `training/`:

- Format: `uv run --group dev ruff format .`
- Check only: `uv run --group dev ruff format --check .`

The Ruff configuration is in `pyproject.toml`; its lint rules are handled separately by the training code-check skill.