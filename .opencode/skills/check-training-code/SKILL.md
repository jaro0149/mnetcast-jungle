---
name: check-training-code
description: Check Python training code with all configured Ruff rules and strict Pyright type checking.
---

Run from `training/`:

- Lint all configured rules, including preview rules: `uv run --group dev ruff check .`
- Type-check source and tests in strict mode: `uv run --group dev pyright`

Fix reported issues rather than disabling rules broadly. Keep any necessary exception scoped to the specific line or
test configuration that requires it.