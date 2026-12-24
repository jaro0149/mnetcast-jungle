---
name: run-training-tests
description: Run the Python training component's pytest suite with uv, either in full or for a focused test.
---

Run from `training/`:

- All tests: `uv run --group dev pytest`
- One test module: `uv run --group dev pytest tests/test_entrypoint.py`
- One test: `uv run --group dev pytest tests/test_entrypoint.py::test_prints_placeholder_message`

The `dev` group is optional; the explicit `--group dev` includes pytest for each invocation.