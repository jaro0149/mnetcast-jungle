---
name: run-training-tests
description: Run the Python training component's pytest suite with uv: the unit tests, a focused test, or the component tests against the real simulator in a container.
---

Run from `training/`:

- Unit tests: `uv run --group dev pytest`
- One test module: `uv run --group dev pytest tests/unit/test_entrypoint.py`
- One test: `uv run --group dev pytest tests/unit/test_entrypoint.py::test_a_missing_command_is_an_error_with_help`
- Component tests, against the real simulator: `uv run --group dev pytest -m component`

Unit tests are in `tests/unit/` and need nothing else running. Component tests are in `tests/component/` and are left out
unless `-m component` is given, even when their path is. They need Docker: they build the simulator's image from the
current sources, start it on a free port with Testcontainers and remove it afterwards. Run them after changing the simulator client or the simulator's API. The first run builds the image and takes longer.
`tests/component/test_run.py` runs the real commands with `uv run`, also with Ctrl+C: run it after changing `cli/`, `run/` or `engine/`.

The `dev` group is optional; the explicit `--group dev` includes pytest for each invocation.