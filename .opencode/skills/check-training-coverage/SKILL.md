---
name: check-training-coverage
description: Measure test coverage for the Python training package with pytest-cov.
---

Run from `training/`:

- Terminal report with missing lines: `uv run --group dev pytest --cov=mnetcast_training --cov-report=term-missing`
- Terminal and HTML reports: `uv run --group dev pytest --cov=mnetcast_training --cov-report=term-missing --cov-report=html`

The optional `dev` group includes pytest-cov. The HTML report is written to `training/htmlcov/index.html`; coverage
output and reports are ignored by Git, and no training-specific coverage threshold is imposed.