# Copyright (c) 2026 Jaroslav Tóth
"""Training runs that can be suspended and resumed; import from here, not from the modules inside.

- `start_run` begins a run and `resume_run` continues one; both train until the run is finished or suspended.
- `RunStart` is what they tell at the start, `EpisodeReport` about each episode, and `RunOutcome` at the end.
- `load_metrics` reads what a run has written down about its episodes, also while it works.
"""

from mnetcast_training.run.commands import RunMetrics, RunOutcome, RunStart, load_metrics, resume_run, start_run
from mnetcast_training.run.directory import RunError
from mnetcast_training.run.metrics import EpisodeMetrics
from mnetcast_training.run.speed import Speed
from mnetcast_training.run.trainer import EpisodeReport

__all__ = [
    "EpisodeMetrics",
    "EpisodeReport",
    "RunError",
    "RunMetrics",
    "RunOutcome",
    "RunStart",
    "Speed",
    "load_metrics",
    "resume_run",
    "start_run",
]
