# Copyright (c) 2026 Jaroslav Tóth
"""Training runs that can be suspended and resumed; import from here, not from the modules inside.

- `start_run` begins a run and `resume_run` continues one; both train until the run is finished or suspended.
- `EpisodeReport` is what they tell about each episode, and `RunOutcome` how they ended.
"""

from mnetcast_training.run.commands import RunOutcome, resume_run, start_run
from mnetcast_training.run.directory import RunError
from mnetcast_training.run.trainer import EpisodeReport

__all__ = ["EpisodeReport", "RunError", "RunOutcome", "resume_run", "start_run"]
