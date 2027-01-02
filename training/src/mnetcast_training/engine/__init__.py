# Copyright (c) 2026 Jaroslav Tóth
"""What training and other work with the simulator run on; import from here, not from the modules inside.

- `TrainingEngine` opens and closes the resources together.
- `TrainingState` is everything that a run has learned and counted, with the `ValidationProgress` of its evaluations.
"""

from mnetcast_training.engine.engine import TrainingEngine
from mnetcast_training.engine.state import TrainingState, ValidationProgress

__all__ = ["TrainingEngine", "TrainingState", "ValidationProgress"]
