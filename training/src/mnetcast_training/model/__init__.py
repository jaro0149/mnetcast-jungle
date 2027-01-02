# Copyright (c) 2026 Jaroslav Tóth
"""The neural network that scores actions; import from here, not from the modules inside.

`ActionValueNetwork` reads a graph and the actions to score, both from ``mnetcast_training.graph``. One network serves
topologies of every size. `save_model` and `load_model` keep a trained one in a file; `check_features` tells whether
stored weights still fit the columns of the graphs, and `architecture_of` completes the settings of older ones.
"""

from mnetcast_training.model.network import ActionValueNetwork
from mnetcast_training.model.storage import (
    ModelFileError,
    architecture_of,
    check_features,
    feature_names,
    load_model,
    save_model,
)

__all__ = [
    "ActionValueNetwork",
    "ModelFileError",
    "architecture_of",
    "check_features",
    "feature_names",
    "load_model",
    "save_model",
]
