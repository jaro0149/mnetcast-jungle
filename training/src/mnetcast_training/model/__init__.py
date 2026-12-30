# Copyright (c) 2026 Jaroslav Tóth
"""The neural network that scores actions; import from here, not from the modules inside.

`ActionValueNetwork` reads a graph and the actions to score, both from ``mnetcast_training.graph``. One network serves
topologies of every size.
"""

from mnetcast_training.model.network import ActionValueNetwork

__all__ = ["ActionValueNetwork"]
