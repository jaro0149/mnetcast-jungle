# Copyright (c) 2026 Jaroslav Tóth
"""The numbered actions of a network, by what they touch in its graph."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Self

import numpy as np
import torch

from mnetcast_training.graph.schema import ACTION_TYPES

if TYPE_CHECKING:
    from torch import Tensor

    from mnetcast_training.store import StaticNetwork

# The simulator scales the bandwidths in its observations in the same way: 1 is 1 Tbit/s.
_LOG_TERABIT = 12


@dataclass(frozen=True, eq=False)
class ActionTable:
    """One row per action, in the order of the simulator's action indices.

    Streams and routers are rows of the graph's nodes; -1 means that the action has none.

    Attributes:
        type: the position in `ACTION_TYPES`, which means the same in every network.
        stream: the stream whose tree changes.
        router: the router that is configured.
        rendezvous_point: the router that becomes the stream's rendezvous point.
        upstream: the router that an RPF override leads to.
        neighbor: the next router on the way there.
        argument: the values of `ARGUMENT_FEATURES`: ``on`` is 1 if the action turns something on or sets an SPT
            threshold, and 0 if it turns it off, never switches to the SPT, or has no such argument. ``threshold`` is
            the threshold on a logarithmic scale; 0 means that every stream switches.

    """

    type: Tensor
    stream: Tensor
    router: Tensor
    rendezvous_point: Tensor
    upstream: Tensor
    neighbor: Tensor
    argument: Tensor

    @classmethod
    def of(cls, network: StaticNetwork) -> Self:
        """Convert the actions of a network.

        Returns:
            The table of all actions, allowed or not.

        Raises:
            ValueError: if a type of action is unknown here.

        """
        names = [str(name) for name in network.action_type_names]
        unknown = sorted(set(names) - set(ACTION_TYPES))
        if unknown:
            message = f"Unknown types of actions: {', '.join(unknown)}"
            raise ValueError(message)
        numbers = np.array([ACTION_TYPES.index(name) for name in names], np.int64)
        threshold = network.action_threshold_bps
        # Only a SetSptThreshold has a threshold of 0 or more, and only the other types have an enabled of 1.
        on = (network.action_enabled == 1) | (threshold >= 0)
        scaled = np.log10(np.maximum(threshold, 1)) / _LOG_TERABIT
        return cls(
            type=torch.as_tensor(numbers[network.action_type]),
            stream=torch.as_tensor(network.action_stream, dtype=torch.int64),
            router=torch.as_tensor(network.action_router, dtype=torch.int64),
            rendezvous_point=torch.as_tensor(network.action_rendezvous_point, dtype=torch.int64),
            upstream=torch.as_tensor(network.action_upstream, dtype=torch.int64),
            neighbor=torch.as_tensor(network.action_neighbor, dtype=torch.int64),
            argument=torch.as_tensor(np.stack([on, scaled], axis=1), dtype=torch.float32),
        )

    def __len__(self) -> int:
        """Count the actions.

        Returns:
            The number of rows.

        """
        return len(self.type)

    def select(self, actions: Tensor) -> Self:
        """Take some actions, such as the allowed ones, which are few of all.

        Args:
            actions: the indices of the actions, or a mask with one value per action.

        Returns:
            A table with a row for each of them, in the given order; its row numbers are no longer action indices.

        """
        return type(self)(**{field.name: getattr(self, field.name)[actions] for field in fields(self)})
