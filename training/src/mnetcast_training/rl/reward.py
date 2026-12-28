# Copyright (c) 2026 Jaroslav Tóth
"""What an action earns."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mnetcast_training.simulator import Reward


def improvement(before: Reward, after: Reward) -> float:
    """Compare the state that an action led to with the one before.

    The simulator's reward rates a state, and also contains what the action leading to it cost. The cost of the earlier
    action is left out here, so that ``NoOp`` always earns 0.

    Returns:
        How much better the network became, less the cost of the action.

    """
    return after.total - (before.total + before.reconfiguration)
