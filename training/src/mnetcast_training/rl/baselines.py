# Copyright (c) 2026 Jaroslav Tóth
"""Policies that learn nothing: they fill the data store, and show what a trained model has to beat."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import numpy as np

from mnetcast_training.rl.api import Policy
from mnetcast_training.rl.reward import improvement

if TYPE_CHECKING:
    from mnetcast_training.simulator import ActionMask, NetworkSession, Observation

_NO_OP = "NoOp"


class _NoOpPolicy(Policy):
    """Leaves the network as it is."""

    @property
    @override
    def name(self) -> str:
        return "noop"

    @override
    def choose(self, session: NetworkSession, observation: Observation, mask: ActionMask) -> int:
        return _no_op(session)


class _RandomPolicy(Policy):
    """Draws a type of action first, because most actions are of a single type."""

    def __init__(self, seed: int) -> None:
        """Start the sequence of random numbers."""
        self._random = np.random.default_rng(seed)

    @property
    @override
    def name(self) -> str:
        return "random"

    @override
    def choose(self, session: NetworkSession, observation: Observation, mask: ActionMask) -> int:
        return _draw(_allowed_by_type(session, mask), self._random)


class _GreedyPolicy(Policy):
    """Tries some random actions, and takes the best one if it improves the network."""

    def __init__(self, seed: int, tries: int) -> None:
        """Start the sequence of random numbers."""
        self._random = np.random.default_rng(seed)
        self._tries = tries

    @property
    @override
    def name(self) -> str:
        return "greedy"

    @override
    def choose(self, session: NetworkSession, observation: Observation, mask: ActionMask) -> int:
        candidates = _allowed_by_type(session, mask)
        candidates.pop(_NO_OP, None)
        before = session.reward()
        best, best_gain = _no_op(session), 0.0
        for _ in range(self._tries):
            if not candidates:
                break
            action = _draw(candidates, self._random)
            _remove(candidates, action)
            gain = improvement(before, session.try_action(action).reward)
            if gain > best_gain:
                best, best_gain = action, gain
        return best


def baseline_policies(seed: int, *, greedy_tries: int) -> tuple[Policy, ...]:
    """Create the policies that a model is compared with.

    Args:
        seed: the seed of those that draw random actions.
        greedy_tries: how many different actions the greedy one tries in every state.

    Returns:
        One that does nothing, one that acts at random, and one that takes the best of some random actions.

    """
    return _NoOpPolicy(), _RandomPolicy(seed), _GreedyPolicy(seed, greedy_tries)


def _no_op(session: NetworkSession) -> int:
    return next(action.index for action in session.actions.actions if action.type == _NO_OP)


def _allowed_by_type(session: NetworkSession, mask: ActionMask) -> dict[str, list[int]]:
    allowed: dict[str, list[int]] = {}
    for action, is_allowed in zip(session.actions.actions, mask.mask, strict=True):
        if is_allowed:
            allowed.setdefault(action.type, []).append(action.index)
    return allowed


def _draw(actions: dict[str, list[int]], random: np.random.Generator) -> int:
    of_type = list(actions.values())[random.integers(len(actions))]
    return of_type[random.integers(len(of_type))]


def _remove(actions: dict[str, list[int]], action: int) -> None:
    """Take an action out, and its type with the last action."""
    for action_type, of_type in actions.items():
        if action in of_type:
            of_type.remove(action)
            if not of_type:
                del actions[action_type]
            return
