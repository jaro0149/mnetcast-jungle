# Copyright (c) 2026 Jaroslav Tóth
"""Tests of the policies that learn nothing."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, override

import pytest

from mnetcast_training.rl import Policy, baseline_policies, improvement
from mnetcast_training.simulator import ActionMask
from tests.unit.fake_session import ACTIONS, FakeSession

if TYPE_CHECKING:
    from mnetcast_training.simulator import Reward, Transition

COST = 0.5


class _Session(FakeSession):
    """Allows some actions, and knows what each would earn before its cost."""

    def __init__(self, gains: dict[int, float]) -> None:
        super().__init__()
        self.gains = gains
        self.tried: list[int] = []

    @override
    def mask(self) -> ActionMask:
        return ActionMask(size=len(ACTIONS), mask=tuple(row == 0 or row in self.gains for row in range(len(ACTIONS))))

    def try_action(self, action_index: int) -> Transition:
        """Rate an action.

        Returns:
            The transition, of which only the reward matters.

        """
        self.tried.append(action_index)
        before = self.reward()
        reward = before.model_copy(
            update={"reconfiguration": COST, "total": before.total + self.gains[action_index] - COST}
        )
        return FakeSession().step(action_index).model_copy(update={"reward": reward})


def _choose(policy: Policy, session: _Session) -> int:
    return policy.choose(session.network_session, session.observe(), session.mask())


def _policy(name: str, *, seed: int = 1, tries: int = 16) -> Policy:
    return next(policy for policy in baseline_policies(seed, greedy_tries=tries) if policy.name == name)


def test_noop_changes_nothing() -> None:
    """Choose the action without an effect, whatever else is allowed."""
    assert _choose(_policy("noop"), _Session({2: 9.0})) == 0


def test_random_draws_the_type_first() -> None:
    """Choose every type equally often, never a forbidden action, and repeat with the seed."""
    session = _Session({1: 0, 5: 0, 6: 0})
    draws = 3000
    policy, same = _policy("random"), _policy("random")
    chosen = [_choose(policy, session) for _ in range(draws)]

    assert chosen[:50] == [_choose(same, session) for _ in range(50)]
    counts = Counter(ACTIONS[action].type for action in chosen)
    assert set(chosen) == {0, 1, 5, 6}
    for action_type in ("NoOp", "UseSourceTree", "SetSptThreshold"):
        assert counts[action_type] / draws == pytest.approx(1 / 3, abs=0.05)


def test_greedy_takes_the_best_action_without_carrying_any_out() -> None:
    """Try every allowed action once if there are fewer than the tries."""
    best = 2
    session = _Session({1: 1.0, best: 3.0, 5: -2.0, 6: 2.0})

    assert _choose(_policy("greedy"), session) == best
    assert sorted(session.tried) == [1, 2, 5, 6]
    assert session.version == 0


def test_greedy_keeps_to_its_tries() -> None:
    """Try different actions, no more than allowed."""
    tries = 3
    session = _Session(dict.fromkeys(range(1, 8), 1.0))
    _choose(_policy("greedy", tries=tries), session)

    assert len(session.tried) == len(set(session.tried)) == tries


@pytest.mark.parametrize("gains", [{1: COST, 2: 0.1}, {}])
def test_greedy_does_nothing_unless_it_pays(gains: dict[int, float]) -> None:
    """Prefer no action to one that only earns its cost, also when nothing else is allowed."""
    assert _choose(_policy("greedy"), _Session(gains)) == 0


def test_improvement_leaves_out_the_cost_of_the_earlier_action() -> None:
    """Earn nothing by doing nothing, also right after an action that cost something."""
    calm: Reward = FakeSession().reward().model_copy(update={"reconfiguration": 0.0, "total": -10.0})
    changed = calm.model_copy(update={"reconfiguration": 2.0, "total": -9.0})
    unchanged = calm.model_copy(update={"total": -7.0})

    assert improvement(calm, changed) == pytest.approx(1.0)
    assert improvement(changed, unchanged) == pytest.approx(0.0)
