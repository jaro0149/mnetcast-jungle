# Copyright (c) 2026 Jaroslav Tóth
"""Tests of reward calculations."""

from __future__ import annotations

import numpy as np
import pytest

from mnetcast_training.rl.reward import improvements, most_to_gain
from mnetcast_training.settings import load_settings
from mnetcast_training.store import Table


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.longdouble])
def test_improvements_return_float64(*, dtype: type[np.float32 | np.float64 | np.longdouble]) -> None:
    """Keep the result type stable while calculating the stored rewards."""
    penalties = Table(
        ("loss", "reconfiguration"),
        np.array([[1, 2], [4, 3], [2, 1]], dtype=dtype),
    )
    weights = load_settings().reward.model_copy(update={"loss": 1.0, "reconfiguration": 1.0})

    result = improvements(penalties, weights)

    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, [-6.0, 1.0])


def test_the_penalties_left_are_the_most_to_gain() -> None:
    """Leave out the cost of the action that led to a state, because it is paid already."""
    penalties = Table(("loss", "jitter", "reconfiguration"), np.array([[1, 2, 0], [4, 0, 3], [0, 0, 1]]))
    weights = load_settings().reward.model_copy(update={"loss": 2.0, "jitter": 3.0, "reconfiguration": 5.0})

    np.testing.assert_array_equal(most_to_gain(penalties, weights), [8.0, 8.0, 0.0])


def test_improvements_of_one_state_return_empty_float64() -> None:
    """An episode without actions still has the declared result type."""
    penalties = Table(("loss", "reconfiguration"), np.array([[1, 2]], dtype=np.longdouble))

    result = improvements(penalties, load_settings().reward)

    assert result.dtype == np.float64
    assert result.size == 0
