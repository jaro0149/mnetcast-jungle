# Copyright (c) 2026 Jaroslav Tóth
"""New networks without a simulator."""

from __future__ import annotations

from contextlib import contextmanager
from threading import Lock
from typing import TYPE_CHECKING, override

from mnetcast_training.simulator import (
    CatalogueEntry,
    CatalogueStatus,
    SampledScenario,
    ScenarioProvider,
    ScenarioSplit,
)
from tests.unit.fake_session import WEIGHTS, request_with

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from contextlib import AbstractContextManager

    from tests.unit.fake_session import FakeSession


class FakeScenarios(ScenarioProvider):
    """Opens fake sessions, and counts them."""

    def __init__(self, session_for: Callable[[int], FakeSession]) -> None:
        """Use a function that makes the session for a seed."""
        self.opened: list[int] = []
        self.open_now = 0
        self._session_for = session_for
        self._lock = Lock()

    @override
    @contextmanager
    def open(
        self, seed: int, split: ScenarioSplit = ScenarioSplit.TRAINING, *, max_routers: int | None = None
    ) -> Generator[SampledScenario]:
        with self._lock:
            self.opened.append(seed)
            self.open_now += 1
        try:
            yield SampledScenario(entry_for(seed, split), self._session_for(seed).network_session)
        finally:
            with self._lock:
                self.open_now -= 1

    @override
    def open_same(self, seed: int, split: ScenarioSplit) -> AbstractContextManager[SampledScenario]:
        return self.open(seed, split)


def entry_for(seed: int, split: ScenarioSplit = ScenarioSplit.TRAINING) -> CatalogueEntry:
    """Describe a sampled network.

    Returns:
        Its catalogue entry.

    """
    return CatalogueEntry(
        request_id=str(seed),
        target_routers=3,
        split=split,
        seed=seed,
        attempt=0,
        request=request_with(WEIGHTS, seed=seed),
        status=CatalogueStatus.ACCEPTED,
        actual_routers=3,
    )
