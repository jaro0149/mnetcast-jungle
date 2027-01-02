# Copyright (c) 2026 Jaroslav Tóth
"""What the rest of the package uses of the simulator: opening networks, and acting on them.

Use cases depend on these interfaces, not on the classes behind them, so that tests and other simulators can take their
place. Every call can raise a `SimulatorError`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from mnetcast_training.simulator.models import CreateSessionRequest

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from pydantic import JsonValue

    from mnetcast_training.simulator.models import (
        ActionMask,
        ActionSpace,
        CalibrateRequest,
        Calibration,
        Observation,
        Reward,
        SessionInfo,
        State,
        Stream,
        Topology,
        Transition,
    )


@dataclass(frozen=True)
class Receiver:
    """A port where a stream leaves the network, and how many viewers are behind it."""

    router: str
    interface: str
    viewers: int


class NetworkSession(ABC):
    """A network in the simulator, on which an agent acts.

    An episode reads `observe` and `mask`, chooses an action, carries it out with `step`, and starts over with `reset`.
    One thread uses a session at a time. After a `SimulatorError` from `step`, call `reset` before going on.
    """

    @property
    @abstractmethod
    def info(self) -> SessionInfo:
        """The session's size when it was created."""

    @property
    @abstractmethod
    def topology(self) -> Topology:
        """The network, which does not change."""

    @property
    @abstractmethod
    def actions(self) -> ActionSpace:
        """The numbered actions, which do not change; `mask` says which are allowed now."""

    @property
    @abstractmethod
    def streams(self) -> tuple[Stream, ...]:
        """The streams as they were when the session was created, in the order of the observation's rows."""

    @property
    @abstractmethod
    def receivers(self) -> tuple[tuple[Receiver, ...], ...]:
        """The receivers of each stream, in the order of the observation's stream rows."""

    @property
    @abstractmethod
    def version(self) -> int:
        """The number of steps since the session was created or reset."""

    @property
    @abstractmethod
    def calibrated(self) -> bool:
        """Whether the reward weights in use were calibrated, and differ from those in the settings."""

    @abstractmethod
    def settings(self) -> dict[str, JsonValue]:
        """Read the simulator settings the session was built from, with the reward weights it started with.

        Returns:
            The settings as the simulator names them.

        """

    @abstractmethod
    def state(self) -> State:
        """Read the figures of the current state.

        Returns:
            The figures.

        """

    @abstractmethod
    def observe(self) -> Observation:
        """Read what an agent sees of the current state.

        Returns:
            The observation.

        """

    @abstractmethod
    def mask(self) -> ActionMask:
        """Read which actions are allowed in the current state.

        Returns:
            The mask.

        """

    @abstractmethod
    def reward(self) -> Reward:
        """Read the reward of the current state.

        Returns:
            The reward, without a reconfiguration term.

        """

    @abstractmethod
    def try_action(self, action_index: int) -> Transition:
        """Evaluate an action without carrying it out.

        Returns:
            What the action would lead to.

        """

    @abstractmethod
    def step(self, action_index: int) -> Transition:
        """Carry out an action.

        Returns:
            What the action led to.

        Raises:
            SimulatorError: if the session is not where this object left it, for example because an earlier step that
                timed out was carried out after all.

        """

    @abstractmethod
    def reset(self) -> None:
        """Go back to the initial state, for the next episode; a calibrated reward is kept."""

    @abstractmethod
    def calibrate(self, request: CalibrateRequest) -> Calibration:
        """Calibrate the reward weights, and use them from now on.

        Returns:
            The weights.

        """


class SessionProvider(ABC):
    """Opens sessions on networks that the caller describes, for example to use a known scenario again."""

    @abstractmethod
    def open(self, request: CreateSessionRequest) -> AbstractContextManager[NetworkSession]:
        """Create a session for a ``with`` block, and delete it afterwards, also after an error.

        May be called from several threads.

        Returns:
            The context of the session.

        """


class ScenarioSplit(StrEnum):
    """A disjoint set of simulator seeds."""

    TRAINING = "training"
    VALIDATION = "validation"
    TEST = "test"


class CatalogueStatus(StrEnum):
    """Whether a candidate is awaiting measurement or has been measured."""

    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    FAILED = "failed"


class CatalogueEntry(BaseModel):
    """One unique request and its latest measured outcome."""

    model_config = ConfigDict(frozen=True)

    request_id: str
    target_routers: float
    split: ScenarioSplit
    seed: int
    attempt: int
    request: CreateSessionRequest
    status: CatalogueStatus
    actual_routers: int | None = None

    @property
    def accepted(self) -> bool | None:
        """Whether the measured router count is within the configured global range."""
        if self.status == CatalogueStatus.ACCEPTED:
            return True
        if self.status == CatalogueStatus.REJECTED:
            return False
        return None


@dataclass(frozen=True)
class SampledScenario:
    """An accepted catalogue entry and its live simulator session."""

    entry: CatalogueEntry
    session: NetworkSession


class ScenarioProvider(ABC):
    """Opens sessions on networks that it generates from seeds."""

    @abstractmethod
    def open(
        self,
        seed: int,
        split: ScenarioSplit = ScenarioSplit.TRAINING,
        *,
        max_routers: int | None = None,
    ) -> AbstractContextManager[SampledScenario]:
        """Generate a network that was not used before, for a ``with`` block, and delete its session afterwards.

        Args:
            seed: caller-controlled seed used to reproduce the candidate sequence.
            split: the disjoint training, validation or test seed set.
            max_routers: optional curriculum ceiling; smaller scenarios remain eligible.

        Returns:
            The context of a measured, accepted scenario with its live session.

        Raises:
            ScenarioSamplingError: if no newly generated candidate fits after the allowed number of attempts; raised on
                entering the block.

        """

    @abstractmethod
    def open_same(self, seed: int, split: ScenarioSplit) -> AbstractContextManager[SampledScenario]:
        """Open the network that belongs to a seed, whether it was used before or not.

        It is the same every time, as long as the settings of the scenarios are.

        Args:
            seed: says which network.
            split: the disjoint training, validation or test seed set.

        Returns:
            The context of the scenario with its live session.

        Raises:
            ScenarioSamplingError: if no candidate of the seed fits after the allowed number of attempts; raised on
                entering the block.

        """
