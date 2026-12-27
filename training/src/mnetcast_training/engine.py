# Copyright (c) 2026 Jaroslav Tóth
"""Resources used together for training and evaluation."""

from __future__ import annotations

from contextlib import ExitStack, suppress
from typing import TYPE_CHECKING, Self

from mnetcast_training.simulator.client import SimulatorClient
from mnetcast_training.simulator.scenarios import CATALOGUE_FILENAME, ScenarioCatalogue, ScenarioSampler
from mnetcast_training.simulator.session import SimulatorSessions

if TYPE_CHECKING:
    from types import TracebackType

    from mnetcast_training.settings import Settings
    from mnetcast_training.simulator import ScenarioProvider, SessionProvider


class TrainingEngine:
    """Own the simulator resources commonly used together during a training run.

    The client, session manager, catalogue and scenario sampler are available only inside the context.
    """

    def __init__(self, settings: Settings) -> None:
        """Prepare the engine from validated training settings."""
        self.settings = settings
        self._stack: ExitStack | None = None
        self._client: SimulatorClient | None = None
        self._sessions: SessionProvider | None = None
        self._catalogue: ScenarioCatalogue | None = None
        self._sampler: ScenarioProvider | None = None

    def __enter__(self) -> Self:
        """Open the simulator client and session manager, then expose the shared resources.

        Returns:
            This engine, with its resources active.

        Raises:
            RuntimeError: if the engine is already active.

        """
        if self._stack is not None:
            message = "TrainingEngine is already active"
            raise RuntimeError(message)

        stack = ExitStack()
        try:
            client = stack.enter_context(SimulatorClient(self.settings.simulator))
            sessions = stack.enter_context(SimulatorSessions(client, self.settings.paths.runs))
            catalogue = ScenarioCatalogue(self.settings.paths.data / CATALOGUE_FILENAME)
            sampler = ScenarioSampler(self.settings.scenarios, self.settings.reward, sessions, catalogue)
        except BaseException:
            with suppress(BaseException):
                stack.close()
            raise

        self._client = client
        self._sessions = sessions
        self._catalogue = catalogue
        self._sampler = sampler
        self._stack = stack
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> bool | None:
        """Close sessions before the client, also when the caller raises.

        Returns:
            Whether an active context manager suppressed the caller's exception.

        Raises:
            RuntimeError: if the engine is not active.

        """
        stack = self._stack
        if stack is None:
            message = "TrainingEngine must be entered before it can be exited"
            raise RuntimeError(message)
        try:
            return stack.__exit__(exc_type, exc, traceback)
        finally:
            self._stack = None
            self._client = None
            self._sessions = None
            self._catalogue = None
            self._sampler = None

    @property
    def client(self) -> SimulatorClient:
        """The active simulator client."""
        if self._client is None:
            raise self._inactive_error()
        return self._client

    @property
    def sessions(self) -> SessionProvider:
        """Opens sessions on given networks; what is still open is deleted on exit."""
        if self._sessions is None:
            raise self._inactive_error()
        return self._sessions

    @property
    def catalogue(self) -> ScenarioCatalogue:
        """The persistent catalogue stored under the configured data directory."""
        if self._catalogue is None:
            raise self._inactive_error()
        return self._catalogue

    @property
    def sampler(self) -> ScenarioProvider:
        """Opens sessions on new networks, which it records in this engine's catalogue."""
        if self._sampler is None:
            raise self._inactive_error()
        return self._sampler

    @staticmethod
    def _inactive_error() -> RuntimeError:
        return RuntimeError("TrainingEngine resources are available only inside its with block")
