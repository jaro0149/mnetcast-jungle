# Copyright (c) 2026 Jaroslav Tóth
"""Resources used together for training and evaluation."""

from __future__ import annotations

from contextlib import ExitStack, suppress
from typing import TYPE_CHECKING, Self

import torch

from mnetcast_training.engine.state import TrainingState
from mnetcast_training.simulator.client import SimulatorClient
from mnetcast_training.simulator.scenarios import CATALOGUE_FILENAME, ScenarioCatalogue, ScenarioSampler
from mnetcast_training.simulator.session import SimulatorSessions
from mnetcast_training.store import open_store
from mnetcast_training.utils.device import choose_device
from mnetcast_training.utils.signals import StopSignal

if TYPE_CHECKING:
    from types import TracebackType

    from mnetcast_training.settings import Settings
    from mnetcast_training.simulator import ScenarioProvider, SessionProvider


class TrainingEngine:
    """Own the resources commonly used together, for a training run or only for work with the simulator.

    They are available only inside the context.
    """

    def __init__(self, settings: Settings, *, training: bool = False) -> None:
        """Prepare the engine.

        Args:
            settings: validated training settings.
            training: whether to also prepare a new `state`, and to take Ctrl+C as a request to stop, which the caller
                must then check with `stop_requested`. Otherwise Ctrl+C interrupts the caller as usual.

        """
        self.settings = settings
        self._training = training
        self._stack: ExitStack | None = None
        self._client: SimulatorClient | None = None
        self._sessions: SessionProvider | None = None
        self._catalogue: ScenarioCatalogue | None = None
        self._sampler: ScenarioProvider | None = None
        self._signal: StopSignal | None = None
        self._state: TrainingState | None = None

    def __enter__(self) -> Self:
        """Check that the simulator answers, and open the resources.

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
            self._open(stack)
        except BaseException:
            self._forget()
            with suppress(BaseException):
                stack.close()
            raise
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
            self._forget()

    def _open(self, stack: ExitStack) -> None:
        settings = self.settings
        if self._training:  # First, so that Ctrl+C cannot interrupt the deletion of the sessions.
            self._signal = stack.enter_context(StopSignal(settings.run.repeated_signal_seconds))
        client = stack.enter_context(SimulatorClient(settings.simulator))
        client.check_health()
        sessions = stack.enter_context(SimulatorSessions(client, settings.paths.runs))
        catalogue = ScenarioCatalogue(settings.paths.data / CATALOGUE_FILENAME)
        self._client, self._sessions, self._catalogue = client, sessions, catalogue
        self._sampler = ScenarioSampler(settings.scenarios, settings.reward, sessions, catalogue)
        if self._training:
            torch.set_num_threads(settings.run.cpu_threads)
            self._state = TrainingState(settings, open_store(settings.paths.data), choose_device(settings.device))

    def _forget(self) -> None:
        self._client = self._sessions = self._catalogue = self._sampler = self._signal = self._state = None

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

    @property
    def state(self) -> TrainingState:
        """What is trained, new until a checkpoint is loaded into it; only with ``training=True``."""
        if self._state is None:
            raise self._inactive_error() if self._stack is None else self._not_training_error()
        return self._state

    @property
    def stop_requested(self) -> bool:
        """Whether Ctrl+C or SIGTERM asked the training to stop; only with ``training=True``."""
        if self._signal is None:
            raise self._inactive_error() if self._stack is None else self._not_training_error()
        return self._signal.requested

    @staticmethod
    def _inactive_error() -> RuntimeError:
        return RuntimeError("TrainingEngine resources are available only inside its with block")

    @staticmethod
    def _not_training_error() -> RuntimeError:
        return RuntimeError("Only TrainingEngine(settings, training=True) trains")
