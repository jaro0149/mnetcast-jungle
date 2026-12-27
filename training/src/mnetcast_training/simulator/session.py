# Copyright (c) 2026 Jaroslav Tóth
"""Simulator sessions that are always deleted, whatever happens to the run."""

from __future__ import annotations

import logging
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from http import HTTPStatus
from typing import TYPE_CHECKING, Self

from mnetcast_training.simulator.errors import (
    SimulatorError,
    SimulatorResponseError,
    SimulatorUnavailableError,
)
from mnetcast_training.simulator.ledger import SessionLedger

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path
    from types import TracebackType

    from pydantic import JsonValue

    from mnetcast_training.simulator.client import SimulatorClient
    from mnetcast_training.simulator.models import (
        ActionMask,
        ActionSpace,
        CalibrateRequest,
        Calibration,
        CreateSessionRequest,
        Observation,
        Reward,
        Session,
        SessionInfo,
        State,
        Stream,
        StreamDetail,
        Topology,
        Transition,
    )

NAME_PREFIX = "mnetcast-training-"
LEDGER_DIRECTORY = ".sessions"

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Receiver:
    """A port where a stream leaves the network, and how many viewers are behind it."""

    router: str
    interface: str
    viewers: int


class NetworkSession:
    """One session: what does not change about its network, and the calls of an episode.

    One thread uses a session at a time. After a `SimulatorError` from `step`, call `reset` before going on.

    Attributes:
        id: the session's id in the simulator.
        info: the session's size when it was created.
        topology: the network.
        actions: the numbered actions.
        streams: the streams as they were when the session was created, in the order of the observation's rows.
        receivers: the receivers of each stream, in the order of the observation's stream rows.

    """

    def __init__(self, client: SimulatorClient, session: Session) -> None:
        """Read what does not change."""
        self.id = session.id
        self.info: SessionInfo = session.info
        self.topology: Topology = client.topology(self.id)
        self.actions: ActionSpace = client.actions(self.id)
        self.streams: tuple[Stream, ...] = client.streams(self.id)
        self.receivers = tuple(_receivers(client.stream(self.id, stream.id)) for stream in self.streams)
        self._client = client
        self._version = session.info.version
        self._calibrated = session.info.calibrated

    @property
    def version(self) -> int:
        """The number of steps since the session was created or reset."""
        return self._version

    @property
    def calibrated(self) -> bool:
        """Whether the reward weights in use were calibrated, and differ from those in the settings."""
        return self._calibrated

    def settings(self) -> dict[str, JsonValue]:
        """Read the simulator settings the session was built from, with the reward weights it started with.

        Returns:
            The settings as the simulator names them.

        """
        return self._client.session_settings(self.id)

    def state(self) -> State:
        """Read the figures of the current state.

        Returns:
            The figures.

        """
        return self._client.state(self.id)

    def observe(self) -> Observation:
        """Read what an agent sees of the current state.

        Returns:
            The observation.

        """
        return self._client.observe(self.id)

    def mask(self) -> ActionMask:
        """Read which actions are allowed in the current state.

        Returns:
            The mask.

        """
        return self._client.mask(self.id)

    def reward(self) -> Reward:
        """Read the reward of the current state.

        Returns:
            The reward, without a reconfiguration term.

        """
        return self._client.reward(self.id)

    def try_action(self, action_index: int) -> Transition:
        """Evaluate an action without carrying it out.

        Returns:
            What the action would lead to.

        """
        return self._client.try_action(self.id, action_index)

    def step(self, action_index: int) -> Transition:
        """Carry out an action.

        Returns:
            What the action led to.

        Raises:
            SimulatorError: if the session is not where this object left it, for example because an earlier step that
                timed out was carried out after all.

        """
        transition = self._client.step(self.id, action_index, version=self._version)
        expected = self._version + 1
        if transition.version != expected:
            message = f"Session {self.id} is at version {transition.version} instead of {expected}; reset it"
            raise SimulatorError(message)
        self._version = transition.version
        return transition

    def reset(self) -> None:
        """Go back to the initial state, for the next episode; a calibrated reward is kept."""
        self._version = self._client.reset(self.id).version

    def calibrate(self, request: CalibrateRequest) -> Calibration:
        """Calibrate the reward weights, and use them from now on.

        Returns:
            The weights.

        """
        self._calibrated = True  # Also if the answer is lost.
        return self._client.calibrate(self.id, request)


class SimulatorSessions:
    """Opens the sessions of one run, and makes sure that none is left in the simulator.

    Use it in a ``with`` block, once per run; `open` may be called from several threads. Entering deletes the sessions
    of runs that crashed. Sessions of runs that are still working, and of other programs, are never touched.

    A session is recognised by its topology's name, which is unique and written to a file before the session is created.
    Its id would come too late: it is known only when a create that can take many seconds has succeeded.
    """

    def __init__(self, client: SimulatorClient, runs: Path) -> None:
        """Prepare to open sessions.

        Args:
            client: the simulator.
            runs: the directory of the runs, which keep the names of their open sessions there.

        """
        self._client = client
        self._directory = runs / LEDGER_DIRECTORY
        self._address = str(client.settings.url)
        self._ledger: SessionLedger | None = None

    def __enter__(self) -> Self:
        """Clean up after crashed runs, and start this one's file.

        Returns:
            This object.

        """
        for ledger in SessionLedger.abandoned(self._directory):
            keep = True
            try:
                if ledger.simulator == self._address:
                    keep = self._delete_all(ledger)
            finally:
                ledger.close(keep=keep)
        self._ledger = SessionLedger.create(self._directory, self._address)
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        """Delete what is still open; what cannot be deleted now is left to the next run."""
        ledger, self._ledger = self._ledger, None
        if ledger is None:
            return
        keep = True
        try:
            keep = self._delete_all(ledger)
        except SimulatorError as error:
            _LOGGER.warning("The next run has to delete sessions: %s", error)
        finally:
            ledger.close(keep=keep)

    @contextmanager
    def open(self, request: CreateSessionRequest) -> Generator[NetworkSession]:
        """Create a session for a ``with`` block, and delete it afterwards, also after an error.

        Yields:
            The session.

        Raises:
            RuntimeError: if this object is not used in a ``with`` block itself.
            SimulatorResponseError: if the simulator refuses to create the session.
            SimulatorUnavailableError: if the simulator cannot be reached.

        """
        ledger = self._ledger
        if ledger is None:
            message = "Open sessions only inside the with block of SimulatorSessions"
            raise RuntimeError(message)
        name = f"{NAME_PREFIX}{uuid.uuid4()}"
        ledger.add(name)
        try:
            session = self._client.create_session(request, name=name)
        except SimulatorResponseError, SimulatorUnavailableError:
            ledger.remove(name)  # Certainly not created. After any other failure, the session may still appear.
            raise
        try:
            yield NetworkSession(self._client, session)
        finally:
            try:
                self._delete(session.id)
            except SimulatorError as error:
                _LOGGER.warning("Session %s is not deleted yet: %s", session.id, error)
            else:
                ledger.remove(name)

    def _delete_all(self, ledger: SessionLedger) -> bool:
        """Delete the sessions a ledger names.

        Returns:
            Whether the ledger is still needed, because a session is missing that the simulator may still be creating.

        """
        names = ledger.names
        if not names:
            return False
        found = {listed.info.topology: listed.id for listed in self._client.sessions() if listed.info.topology in names}
        for name, session_id in found.items():
            self._delete(session_id)
            ledger.remove(name)
        if found:
            _LOGGER.info("Deleted %d left-over simulator sessions", len(found))
            return found.keys() != names
        return ledger.age_seconds < self._client.settings.forget_session_after_seconds

    def _delete(self, session_id: str) -> None:
        """Delete a session, which may be gone already.

        Raises:
            SimulatorResponseError: if the simulator refuses for another reason.

        """
        try:
            self._client.delete_session(session_id)
        except SimulatorResponseError as error:
            if error.status != HTTPStatus.NOT_FOUND:
                raise


def _receivers(stream: StreamDetail) -> tuple[Receiver, ...]:
    """Read where a stream is received.

    Returns:
        The receivers, sorted by port.

    """
    if stream.intent is None:
        return ()
    receivers: list[Receiver] = []
    for port in stream.intent.receivers:
        router, interface = port.split(":", 1)
        # The simulator leaves out receivers with a single viewer.
        receivers.append(Receiver(router, interface, stream.intent.viewers.get(port, 1)))
    return tuple(receivers)
