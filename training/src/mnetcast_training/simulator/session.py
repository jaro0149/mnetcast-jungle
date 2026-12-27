# Copyright (c) 2026 Jaroslav Tóth
"""Simulator sessions that are always deleted, whatever happens to the run."""

from __future__ import annotations

import logging
import uuid
from contextlib import contextmanager
from http import HTTPStatus
from typing import TYPE_CHECKING, Self, override

from mnetcast_training.simulator.api import NetworkSession, Receiver, SessionProvider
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

_NAME_PREFIX = "mnetcast-training-"
_LEDGER_DIRECTORY = ".sessions"

_LOGGER = logging.getLogger(__name__)


class _RestSession(NetworkSession):
    """A session behind the REST API; what does not change is read once."""

    def __init__(self, client: SimulatorClient, session: Session) -> None:
        """Read what does not change."""
        self._id = session.id
        self._info = session.info
        self._topology = client.topology(self._id)
        self._actions = client.actions(self._id)
        self._streams = client.streams(self._id)
        self._receivers = tuple(_receivers(client.stream(self._id, stream.id)) for stream in self._streams)
        self._client = client
        self._version = session.info.version
        self._calibrated = session.info.calibrated

    @property
    @override
    def info(self) -> SessionInfo:
        return self._info

    @property
    @override
    def topology(self) -> Topology:
        return self._topology

    @property
    @override
    def actions(self) -> ActionSpace:
        return self._actions

    @property
    @override
    def streams(self) -> tuple[Stream, ...]:
        return self._streams

    @property
    @override
    def receivers(self) -> tuple[tuple[Receiver, ...], ...]:
        return self._receivers

    @property
    @override
    def version(self) -> int:
        return self._version

    @property
    @override
    def calibrated(self) -> bool:
        return self._calibrated

    @override
    def settings(self) -> dict[str, JsonValue]:
        return self._client.session_settings(self._id)

    @override
    def state(self) -> State:
        return self._client.state(self._id)

    @override
    def observe(self) -> Observation:
        return self._client.observe(self._id)

    @override
    def mask(self) -> ActionMask:
        return self._client.mask(self._id)

    @override
    def reward(self) -> Reward:
        return self._client.reward(self._id)

    @override
    def try_action(self, action_index: int) -> Transition:
        return self._client.try_action(self._id, action_index)

    @override
    def step(self, action_index: int) -> Transition:
        transition = self._client.step(self._id, action_index, version=self._version)
        expected = self._version + 1
        if transition.version != expected:
            message = f"Session {self._id} is at version {transition.version} instead of {expected}; reset it"
            raise SimulatorError(message)
        self._version = transition.version
        return transition

    @override
    def reset(self) -> None:
        self._version = self._client.reset(self._id).version

    @override
    def calibrate(self, request: CalibrateRequest) -> Calibration:
        self._calibrated = True  # Also if the answer is lost.
        return self._client.calibrate(self._id, request)


class SimulatorSessions(SessionProvider):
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
        self._directory = runs / _LEDGER_DIRECTORY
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

    @override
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
        name = f"{_NAME_PREFIX}{uuid.uuid4()}"
        ledger.add(name)
        try:
            session = self._client.create_session(request, name=name)
        except SimulatorResponseError, SimulatorUnavailableError:
            ledger.remove(name)  # Certainly not created. After any other failure, the session may still appear.
            raise
        try:
            yield _RestSession(self._client, session)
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
