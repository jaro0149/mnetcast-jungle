# Copyright (c) 2026 Jaroslav Tóth
"""Client of the simulator's REST API."""

from __future__ import annotations

import time
from dataclasses import dataclass
from http import HTTPStatus
from typing import TYPE_CHECKING, Self
from urllib.parse import quote

import httpx
from pydantic import JsonValue, TypeAdapter, ValidationError

from mnetcast_training.simulator.errors import (
    SimulatorConnectionLostError,
    SimulatorError,
    SimulatorOutOfMemoryError,
    SimulatorResponseError,
    SimulatorTimeoutError,
    SimulatorUnavailableError,
    StepResultLostError,
)
from mnetcast_training.simulator.models import (
    ActionMask,
    ActionSpace,
    ApiErrorBody,
    ApiModel,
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

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import TracebackType

    from mnetcast_training.settings import SimulatorSettings

_API_PATH = "/api/v1"
_SESSION_ID_HEADER = "Session-Id"

_SESSIONS = TypeAdapter(tuple[Session, ...])
_STREAMS = TypeAdapter(tuple[Stream, ...])
_JSON_OBJECT = TypeAdapter(dict[str, JsonValue])


@dataclass(frozen=True)
class _RequestOptions:
    body: ApiModel | dict[str, JsonValue] | None = None
    timeout: httpx.Timeout | None = None
    repeatable: bool = False


class _SimulatorClientBase:
    """Shared connection setup and request handling."""

    def __init__(self, settings: SimulatorSettings) -> None:
        """Prepare the client; the first call opens a connection."""
        self.settings = settings
        self._timeout = httpx.Timeout(settings.request_timeout_seconds, connect=settings.connect_timeout_seconds)
        self._create_timeout = httpx.Timeout(settings.create_timeout_seconds, connect=settings.connect_timeout_seconds)
        self._http = httpx.Client(
            base_url=str(settings.url).rstrip("/") + _API_PATH,
            timeout=self._timeout,
            limits=httpx.Limits(),  # as many connections as there are threads
        )

    def __enter__(self) -> Self:
        """Use the client in a ``with`` block.

        Returns:
            The client.

        """
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        """Close the connections."""
        self.close()

    def close(self) -> None:
        """Close the connections; sessions stay alive in the simulator."""
        self._http.close()

    def _read(self, method: str, path: str, session_id: str | None = None) -> httpx.Response:
        """Make a call that changes nothing.

        Returns:
            The successful response.

        """
        return self._send(method, path, session_id, options=_RequestOptions(repeatable=True))

    def _send(
        self,
        method: str,
        path: str,
        session_id: str | None = None,
        *,
        options: _RequestOptions | None = None,
    ) -> httpx.Response:
        """Make a call, and repeat it if it failed without an answer and that is safe.

        Returns:
            The successful response.

        """
        request_options = options or _RequestOptions()
        body = request_options.body
        json = body.model_dump(mode="json", by_alias=True) if isinstance(body, ApiModel) else body
        headers = {} if session_id is None else {_SESSION_ID_HEADER: session_id}
        attempts_left = self.settings.retries
        while True:
            try:
                response = self._http.request(
                    method, path, headers=headers, json=json, timeout=request_options.timeout or self._timeout
                )
            except httpx.TransportError as error:
                failure = _failure(f"{method} {path}", error)
                harmless = request_options.repeatable or isinstance(failure, SimulatorUnavailableError)
                if attempts_left == 0 or not harmless:
                    raise failure from error
            else:
                if not response.is_success:
                    refusal = _refusal(response)
                    raise refusal
                return response
            attempts_left -= 1
            time.sleep(self.settings.retry_delay_seconds)


class _SessionReadClient(_SimulatorClientBase):
    """Read endpoints for data belonging to a session."""

    def session(self, session_id: str) -> SessionInfo:
        """Read the size and version of a session.

        Returns:
            The session's figures.

        """
        return _parse(SessionInfo.model_validate_json, self._read("GET", "/session", session_id))

    def session_settings(self, session_id: str) -> dict[str, JsonValue]:
        """Read the simulator settings the session was built from.

        Returns:
            The settings as the simulator names them.

        """
        return _parse(_JSON_OBJECT.validate_json, self._read("GET", "/session/settings", session_id))

    def topology(self, session_id: str) -> Topology:
        """Read the network, which does not change.

        Returns:
            The network.

        """
        return _parse(Topology.model_validate_json, self._read("GET", "/session/topology", session_id))

    def actions(self, session_id: str) -> ActionSpace:
        """Read the numbered actions, which do not change.

        Returns:
            The actions.

        """
        return _parse(ActionSpace.model_validate_json, self._read("GET", "/session/actions", session_id))

    def streams(self, session_id: str) -> tuple[Stream, ...]:
        """Read the streams of the current state.

        Returns:
            The streams, in the order of the observation's rows.

        """
        return _parse(_STREAMS.validate_json, self._read("GET", "/session/streams", session_id))

    def stream(self, session_id: str, stream_id: str) -> StreamDetail:
        """Read one stream with its receivers.

        Returns:
            The stream.

        """
        return _parse(
            StreamDetail.model_validate_json,
            self._read("GET", f"/session/streams/{quote(stream_id, safe='')}", session_id),
        )

    def state(self, session_id: str) -> State:
        """Read the figures of the current state.

        Returns:
            The figures.

        """
        return _parse(State.model_validate_json, self._read("GET", "/session/state", session_id))

    def observe(self, session_id: str) -> Observation:
        """Read what an agent sees of the current state.

        Returns:
            The observation.

        """
        return _parse(Observation.model_validate_json, self._read("POST", "/session/observe", session_id))

    def mask(self, session_id: str) -> ActionMask:
        """Read which actions are allowed in the current state.

        Returns:
            The mask.

        """
        return _parse(ActionMask.model_validate_json, self._read("POST", "/session/mask", session_id))

    def reward(self, session_id: str) -> Reward:
        """Read the reward of the current state.

        Returns:
            The reward, without a reconfiguration term.

        """
        return _parse(Reward.model_validate_json, self._read("POST", "/session/reward", session_id))


class SimulatorClient(_SessionReadClient):
    """Typed calls to the simulator, which keep connections open and may be made from several threads.

    A call that never reached the simulator is repeated. One that may have reached it is repeated only if that cannot do
    harm: calls that change nothing, `reset`, and a `step` that the session's version shows was not carried out.

    Every method can raise a `SimulatorError`: `SimulatorResponseError` if the simulator refuses the call, and otherwise
    the class that says what is known about the call.

    Attributes:
        settings: where the simulator is, and how long and often to try.

    """

    def check_health(self) -> None:
        """Return if the simulator answers."""
        self._read("GET", "/health")

    def sessions(self) -> tuple[Session, ...]:
        """List every live session, also those of other clients.

        Returns:
            The sessions.

        """
        return _parse(_SESSIONS.validate_json, self._read("GET", "/sessions"))

    def create_session(self, request: CreateSessionRequest, *, name: str | None = None) -> Session:
        """Generate a network and create a session on it, which lives until it is deleted.

        Args:
            request: what to generate.
            name: a name for the topology, which `sessions` lists; it does not change what is generated.

        Returns:
            The session with its id.

        Raises:
            SimulatorOutOfMemoryError: if the connection broke, most likely because the network needs too much memory.
            SimulatorError: if the answer names no session.

        """
        body = request.model_dump(mode="json", by_alias=True)
        if name is not None:
            body["topology"]["name"] = name
        try:
            response = self._send("POST", "/sessions", options=_RequestOptions(body=body, timeout=self._create_timeout))
        except SimulatorConnectionLostError as error:
            message = f"{error}. The simulator probably ran out of memory; give it a larger heap or ask for less"
            raise SimulatorOutOfMemoryError(message) from error
        session_id = response.headers.get(_SESSION_ID_HEADER)
        if session_id is None:
            message = f"The simulator created a session without a {_SESSION_ID_HEADER} header"
            raise SimulatorError(message)
        return Session(id=session_id, info=_parse(SessionInfo.model_validate_json, response))

    def delete_session(self, session_id: str) -> None:
        """Delete a session and free its memory."""
        self._send("DELETE", "/session", session_id)

    def try_action(self, session_id: str, action_index: int) -> Transition:
        """Evaluate an action without changing the session.

        Returns:
            What the action would lead to.

        """
        body: dict[str, JsonValue] = {"actionIndex": action_index, "commit": False}
        return _parse(
            Transition.model_validate_json,
            self._send("POST", "/session/step", session_id, options=_RequestOptions(body=body, repeatable=True)),
        )

    def step(self, session_id: str, action_index: int, *, version: int) -> Transition:
        """Carry out an action.

        Args:
            session_id: the session.
            action_index: which of the session's actions.
            version: the version the session is at. If the connection breaks, it tells whether the step was carried out.

        Returns:
            What the action led to.

        Raises:
            StepResultLostError: if the step was carried out, but the connection broke before the answer.
            SimulatorConnectionLostError: if the connection broke on every attempt, and the step was not carried out.

        """
        body: dict[str, JsonValue] = {"actionIndex": action_index, "commit": True}
        attempts_left = self.settings.retries
        while True:
            try:
                return _parse(
                    Transition.model_validate_json,
                    self._send("POST", "/session/step", session_id, options=_RequestOptions(body=body)),
                )
            except SimulatorConnectionLostError as error:
                current = self.session(session_id).version
                if current != version:
                    message = f"{error}. The session went from version {version} to {current}, so the result is lost"
                    raise StepResultLostError(message) from error
                if attempts_left == 0:
                    raise
            attempts_left -= 1
            time.sleep(self.settings.retry_delay_seconds)

    def reset(self, session_id: str) -> SessionInfo:
        """Take the session back to its initial state and version 0; a calibrated reward is kept.

        Returns:
            The session's figures after the reset.

        """
        return _parse(
            SessionInfo.model_validate_json,
            self._send("POST", "/session/reset", session_id, options=_RequestOptions(repeatable=True)),
        )

    def calibrate(self, session_id: str, request: CalibrateRequest) -> Calibration:
        """Calibrate the reward weights from random walks, and use them in the session from now on.

        Returns:
            The weights.

        """
        response = self._send(
            "POST",
            "/session/calibrate",
            session_id,
            options=_RequestOptions(body=request, timeout=self._create_timeout),
        )
        return _parse(Calibration.model_validate_json, response)


def _failure(call: str, error: httpx.TransportError) -> SimulatorError:
    """Sort a call without an answer by what is known about it.

    Returns:
        The error to raise.

    """
    if isinstance(error, httpx.ConnectError | httpx.ConnectTimeout):
        return SimulatorUnavailableError(
            f"{call}: cannot connect to the simulator at {error.request.url.netloc.decode()} ({error}); is it running?"
        )
    if isinstance(error, httpx.TimeoutException):
        return SimulatorTimeoutError(f"{call}: no answer from the simulator in time")
    return SimulatorConnectionLostError(f"{call}: the connection broke before the answer ({error})")


def _refusal(response: httpx.Response) -> SimulatorResponseError:
    """Read an error response, also one that something other than the simulator wrote.

    Returns:
        The error to raise.

    """
    try:
        message = ApiErrorBody.model_validate_json(response.content).message
    except ValidationError:
        message = response.text or HTTPStatus(response.status_code).phrase
    return SimulatorResponseError(response.status_code, message)


def _parse[T](validate: Callable[[bytes], T], response: httpx.Response) -> T:
    """Read a response body.

    Returns:
        The typed body.

    Raises:
        SimulatorError: if the body does not have the expected shape.

    """
    try:
        return validate(response.content)
    except ValidationError as error:
        message = f"Unexpected answer to {response.request.method} {response.request.url.path}: {error}"
        raise SimulatorError(message) from error
