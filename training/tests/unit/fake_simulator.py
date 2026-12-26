# Copyright (c) 2026 Jaroslav Tóth
"""A server on a local port that answers as a test tells it to."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import TYPE_CHECKING, Self, override

from pydantic import AnyHttpUrl

from mnetcast_training.settings import SimulatorSettings
from mnetcast_training.simulator.client import SimulatorClient

if TYPE_CHECKING:
    from types import TracebackType

RETRIES = 2
FORGET_AFTER_SECONDS = 1000


@dataclass(frozen=True)
class Reply:
    """One answer; ``dropped`` breaks the connection instead, as the simulator does when it runs out of memory."""

    body: object = None
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict[str, str])
    delay: float = 0
    dropped: bool = False


DROPPED = Reply(dropped=True)


@dataclass(frozen=True)
class Request:
    """One request the server got; ``connection`` is the client's port."""

    call: str
    session_id: str | None
    body: object
    connection: int


def _handler_type(requests: list[Request], remaining: list[Reply]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def answer(self) -> None:
            content = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            requests.append(
                Request(
                    call=f"{self.command} {self.path}",
                    session_id=self.headers.get("Session-Id"),
                    body=json.loads(content) if content else None,
                    connection=self.client_address[1],
                )
            )
            reply = remaining.pop(0)
            time.sleep(reply.delay)
            if reply.dropped:
                self.close_connection = True
                return
            try:
                self.send(reply)
            except ConnectionError:
                # A client with a shorter timeout than the delay has hung up, which is what such a test is about.
                self.close_connection = True
                if not reply.delay:
                    raise

        def send(self, reply: Reply) -> None:
            text = reply.body if isinstance(reply.body, str) else json.dumps(reply.body)
            payload = b"" if reply.status == HTTPStatus.NO_CONTENT else text.encode()
            self.send_response(reply.status)
            for name, value in reply.headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        @override
        def log_message(self, format: str, *args: object) -> None:
            """Keep the test output clean."""

    for method in ("do_GET", "do_POST", "do_DELETE"):
        setattr(Handler, method, Handler.answer)
    return Handler


class FakeSimulator:
    """Answers the calls in order with the given replies, and records them."""

    def __init__(self, *replies: Reply) -> None:
        """Start listening on a free port."""
        self.requests: list[Request] = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _handler_type(self.requests, list(replies)))
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self._server.daemon_threads = True

    @property
    def calls(self) -> list[str]:
        """The method and path of each request."""
        return [request.call for request in self.requests]

    def __enter__(self) -> Self:
        """Start answering.

        Returns:
            The server.

        """
        self._thread.start()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        """Stop the server."""
        self._server.shutdown()
        self._server.socket.close()


def client_of(url: str, *, timeout: float = 5, create_timeout: float | None = None) -> SimulatorClient:
    """Make a client that does not wait between repetitions.

    Returns:
        The client.

    """
    return SimulatorClient(
        SimulatorSettings(
            url=AnyHttpUrl(url),
            parallel_sessions=1,
            connect_timeout_seconds=5,
            request_timeout_seconds=timeout,
            create_timeout_seconds=timeout if create_timeout is None else create_timeout,
            retries=RETRIES,
            retry_delay_seconds=0,
            forget_session_after_seconds=FORGET_AFTER_SECONDS,
        )
    )


def session_info(version: int = 0, name: str = "net") -> dict[str, object]:
    """Describe a session.

    Returns:
        The JSON of a ``SessionInfo``.

    """
    return {
        "topology": name,
        "routers": 24,
        "links": 58,
        "rendezvousPointCandidates": 4,
        "streams": 10,
        "version": version,
        "calibrated": False,
    }
