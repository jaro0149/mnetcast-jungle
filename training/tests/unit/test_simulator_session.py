# Copyright (c) 2026 Jaroslav Tóth
"""Tests of the simulator sessions and of the files that remember them."""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING

import pytest

from mnetcast_training.simulator import CreateSessionRequest, Receiver, StateRequest, TopologyRequest
from mnetcast_training.simulator.errors import SimulatorError, SimulatorResponseError, SimulatorTimeoutError
from mnetcast_training.simulator.ledger import SessionLedger
from mnetcast_training.simulator.session import SimulatorSessions
from tests.unit.fake_simulator import DROPPED, FORGET_AFTER_SECONDS, FakeSimulator, Reply, client_of, session_info

if TYPE_CHECKING:
    from pathlib import Path

REQUEST = CreateSessionRequest(
    topology=TopologyRequest(cluster_count=1, mean_galaxy_size=12, mean_cluster_size=1, seed=11),
    state=StateRequest(
        mean_interface_load=0.4,
        stream_count=1,
        mean_stream_bandwidth=20_000_000,
        mean_subscribers_per_stream=6,
        mean_replication_points_per_stream=2,
        seed=12,
    ),
)
STREAM: dict[str, object] = {
    "index": 0,
    "id": "s1",
    "group": "232.0.0.1",
    "source": None,
    "bandwidthBps": 1000,
    "packetSizeBytes": 1000,
    "dscp": 0,
    "maxDelay": None,
    "viewers": 6,
    "receivers": 2,
    "sourcePort": "r1:eth0/0",
    "rendezvousPoint": None,
    "bidirectional": False,
    "treeRouters": 2,
    "replicationPoints": [],
}
INTENT = {
    "sourcePort": "r1:eth0/0",
    "receivers": ["r2:eth0/1", "r3:eth1/0:7"],
    "viewers": {"r2:eth0/1": 5},
    "rendezvousPoint": None,
    "bidirectional": False,
}
STREAM_DETAIL: dict[str, object] = {**STREAM, "intent": INTENT, "quality": [], "errors": 0, "warnings": 0}
CREATED = [
    Reply(session_info(), headers={"Session-Id": "abc"}),
    Reply({"name": "net", "rendezvousPointCandidates": [], "routers": [], "links": []}),
    Reply({"size": 0, "actions": []}),
    Reply([STREAM]),
    Reply(STREAM_DETAIL),
]
DELETED = Reply(status=204)
DELETE = "DELETE /api/v1/session"
LIST = "GET /api/v1/sessions"


def _listing(*names: str) -> Reply:
    return Reply([{"id": f"id of {name}", "info": session_info(name=name)} for name in names])


def _files(runs: Path) -> list[Path]:
    return sorted((runs / ".sessions").iterdir())


def _crashed_run(runs: Path, simulator: str, *names: str) -> None:
    ledger = SessionLedger.create(runs / ".sessions", simulator)
    for name in names:
        ledger.add(name)
    ledger.close(keep=True)


def test_a_session_is_read_once_and_deleted(tmp_path: Path) -> None:
    """Give the session a unique name, read its receivers, and leave nothing behind."""
    with (
        FakeSimulator(*CREATED, DELETED, *CREATED, DELETED) as server,
        client_of(server.url) as client,
        SimulatorSessions(client, tmp_path) as sessions,
    ):
        for _ in range(2):
            with sessions.open(REQUEST) as session:
                assert session.receivers == ((Receiver("r2", "eth0/1", 5), Receiver("r3", "eth1/0:7", 1)),)
            assert server.calls[-1] == DELETE

    assert {request.session_id for request in server.requests if "/session/" in request.call} == {"abc"}
    creates = [str(request.body) for request in server.requests if request.call == "POST /api/v1/sessions"]
    assert all("mnetcast-training-" in body for body in creates)
    assert creates[0] != creates[1]
    assert _files(tmp_path) == []


def test_an_error_inside_the_block_deletes_the_session(tmp_path: Path) -> None:
    """Pass the caller's error on after the deletion.

    Raises:
        ZeroDivisionError: caught by the test itself.

    """
    with (
        FakeSimulator(*CREATED, DELETED) as server,
        client_of(server.url) as client,
        SimulatorSessions(client, tmp_path) as sessions,
        pytest.raises(ZeroDivisionError),
        sessions.open(REQUEST),
    ):
        raise ZeroDivisionError

    assert server.calls[-1] == DELETE


def test_an_error_while_reading_the_network_deletes_the_session(tmp_path: Path) -> None:
    """Delete a session that was created, but could not be read."""
    refused = Reply({"status": 500, "message": "broken"}, status=500)
    with (
        FakeSimulator(CREATED[0], refused, DELETED) as server,
        client_of(server.url) as client,
        SimulatorSessions(client, tmp_path) as sessions,
        pytest.raises(SimulatorResponseError, match="broken"),
        sessions.open(REQUEST),
    ):
        pytest.fail("The session cannot be used")

    assert server.calls[-1] == DELETE


def test_a_session_that_is_gone_already_counts_as_deleted(tmp_path: Path) -> None:
    """Accept that someone else deleted the session."""
    gone = Reply({"status": 404, "message": "No session 'abc'"}, status=404)
    with (
        FakeSimulator(*CREATED, gone) as server,
        client_of(server.url) as client,
        SimulatorSessions(client, tmp_path) as sessions,
        sessions.open(REQUEST),
    ):
        pass

    assert server.calls[-1] == DELETE
    assert _files(tmp_path) == []


def test_a_failed_delete_is_left_to_the_next_run(tmp_path: Path) -> None:
    """Keep the caller's result, and delete the session when the simulator answers again."""
    with FakeSimulator(*CREATED, *[DROPPED] * 4) as server, client_of(server.url) as client:
        with SimulatorSessions(client, tmp_path) as sessions, sessions.open(REQUEST):
            pass
        (file,) = _files(tmp_path)
        (ledger,) = SessionLedger.abandoned(file.parent)
        (name,) = ledger.names
        ledger.close(keep=True)

        with FakeSimulator(_listing("other", name), DELETED) as restarted:
            file.write_text(file.read_text(encoding="utf-8").replace(server.url, restarted.url), encoding="utf-8")
            with client_of(restarted.url) as next_client, SimulatorSessions(next_client, tmp_path):
                pass

    assert restarted.calls == [LIST, DELETE]
    assert restarted.requests[-1].session_id == f"id of {name}"
    assert _files(tmp_path) == []


def test_a_refused_create_needs_no_cleaning(tmp_path: Path) -> None:
    """Forget a session that the simulator refused to create."""
    refused = Reply({"status": 400, "message": "bad seed"}, status=400)
    with (
        FakeSimulator(refused) as server,
        client_of(server.url) as client,
        SimulatorSessions(client, tmp_path) as sessions,
        pytest.raises(SimulatorResponseError, match="bad seed"),
        sessions.open(REQUEST),
    ):
        pytest.fail("There is no session")

    assert len(server.requests) == 1
    assert _files(tmp_path) == []


def test_a_create_that_timed_out_is_remembered(tmp_path: Path) -> None:
    """Keep the name while the simulator may still be creating the session, whose id is unknown."""
    with (
        FakeSimulator(Reply(session_info(), delay=0.6), _listing()) as server,
        client_of(server.url, timeout=0.2) as client,
        SimulatorSessions(client, tmp_path) as sessions,
        pytest.raises(SimulatorTimeoutError),
        sessions.open(REQUEST),
    ):
        pytest.fail("There is no session")

    assert server.calls == ["POST /api/v1/sessions", LIST]
    assert len(_files(tmp_path)) == 1


def test_only_sessions_of_crashed_runs_are_deleted(tmp_path: Path) -> None:
    """Leave the sessions of a run that is still working, and of others, alone."""
    with FakeSimulator(_listing("crashed", "working", "other"), DELETED) as server, client_of(server.url) as client:
        address = str(client.settings.url)
        _crashed_run(tmp_path, address, "crashed")
        _crashed_run(tmp_path, "http://elsewhere/", "working")
        working = SessionLedger.create(tmp_path / ".sessions", address)
        working.add("working")
        with SimulatorSessions(client, tmp_path):
            pass
        working.close(keep=False)

    assert [request.session_id for request in server.requests] == [None, "id of crashed"]
    assert len(_files(tmp_path)) == 1, "the file of the other simulator is kept"


def test_a_missing_session_is_forgotten_after_a_while(tmp_path: Path) -> None:
    """Stop looking for a session once the simulator cannot be creating it any more."""
    with FakeSimulator(_listing(), _listing()) as server, client_of(server.url) as client:
        _crashed_run(tmp_path, str(client.settings.url), "crashed")
        with SimulatorSessions(client, tmp_path):
            pass
        (file,) = _files(tmp_path)

        long_ago = time.time() - FORGET_AFTER_SECONDS - 1
        os.utime(file, (long_ago, long_ago))
        with SimulatorSessions(client, tmp_path):
            pass

    assert _files(tmp_path) == []


def test_a_line_cut_by_a_crash_is_ignored(tmp_path: Path) -> None:
    """Read the complete lines, and go on writing after them."""
    ledger = SessionLedger.create(tmp_path, "http://simulator/")
    for name in ("first", "second", "third"):
        ledger.add(name)
    ledger.remove("second")
    ledger.close(keep=True)
    (file,) = tmp_path.iterdir()
    with file.open("a", encoding="utf-8") as stream:
        stream.write('{"open')

    (abandoned,) = SessionLedger.abandoned(tmp_path)
    assert abandoned.names == {"first", "third"}
    abandoned.remove("first")
    abandoned.close(keep=True)

    (again,) = SessionLedger.abandoned(tmp_path)
    assert again.simulator == "http://simulator/"
    assert again.names == {"third"}
    again.close(keep=False)


def test_a_session_at_an_unexpected_version_is_an_error(tmp_path: Path) -> None:
    """Notice that a step was carried out that this object does not know of, and go on after a reset."""
    terms = [
        "loss",
        "delay",
        "jitter",
        "efficiency",
        "headroom",
        "reconfiguration",
        "protection",
        "switchover",
        "total",
    ]
    transition: dict[str, object] = {
        "version": 2,
        "committed": True,
        "action": {"index": 0, "type": "NoOp"},
        "reward": dict.fromkeys(terms, 0),
        "reconfiguration": {
            "changedStreams": [],
            "changedRouters": [],
            "addedEntries": 0,
            "removedEntries": 0,
            "modifiedEntries": 0,
            "controlStateChanges": 0,
            "configuredRouters": [],
        },
        "metrics": {
            "maxLinkUtilization": 0,
            "p95LinkUtilization": 0,
            "multicastLinkBandwidthBps": 0,
            "activeRendezvousPoints": [],
            "viewers": 0,
            "lostViewers": 0,
            "viewerLossRate": 0,
            "viewersOverBudget": 0,
            "unprotectedViewers": 0,
            "minReplicationHeadroom": 0,
            "minStateTableHeadroom": 0,
            "maxUtilization": 0,
        },
    }
    replies = (Reply(transition), Reply(session_info()), Reply(transition | {"version": 1}))
    with (
        FakeSimulator(*CREATED, *replies, DELETED) as server,
        client_of(server.url) as client,
        SimulatorSessions(client, tmp_path) as sessions,
        sessions.open(REQUEST) as session,
    ):
        with pytest.raises(SimulatorError, match="version 2 instead of 1"):
            session.step(0)
        session.reset()
        assert session.step(0).version == session.version == 1


def test_sessions_need_the_with_block(tmp_path: Path) -> None:
    """Refuse to open a session that nothing would clean up."""
    with (
        FakeSimulator() as server,
        client_of(server.url) as client,
        pytest.raises(RuntimeError, match="with block"),
        SimulatorSessions(client, tmp_path).open(REQUEST),
    ):
        pytest.fail("There is no session")
