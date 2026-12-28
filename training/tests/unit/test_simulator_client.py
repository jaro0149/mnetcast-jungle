# Copyright (c) 2026 Jaroslav Tóth
"""Tests of the simulator client against a fake server."""

from __future__ import annotations

import socket

import pytest

from mnetcast_training.simulator import CalibrateRequest, CreateSessionRequest, StateRequest, TopologyRequest
from mnetcast_training.simulator.errors import (
    SimulatorConnectionLostError,
    SimulatorError,
    SimulatorOutOfMemoryError,
    SimulatorResponseError,
    SimulatorTimeoutError,
    SimulatorUnavailableError,
    StepResultLostError,
)
from tests.unit.fake_simulator import DROPPED, RETRIES, FakeSimulator, Reply, client_of, session_info

HEALTHY = Reply({"status": "ok"})

SUMMARY = {
    "maxLinkUtilization": 0.5,
    "p95LinkUtilization": 0.4,
    "multicastLinkBandwidthBps": 1000,
    "activeRendezvousPoints": ["r1"],
    "viewers": 10,
    "lostViewers": 0.0,
    "viewerLossRate": 0.0,
    "viewersOverBudget": 0,
    "unprotectedViewers": 3,
    "minReplicationHeadroom": 0.9,
    "minStateTableHeadroom": 0.9,
    "maxUtilization": 0.6,
}
REWARD = {
    "loss": 0.0,
    "delay": 0.0,
    "jitter": 0.0,
    "efficiency": 0.0,
    "headroom": 0.0,
    "reconfiguration": 0.25,
    "protection": 0.0,
    "switchover": 0.0,
    "total": -0.25,
}
RECONFIGURATION = {
    "changedStreams": ["s1"],
    "changedRouters": ["r1"],
    "addedEntries": 1,
    "removedEntries": 0,
    "modifiedEntries": 0,
    "controlStateChanges": 0,
    "configuredRouters": [],
}
REQUEST = CreateSessionRequest(
    topology=TopologyRequest(cluster_count=1, mean_galaxy_size=12, mean_cluster_size=1, seed=11),
    state=StateRequest(
        mean_interface_load=0.4,
        stream_count=10,
        mean_stream_bandwidth=20_000_000,
        mean_subscribers_per_stream=6,
        mean_replication_points_per_stream=2,
        seed=12,
    ),
    settings={"environment": {"actionSpace": {"sptThresholds": [None, 0]}}},
)


def _transition(version: int, *, committed: bool = True) -> Reply:
    return Reply({
        "version": version,
        "committed": committed,
        "action": {"index": 7, "type": "MoveRendezvousPoint", "streamId": "s1", "rendezvousPoint": "r1"},
        "reward": REWARD,
        "reconfiguration": RECONFIGURATION,
        "metrics": SUMMARY,
    })


def test_create_sends_the_request_and_returns_the_id() -> None:
    """Write names as the simulator does, and take the id from the header."""
    with FakeSimulator(Reply(session_info(), headers={"Session-Id": "abc"})) as server, client_of(server.url) as client:
        session = client.create_session(REQUEST)

    assert session.id == "abc"
    assert session.info.topology == "net"
    assert server.calls == ["POST /api/v1/sessions"]
    assert server.requests[0].body == {
        "topology": {"clusterCount": 1, "meanGalaxySize": 12.0, "meanClusterSize": 1.0, "seed": 11},
        "state": {
            "meanInterfaceLoad": 0.4,
            "streamCount": 10,
            "meanStreamBandwidth": 20_000_000,
            "meanSubscribersPerStream": 6.0,
            "meanReplicationPointsPerStream": 2.0,
            "seed": 12,
        },
        "failureScenarios": [],
        "settings": {"environment": {"actionSpace": {"sptThresholds": [None, 0]}}},
    }


def test_create_and_calibration_use_the_create_timeout() -> None:
    """Use the longer timeout and preserve the calibration request body."""
    calibration: dict[str, object] = {
        "weights": {
            "loss": 1,
            "delay": 1,
            "jitter": 1,
            "efficiency": 1,
            "headroom": 1,
            "headroomThreshold": 0,
            "reconfiguration": 1,
            "protection": 1,
            "switchover": 1,
            "perViewer": False,
            "maxDelayExcess": 1,
        },
        "change": {},
        "uncalibrated": [],
        "transitions": 1,
    }
    with (
        FakeSimulator(
            Reply(session_info(), headers={"Session-Id": "abc"}, delay=0.15),
            Reply(calibration, delay=0.15),
        ) as server,
        client_of(server.url, timeout=0.05, create_timeout=0.5) as client,
    ):
        session = client.create_session(REQUEST)
        result = client.calibrate(session.id, CalibrateRequest(walks=1))

    assert result.transitions == 1
    assert server.calls == ["POST /api/v1/sessions", "POST /api/v1/session/calibrate"]
    assert server.requests[-1].body == CalibrateRequest(walks=1).model_dump(mode="json", by_alias=True)


def test_calls_name_their_session_and_share_a_connection() -> None:
    """Send the session id in the header, and keep the connection open between calls."""
    table = {"names": ["load"], "rows": 1, "columns": 1, "values": [0.5]}
    observation = {
        "routers": table,
        "links": table,
        "streams": table,
        "global": table,
        "linkEnds": [0, 1],
        "streamSources": [0],
        "streamRendezvousPoints": [-1],
        "treeEntries": [0, 0],
        "treeFanOut": [2],
        "rpfOverrides": [],
        "addedLater": 1,
    }
    mask = {"size": 2, "mask": [True, False], "reasons": None}
    with FakeSimulator(Reply(observation), Reply(mask), _transition(1)) as server, client_of(server.url) as client:
        observed = client.observe("abc")
        allowed = client.mask("abc")
        transition = client.step("abc", 7, version=0)

    assert observed.global_.values == (0.5,)
    assert allowed.mask == (True, False)
    assert transition.version == 1
    assert transition.action.rendezvous_point == "r1"
    assert server.calls == [
        "POST /api/v1/session/observe",
        "POST /api/v1/session/mask",
        "POST /api/v1/session/step",
    ]
    assert {request.session_id for request in server.requests} == {"abc"}
    assert len({request.connection for request in server.requests}) == 1
    assert server.requests[-1].body == {"actionIndex": 7, "commit": True}


def test_a_stream_id_is_escaped() -> None:
    """Keep an id with special characters in one path segment."""
    with FakeSimulator(Reply("{}")) as server, client_of(server.url) as client, pytest.raises(SimulatorError):
        client.stream("abc", "a/b?c")

    assert server.calls == ["GET /api/v1/session/streams/a%2Fb%3Fc"]


def test_a_read_is_repeated_after_a_dropped_connection() -> None:
    """Repeat a call that changes nothing."""
    with FakeSimulator(DROPPED, DROPPED, HEALTHY) as server, client_of(server.url) as client:
        client.check_health()

    assert len(server.requests) == 1 + RETRIES


def test_repeating_ends() -> None:
    """Give up after the configured number of repetitions."""
    with (
        FakeSimulator(*[DROPPED] * (1 + RETRIES)) as server,
        client_of(server.url) as client,
        pytest.raises(SimulatorConnectionLostError, match="GET /health"),
    ):
        client.check_health()

    assert len(server.requests) == 1 + RETRIES


def test_reset_and_what_if_are_repeated() -> None:
    """Repeat the calls that are harmless to repeat."""
    with (
        FakeSimulator(DROPPED, Reply(session_info()), DROPPED, _transition(0, committed=False)) as server,
        client_of(server.url) as client,
    ):
        assert client.reset("abc").version == 0
        assert not client.try_action("abc", 7).committed

    assert server.requests[-1].body == {"actionIndex": 7, "commit": False}


def test_a_dropped_create_is_reported_as_out_of_memory() -> None:
    """Explain what a dropped connection means here, and do not create a second session."""
    with (
        FakeSimulator(DROPPED) as server,
        client_of(server.url) as client,
        pytest.raises(SimulatorOutOfMemoryError, match="out of memory"),
    ):
        client.create_session(REQUEST)

    assert len(server.requests) == 1


def test_calls_that_change_something_are_not_repeated() -> None:
    """Leave it to the caller to decide about a lost delete or calibration."""
    with FakeSimulator(DROPPED, DROPPED) as server, client_of(server.url) as client:
        with pytest.raises(SimulatorConnectionLostError):
            client.delete_session("abc")
        with pytest.raises(SimulatorConnectionLostError):
            client.calibrate("abc", CalibrateRequest(walks=1))

    assert server.calls == ["DELETE /api/v1/session", "POST /api/v1/session/calibrate"]


def test_a_lost_step_that_was_not_carried_out_is_repeated() -> None:
    """Compare the version, and send the step again if it did not move."""
    with (
        FakeSimulator(DROPPED, Reply(session_info(version=4)), _transition(5)) as server,
        client_of(server.url) as client,
    ):
        transition = client.step("abc", 7, version=4)

    assert transition.committed
    assert server.calls == ["POST /api/v1/session/step", "GET /api/v1/session", "POST /api/v1/session/step"]


def test_a_lost_step_that_was_carried_out_is_not_repeated() -> None:
    """Never carry an action out twice."""
    with (
        FakeSimulator(DROPPED, Reply(session_info(version=5))) as server,
        client_of(server.url) as client,
        pytest.raises(StepResultLostError, match="from version 4 to 5"),
    ):
        client.step("abc", 7, version=4)

    assert server.calls == ["POST /api/v1/session/step", "GET /api/v1/session"]


def test_a_step_that_always_breaks_the_connection_gives_up() -> None:
    """Stop repeating a step that the simulator cannot carry out."""
    replies = [DROPPED, Reply(session_info())] * (1 + RETRIES)
    with (
        FakeSimulator(*replies) as server,
        client_of(server.url) as client,
        pytest.raises(SimulatorConnectionLostError) as raised,
    ):
        client.step("abc", 7, version=0)

    assert not isinstance(raised.value, StepResultLostError)
    assert len(server.requests) == len(replies)


def test_a_step_without_an_answer_in_time_is_not_repeated() -> None:
    """Leave a step alone that the simulator may still be working on."""
    with (
        FakeSimulator(Reply(session_info(), delay=0.5)) as server,
        client_of(server.url, timeout=0.1) as client,
        pytest.raises(SimulatorTimeoutError),
    ):
        client.step("abc", 7, version=0)

    assert len(server.requests) == 1


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (Reply({"status": 404, "message": "No session 'abc'"}, status=404), "No session 'abc'"),
        (Reply("proxy says no", status=502), "proxy says no"),
        (Reply("", status=503), "Service Unavailable"),
    ],
)
def test_an_error_answer_is_passed_on(reply: Reply, message: str) -> None:
    """Report the status and the explanation, and do not repeat the call."""
    with (
        FakeSimulator(reply) as server,
        client_of(server.url) as client,
        pytest.raises(SimulatorResponseError) as raised,
    ):
        client.session("abc")

    assert raised.value.status == reply.status
    assert raised.value.message == message
    assert len(server.requests) == 1


def test_an_answer_of_the_wrong_shape_is_named() -> None:
    """Name the call and the field when the simulator and the client do not match."""
    with (
        FakeSimulator(Reply({"size": 2})) as server,
        client_of(server.url) as client,
        pytest.raises(SimulatorError, match=r"(?s)/api/v1/session/mask.*mask"),
    ):
        client.mask("abc")


def test_a_create_without_a_session_id_is_an_error() -> None:
    """Refuse an answer that does not name the session."""
    with (
        FakeSimulator(Reply(session_info())) as server,
        client_of(server.url) as client,
        pytest.raises(SimulatorError, match="Session-Id"),
    ):
        client.create_session(REQUEST)


def test_an_unreachable_simulator_is_named() -> None:
    """Ask whether the simulator is running."""
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{unused.getsockname()[1]}"
        with client_of(url) as client, pytest.raises(SimulatorUnavailableError, match="is it running"):
            client.create_session(REQUEST)
