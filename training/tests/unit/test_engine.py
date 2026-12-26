# Copyright (c) 2026 Jaroslav Tóth
"""Tests for the resource facade used by training runs."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING

import pytest
from pydantic import AnyHttpUrl

import mnetcast_training.engine as engine_module
from mnetcast_training.engine import TrainingEngine
from mnetcast_training.settings import load_settings
from mnetcast_training.simulator.scenarios import CATALOGUE_FILENAME, CatalogueStatus, ScenarioCatalogue
from tests.unit.fake_simulator import FakeSimulator, Reply, session_info

if TYPE_CHECKING:
    from pathlib import Path

    from mnetcast_training.settings import Settings
    from mnetcast_training.simulator.client import SimulatorClient
    from mnetcast_training.simulator.session import SimulatorSessions

_STREAM: dict[str, object] = {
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
_CREATED = (
    Reply(session_info(), headers={"Session-Id": "abc"}),
    Reply({"name": "net", "rendezvousPointCandidates": [], "routers": [], "links": []}),
    Reply({"size": 0, "actions": []}),
    Reply([_STREAM]),
    Reply({
        **_STREAM,
        "intent": {
            "sourcePort": "r1:eth0/0",
            "receivers": ["r2:eth0/1"],
            "viewers": {},
            "rendezvousPoint": None,
            "bidirectional": False,
        },
        "quality": [],
        "errors": 0,
        "warnings": 0,
    }),
)
_DELETED = Reply(status=204)
_EXPECTED_SESSION_CLEANUPS = 2


def _settings(server_url: str, tmp_path: Path) -> Settings:
    settings = load_settings()
    return settings.model_copy(
        update={
            "simulator": settings.simulator.model_copy(update={"url": AnyHttpUrl(server_url)}),
            "paths": settings.paths.model_copy(update={"data": tmp_path / "data", "runs": tmp_path / "runs"}),
        }
    )


def test_engine_samples_and_reuses_catalogued_request(tmp_path: Path) -> None:
    """Compose configured resources, persist measurements and allow explicit session reuse."""
    with FakeSimulator(*_CREATED, _DELETED, *_CREATED, _DELETED) as server:
        settings = _settings(server.url, tmp_path)
        with TrainingEngine(settings) as engine:
            assert engine.client.settings == settings.simulator
            assert engine.catalogue.path == settings.paths.data / CATALOGUE_FILENAME
            assert engine.sampler.sessions is engine.sessions
            assert (settings.paths.runs / ".sessions").is_dir()

            with engine.sampler.open(42) as sampled:
                entry = sampled.entry
                assert entry.status == CatalogueStatus.ACCEPTED
                assert entry.actual_routers == sampled.session.info.routers

            with engine.sessions.open(entry.request) as reused:
                assert reused.info.routers == entry.actual_routers

        persisted = ScenarioCatalogue(settings.paths.data / CATALOGUE_FILENAME).entries

    assert persisted == (entry,)
    assert server.calls.count("DELETE /api/v1/session") == _EXPECTED_SESSION_CLEANUPS


def test_engine_closes_session_when_caller_raises(tmp_path: Path) -> None:
    """Delete an open session before propagating a training error.

    Raises:
        ValueError: the simulated error raised inside the session.

    """
    with FakeSimulator(*_CREATED, _DELETED) as server:
        settings = _settings(server.url, tmp_path)
        with (
            TrainingEngine(settings) as engine,
            pytest.raises(ValueError, match=r"^$"),
            engine.sampler.open(8),
        ):
            raise ValueError

    assert server.calls[-1] == "DELETE /api/v1/session"


def test_resources_are_only_available_while_active(tmp_path: Path) -> None:
    """Reject resource access outside the context and nested entry without disturbing the active engine."""
    settings = load_settings()
    engine = TrainingEngine(
        settings.model_copy(
            update={"paths": settings.paths.model_copy(update={"data": tmp_path / "data", "runs": tmp_path / "runs"})}
        )
    )
    for resource in ("client", "sessions", "catalogue", "sampler"):
        with pytest.raises(RuntimeError, match="only inside"):
            getattr(engine, resource)

    with engine:
        with pytest.raises(RuntimeError, match="already active"):
            ExitStack().enter_context(engine)
        assert engine.sampler.settings == settings.scenarios

    with pytest.raises(RuntimeError, match="only inside"):
        assert engine.sampler.settings == settings.scenarios


def test_session_startup_error_is_not_hidden_by_client_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close the client after session startup fails and preserve the original error."""
    client_closed = False
    startup_error = ValueError("session startup failed")

    def fail_session_start(_sessions: SimulatorSessions) -> SimulatorSessions:
        raise startup_error

    def fail_client_close(_client: SimulatorClient) -> None:
        nonlocal client_closed
        client_closed = True
        raise RuntimeError

    monkeypatch.setattr(engine_module.SimulatorSessions, "__enter__", fail_session_start)
    monkeypatch.setattr(engine_module.SimulatorClient, "close", fail_client_close)

    with pytest.raises(ValueError, match=startup_error.args[0]), TrainingEngine(load_settings()):
        pytest.fail("engine startup should fail")

    assert client_closed
