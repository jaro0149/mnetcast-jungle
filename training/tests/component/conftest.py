# Copyright (c) 2026 Jaroslav Tóth
"""Starts the real simulator for the component tests."""

from __future__ import annotations

import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from pydantic import AnyHttpUrl
from testcontainers.core.container import DockerContainer
from testcontainers.core.wait_strategies import HttpWaitStrategy

from mnetcast_training.settings import SimulatorSettings
from mnetcast_training.simulator.client import SimulatorClient

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator
    from contextlib import AbstractContextManager

IMAGE = "mnetcast-simulator:component-test"
SIMULATOR_DIRECTORY = Path(__file__).parents[3] / "simulator"
PORT = 8080


def settings_for(address: str) -> SimulatorSettings:
    """Choose short limits for the small networks of the tests.

    Returns:
        The settings of a client.

    """
    return SimulatorSettings(
        url=AnyHttpUrl(address),
        parallel_sessions=2,
        connect_timeout_seconds=5,
        request_timeout_seconds=30,
        create_timeout_seconds=60,
        retries=1,
        retry_delay_seconds=0.1,
        forget_session_after_seconds=600,
    )


@pytest.fixture(scope="session")
def simulator_image() -> str:
    """Build the image from the current sources, which is quick when they did not change.

    Testcontainers can build images too, but not this one: its Dockerfile needs BuildKit.

    Returns:
        The image's name.

    """
    docker = shutil.which("docker")
    assert docker is not None, "The component tests need the docker command"
    build = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [docker, "build", "--tag", IMAGE, str(SIMULATOR_DIRECTORY)], capture_output=True, text=True, check=False
    )
    assert build.returncode == 0, build.stderr
    return IMAGE


@pytest.fixture(scope="session")
def start_simulator(simulator_image: str) -> Callable[[str], AbstractContextManager[SimulatorClient]]:
    """Offer containers with a heap of a given size.

    Returns:
        A function that starts a simulator and gives a client of it, for a ``with`` block.

    """

    @contextmanager
    def start(heap: str) -> Generator[SimulatorClient]:
        container = (
            DockerContainer(simulator_image)
            .with_exposed_ports(PORT)
            .with_env("JAVA_TOOL_OPTIONS", f"-Xmx{heap}")
            .waiting_for(HttpWaitStrategy(PORT, "/api/v1/health").for_status_code(200))
        )
        with container:
            url = f"http://{container.get_container_host_ip()}:{container.get_exposed_port(PORT)}"
            with SimulatorClient(settings_for(url)) as client:
                yield client

    return start


@pytest.fixture(scope="session")
def client(start_simulator: Callable[[str], AbstractContextManager[SimulatorClient]]) -> Iterator[SimulatorClient]:
    """Share one simulator between the tests.

    Yields:
        A client of it.

    """
    with start_simulator("1g") as simulator:
        yield simulator
