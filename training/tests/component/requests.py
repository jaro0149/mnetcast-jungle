# Copyright (c) 2026 Jaroslav Tóth
"""Networks for the component tests."""

from __future__ import annotations

from mnetcast_training.simulator.models import CreateSessionRequest, FailureScenario, StateRequest, TopologyRequest

STREAMS = 10


def small_request(cluster_count: int = 1, failure_scenarios: tuple[FailureScenario, ...] = ()) -> CreateSessionRequest:
    """Ask for a seeded network that is created quickly with one cluster.

    Returns:
        The request.

    """
    return CreateSessionRequest(
        topology=TopologyRequest(cluster_count=cluster_count, mean_galaxy_size=12, mean_cluster_size=1, seed=11),
        state=StateRequest(
            mean_interface_load=0.4,
            stream_count=STREAMS,
            mean_stream_bandwidth=20_000_000,
            mean_subscribers_per_stream=6,
            mean_replication_points_per_stream=2,
            seed=12,
        ),
        failure_scenarios=failure_scenarios,
        settings={"environment": {"actionSpace": {"rpfOverrides": False}}},
    )
