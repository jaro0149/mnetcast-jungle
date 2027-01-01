# Copyright (c) 2026 Jaroslav Tóth
"""The simulator as the rest of the package uses it; import from here, not from the modules inside.

- `ScenarioProvider` opens sessions on new networks, and `SessionProvider` on given ones. `TrainingEngine` has both.
- `NetworkSession` is one network: observe it, act on it, and reset it.
- `scenario_id_of` tells whether two requests describe the same scenario, and `next_seed` which one was not sampled yet.

`SimulatorClient`, `SimulatorSessions`, `ScenarioCatalogue` and `ScenarioSampler` implement this. They are not exported,
because only the code that puts them together needs them.
"""

from mnetcast_training.simulator.api import (
    CatalogueEntry,
    CatalogueStatus,
    NetworkSession,
    Receiver,
    SampledScenario,
    ScenarioProvider,
    ScenarioSplit,
    SessionProvider,
)
from mnetcast_training.simulator.errors import ScenarioSamplingError, SimulatorError, SimulatorUnavailableError
from mnetcast_training.simulator.models import (
    ActionMask,
    ActionSpace,
    CalibrateRequest,
    Calibration,
    CreateSessionRequest,
    FeatureTable,
    NetworkSummary,
    Observation,
    Reward,
    SessionInfo,
    State,
    StateRequest,
    Stream,
    Topology,
    TopologyRequest,
    Transition,
)
from mnetcast_training.simulator.scenarios import (
    next_seed,
    scenario_id_of,
    session_reward_weights,
    without_reward_weights,
)

__all__ = [
    "ActionMask",
    "ActionSpace",
    "CalibrateRequest",
    "Calibration",
    "CatalogueEntry",
    "CatalogueStatus",
    "CreateSessionRequest",
    "FeatureTable",
    "NetworkSession",
    "NetworkSummary",
    "Observation",
    "Receiver",
    "Reward",
    "SampledScenario",
    "ScenarioProvider",
    "ScenarioSamplingError",
    "ScenarioSplit",
    "SessionInfo",
    "SessionProvider",
    "SimulatorError",
    "SimulatorUnavailableError",
    "State",
    "StateRequest",
    "Stream",
    "Topology",
    "TopologyRequest",
    "Transition",
    "next_seed",
    "scenario_id_of",
    "session_reward_weights",
    "without_reward_weights",
]
