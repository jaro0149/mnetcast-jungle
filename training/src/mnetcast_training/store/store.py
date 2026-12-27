# Copyright (c) 2026 Jaroslav Tóth
"""The directory of stored scenarios and episodes."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from pydantic import JsonValue, ValidationError

from mnetcast_training.simulator.scenarios import scenario_id_of, without_reward_weights
from mnetcast_training.store.episode import Episode, EpisodeInfo
from mnetcast_training.store.files import (
    SCHEMA_VERSION,
    ArrayFile,
    JsonFile,
    StoreError,
    check_schema,
    read_arrays,
    write_directory,
)
from mnetcast_training.store.scenario import ScenarioInfo, StaticNetwork, StoredScenario

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import BaseModel

    from mnetcast_training.simulator.models import CreateSessionRequest
    from mnetcast_training.simulator.session import NetworkSession

SCENARIOS_DIRECTORY = "scenarios"
EPISODES_DIRECTORY = "episodes"
INCOMPLETE_DIRECTORY = ".incomplete"
_SCENARIO_FILES = ("scenario.json", "static.npz")
_EPISODE_FILES = ("episode.json", "steps.npz")


class DataStore:
    """Scenarios and their episodes in a directory; several threads and processes may use it at once.

    Everything appears in one step when it is complete. What a killed process was writing stays in ``.incomplete``,
    which is never read and can be deleted while nothing is being written.
    """

    def __init__(self, path: Path) -> None:
        """Use a directory, which is created with the first write."""
        self.path = path

    @property
    def scenario_ids(self) -> tuple[str, ...]:
        """The stored scenarios."""
        return _names(self.path / SCENARIOS_DIRECTORY)

    def episode_ids(self, scenario_id: str) -> tuple[str, ...]:
        """List the stored episodes of a scenario.

        Returns:
            Their ids, the oldest first.

        """
        return _names(self.path / EPISODES_DIRECTORY / scenario_id)

    def add_scenario(self, request: CreateSessionRequest, session: NetworkSession) -> str:
        """Store what does not change about a scenario, unless it is stored already.

        Args:
            request: what the session was created from.
            session: a session on the network.

        Returns:
            The scenario's id.

        Raises:
            StoreError: if the stored scenario has another network or other simulator settings. The request does not
                contain the settings of the server, so the same request can give another network after they change.

        """
        scenario_id = scenario_id_of(request)
        network = StaticNetwork.of(session)
        info = ScenarioInfo(
            schema_version=SCHEMA_VERSION,
            scenario_id=scenario_id,
            request=request.model_copy(update={"settings": without_reward_weights(request.settings)}),
            simulator_settings=_relevant(session.settings()),
            routers=len(network.router_names),
            links=len(network.link_names),
            streams=len(network.stream_names),
            actions=len(network.action_type),
        )
        target = self.path / SCENARIOS_DIRECTORY / scenario_id
        written = not target.is_dir() and write_directory(
            target,
            self.path / INCOMPLETE_DIRECTORY,
            JsonFile(_SCENARIO_FILES[0], info.model_dump_json(indent=2)),
            ArrayFile(_SCENARIO_FILES[1], network.arrays()),
        )
        if not written:
            stored = self.scenario(scenario_id)
            if not stored.network.same_as(network) or not _contains(
                info.simulator_settings, stored.info.simulator_settings
            ):
                message = (
                    f"Scenario {scenario_id} is stored with another network or other simulator settings; "
                    "use another data directory, or the simulator settings it was stored with"
                )
                raise StoreError(message)
        return scenario_id

    def scenario(self, scenario_id: str) -> StoredScenario:
        """Read a scenario.

        Returns:
            The scenario.

        """
        directory = self.path / SCENARIOS_DIRECTORY / scenario_id
        info = _read_info(directory / _SCENARIO_FILES[0], ScenarioInfo)
        check_schema(info.schema_version, directory)
        return StoredScenario(info, StaticNetwork.from_arrays(read_arrays(directory / _SCENARIO_FILES[1])))

    def add_episode(self, scenario_id: str, episode: Episode) -> str:
        """Store an episode of a stored scenario.

        Returns:
            The episode's id; ids sort by the time of storing.

        Raises:
            StoreError: if the scenario is not stored, without which the episode could not be understood.

        """
        if not (self.path / SCENARIOS_DIRECTORY / scenario_id).is_dir():
            message = f"Store scenario {scenario_id} before its episodes"
            raise StoreError(message)
        episode_id = str(uuid.uuid7())
        write_directory(
            self.path / EPISODES_DIRECTORY / scenario_id / episode_id,
            self.path / INCOMPLETE_DIRECTORY,
            JsonFile(_EPISODE_FILES[0], episode.info.model_dump_json(indent=2)),
            ArrayFile(_EPISODE_FILES[1], episode.arrays()),
        )
        return episode_id

    def episode(self, scenario_id: str, episode_id: str) -> Episode:
        """Read an episode.

        Returns:
            The episode.

        """
        directory = self.path / EPISODES_DIRECTORY / scenario_id / episode_id
        info = _read_info(directory / _EPISODE_FILES[0], EpisodeInfo)
        check_schema(info.schema_version, directory)
        return Episode.from_arrays(info, read_arrays(directory / _EPISODE_FILES[1]))


def _names(directory: Path) -> tuple[str, ...]:
    return tuple(sorted(path.name for path in directory.iterdir())) if directory.is_dir() else ()


def _read_info[T: BaseModel](path: Path, model: type[T]) -> T:
    """Read a JSON file.

    Returns:
        Its content.

    Raises:
        StoreError: if the file is missing or invalid.

    """
    try:
        return model.model_validate_json(path.read_bytes())
    except (FileNotFoundError, ValidationError) as error:
        message = f"Cannot read {path}: {error}"
        raise StoreError(message) from error


def _relevant(settings: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Leave out the settings that change neither the network nor the reward terms at weight 1.

    Returns:
        The other settings.

    """
    remaining = without_reward_weights(settings)
    environment = remaining.get("environment")
    if isinstance(environment, dict):
        remaining["environment"] = {name: value for name, value in environment.items() if name != "calibration"}
    return remaining


def _contains(settings: JsonValue, stored: JsonValue) -> bool:
    """Compare settings, but let the simulator have new ones.

    Returns:
        Whether every stored setting still has its value.

    """
    if isinstance(settings, dict) and isinstance(stored, dict):
        return all(name in settings and _contains(settings[name], value) for name, value in stored.items())
    return settings == stored
