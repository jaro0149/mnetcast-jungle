# Copyright (c) 2026 Jaroslav Tóth
"""A store that keeps scenarios and episodes as files in a directory."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, override

from pydantic import JsonValue, ValidationError

from mnetcast_training.simulator import scenario_id_of, without_reward_weights
from mnetcast_training.store.api import DataStore
from mnetcast_training.store.episode import Episode, EpisodeInfo
from mnetcast_training.store.files import ArrayFile, JsonFile, read_arrays, write_directory
from mnetcast_training.store.scenario import ScenarioInfo, StaticNetwork, StoredScenario
from mnetcast_training.store.schema import SCHEMA_VERSION, StoreError

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import BaseModel

    from mnetcast_training.simulator import CreateSessionRequest, NetworkSession

_SCENARIOS_DIRECTORY = "scenarios"
_EPISODES_DIRECTORY = "episodes"
_INCOMPLETE_DIRECTORY = ".incomplete"
_SCENARIO_FILES = ("scenario.json", "static.npz")
_EPISODE_FILES = ("episode.json", "steps.npz")


class DirectoryStore(DataStore):
    """Scenarios and their episodes in a directory; several threads and processes may use it at once.

    Everything appears in one step when it is complete. What a killed process was writing stays in ``.incomplete``,
    which is never read and can be deleted while nothing is being written.
    """

    def __init__(self, path: Path) -> None:
        """Use a directory, which is created with the first write."""
        self._path = path

    @property
    @override
    def scenario_ids(self) -> tuple[str, ...]:
        return _names(self._path / _SCENARIOS_DIRECTORY)

    @override
    def episode_ids(self, scenario_id: str) -> tuple[str, ...]:
        return _names(self._path / _EPISODES_DIRECTORY / scenario_id)

    @override
    def add_scenario(self, request: CreateSessionRequest, session: NetworkSession) -> str:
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
        target = self._path / _SCENARIOS_DIRECTORY / scenario_id
        written = not target.is_dir() and write_directory(
            target,
            self._path / _INCOMPLETE_DIRECTORY,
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

    @override
    def scenario(self, scenario_id: str) -> StoredScenario:
        directory = self._path / _SCENARIOS_DIRECTORY / scenario_id
        info = _read_info(directory / _SCENARIO_FILES[0], ScenarioInfo)
        _check_schema(info.schema_version, directory)
        return StoredScenario(info, StaticNetwork.from_arrays(read_arrays(directory / _SCENARIO_FILES[1])))

    @override
    def add_episode(self, scenario_id: str, episode: Episode) -> str:
        if not (self._path / _SCENARIOS_DIRECTORY / scenario_id).is_dir():
            message = f"Store scenario {scenario_id} before its episodes"
            raise StoreError(message)
        episode_id = str(uuid.uuid7())
        write_directory(
            self._path / _EPISODES_DIRECTORY / scenario_id / episode_id,
            self._path / _INCOMPLETE_DIRECTORY,
            JsonFile(_EPISODE_FILES[0], episode.info.model_dump_json(indent=2)),
            ArrayFile(_EPISODE_FILES[1], episode.arrays()),
        )
        return episode_id

    @override
    def episode(self, scenario_id: str, episode_id: str) -> Episode:
        directory = self._path / _EPISODES_DIRECTORY / scenario_id / episode_id
        info = _read_info(directory / _EPISODE_FILES[0], EpisodeInfo)
        _check_schema(info.schema_version, directory)
        return Episode.from_arrays(info, read_arrays(directory / _EPISODE_FILES[1]))


def _check_schema(version: int, path: Path) -> None:
    """Refuse data that another version of the layout wrote.

    Raises:
        StoreError: if the version is not the current one.

    """
    if version != SCHEMA_VERSION:
        message = f"{path} has schema version {version}, but this code reads version {SCHEMA_VERSION}"
        raise StoreError(message)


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
