# Copyright (c) 2026 Jaroslav Tóth
"""Simulator data that any later network can be trained on; import from here, not from the modules inside.

- `open_store` gives the `DataStore`, which writes and reads scenarios and episodes.
- `EpisodeRecorder` carries out the actions of an episode in a session, and makes the `Episode` to store.
- `StoredScenario` and `Episode` are what is read again; a `Table` finds its columns by name.
"""

from mnetcast_training.store.api import DataStore
from mnetcast_training.store.episode import Episode, EpisodeInfo, EpisodeRecorder
from mnetcast_training.store.factory import open_store
from mnetcast_training.store.scenario import ScenarioInfo, StaticNetwork, StoredScenario
from mnetcast_training.store.schema import MissingColumnError, StoreError, Table

__all__ = [
    "DataStore",
    "Episode",
    "EpisodeInfo",
    "EpisodeRecorder",
    "MissingColumnError",
    "ScenarioInfo",
    "StaticNetwork",
    "StoreError",
    "StoredScenario",
    "Table",
    "open_store",
]
